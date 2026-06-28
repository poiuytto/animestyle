"""Module-level ASRSE ablation on the Miku artist-style benchmark.

The goal is to separate ASRSE architecture pieces from the broader training
recipe. All trainable variants use the M3 recipe:

- artist-holdout split seed 2021
- ImageNet ResNet50 initialization
- WR triplet + label smoothing CE
- PK sampler P=16,K=4
- SGD lr=0.01, momentum=0.9, weight_decay=5e-4, nesterov
- 60 epochs, milestones [30,45]
- resize 256, crop 224

Rows:

- asrse_m3_checkpoint: fixed M3 checkpoint reference, GeM+BNNeck with LSASRD init
- gem_bn_imagenet: ASRSE architecture without LSASRD init
- avg_bn_imagenet: no GeM, standard AvgPool + BNNeck
- gem_nobn_imagenet: no BNNeck, GeM pooling
- avg_nobn_imagenet: no GeM and no BNNeck
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import models, transforms


VARIANT_SPECS = {
    "gem_bn_imagenet": {"pool": "gem", "bnneck": True, "train": True},
    "avg_bn_imagenet": {"pool": "avg", "bnneck": True, "train": True},
    "gem_nobn_imagenet": {"pool": "gem", "bnneck": False, "train": True},
    "avg_nobn_imagenet": {"pool": "avg", "bnneck": False, "train": True},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--m3-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="miku_asrse_module_ablation")
    parser.add_argument(
        "--variants",
        default="gem_bn_imagenet,avg_bn_imagenet,gem_nobn_imagenet,avg_nobn_imagenet",
        help="Comma-separated trainable variants.",
    )
    parser.add_argument("--split-seed", type=int, default=2021)
    parser.add_argument("--train-seed", type=int, default=2021)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smooth", type=float, default=0.1)
    parser.add_argument("--pk-p", type=int, default=16)
    parser.add_argument("--pk-k", type=int, default=4)
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-checkpoints", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed + worker_id)


class GeMPool(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), x.size()[2:]).pow(1.0 / self.p)


class RetrievalModel(nn.Module):
    def __init__(self, nclass: int, pool: str, bnneck: bool, imagenet: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if imagenet else None
        rn = models.resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        if pool == "gem":
            self.pool = GeMPool(p=3.0)
        elif pool == "avg":
            self.pool = nn.AdaptiveAvgPool2d(1)
        else:
            raise ValueError(f"Unknown pool: {pool}")
        self.use_bnneck = bool(bnneck)
        self.bn_neck = nn.BatchNorm1d(2048) if self.use_bnneck else nn.Identity()
        if self.use_bnneck:
            self.bn_neck.bias.requires_grad_(False)
        self.cls = nn.Linear(2048, nclass, bias=False)
        nn.init.normal_(self.cls.weight, std=0.001)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.backbone(x)
        f = self.pool(f).flatten(1)
        emb = self.bn_neck(f)
        return {"embedding": F.normalize(emb, dim=1), "logits": self.cls(emb)}


class LabelSmoothCE(nn.Module):
    def __init__(self, epsilon: float = 0.1):
        super().__init__()
        self.eps = epsilon

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            smooth = torch.full_like(log_probs, self.eps / n)
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.eps + self.eps / n)
        return -(smooth * log_probs).sum(dim=-1).mean()


class WeightedRegularizedTriplet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ranking_loss = nn.SoftMarginLoss()

    def forward(self, feat: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist_mat = torch.cdist(feat, feat, p=2)
        n = dist_mat.size(0)
        labels_col = labels.expand(n, n)
        is_pos = labels_col.eq(labels_col.t()).float()
        is_neg = 1 - is_pos
        dist_pos = dist_mat * is_pos
        w_pos = F.softmax(dist_pos + (1 - is_pos) * (-1e9), dim=1)
        furthest_pos = (dist_pos * w_pos).sum(dim=1)
        dist_neg = dist_mat * is_neg
        w_neg = F.softmax(-dist_neg + (1 - is_neg) * (-1e9), dim=1)
        closest_neg = (dist_neg * w_neg).sum(dim=1)
        y = furthest_pos.new_ones(furthest_pos.shape)
        return self.ranking_loss(closest_neg - furthest_pos, y)


class PKSampler(Sampler[list[int]]):
    def __init__(self, labels: list[int], p: int, k: int):
        self.p = p
        self.k = k
        self.class_indices: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            self.class_indices[label].append(idx)
        self.classes = sorted([c for c, idxs in self.class_indices.items() if len(idxs) >= k])
        if len(self.classes) < p:
            raise ValueError(f"Only {len(self.classes)} classes have >= {k} samples. Need >= {p}.")

    def __len__(self) -> int:
        min_n = min(len(self.class_indices[c]) for c in self.classes)
        return max(1, (min_n // self.k) * len(self.classes) // self.p)

    def __iter__(self):
        for _ in range(len(self)):
            selected = random.sample(self.classes, self.p)
            batch: list[int] = []
            for c in selected:
                batch.extend(random.sample(self.class_indices[c], self.k))
            random.shuffle(batch)
            yield batch


class PILToFloatTensor:
    def __call__(self, img: Image.Image) -> torch.Tensor:
        if img.mode != "RGB":
            img = img.convert("RGB")
        width, height = img.size
        data = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        return data.view(height, width, 3).permute(2, 0, 1).float().div(255.0)


class MikuDS(Dataset):
    def __init__(self, rows: list[dict[str, str]], root: Path, tfm, label_map: dict[str, int]):
        self.items = [(root / "images" / row["path"], label_map[row["wid"]]) for row in rows]
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        return self.tfm(Image.open(path).convert("RGB")), label


class EvalDS(Dataset):
    def __init__(self, items: list[tuple[Path, str]], tfm):
        self.items = items
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, wid = self.items[index]
        return self.tfm(Image.open(path).convert("RGB")), wid


def read_rows(dataset_root: Path) -> list[dict[str, str]]:
    with (dataset_root / "image.txt").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_split(rows: list[dict[str, str]], root: Path, seed: int):
    all_artists = sorted({r["wid"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(all_artists)
    train_artists = set(all_artists[: int(len(all_artists) * 0.6)])
    test_artists = set(all_artists[int(len(all_artists) * 0.6) :])
    train_rows = [r for r in rows if r["wid"] in train_artists]
    test_rows = [r for r in rows if r["wid"] in test_artists]

    test_by_artist: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in test_rows:
        test_by_artist[row["wid"]].append(row)

    rng = random.Random(seed)
    gallery: list[tuple[Path, str]] = []
    query: list[tuple[Path, str]] = []
    for wid in sorted(test_artists):
        imgs = sorted(test_by_artist.get(wid, []), key=lambda r: r.get("path", ""))
        if len(imgs) < 2:
            gallery.extend((root / "images" / row["path"], wid) for row in imgs)
            continue
        rng.shuffle(imgs)
        split = max(1, int(len(imgs) * 0.6))
        g_set, q_set = imgs[:split], imgs[split:]
        if not q_set and len(g_set) >= 2:
            q_set = [g_set.pop()]
        if not g_set and len(q_set) >= 2:
            g_set = [q_set.pop()]
        gallery.extend((root / "images" / row["path"], wid) for row in g_set)
        query.extend((root / "images" / row["path"], wid) for row in q_set)
    return all_artists, train_artists, test_artists, train_rows, gallery, query


def make_transforms(resize_size: int, input_size: int):
    train_tfm = transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.RandomCrop(input_size),
            transforms.RandomHorizontalFlip(0.5),
            PILToFloatTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    eval_tfm = transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(input_size),
            PILToFloatTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return train_tfm, eval_tfm


@torch.no_grad()
def evaluate(model: nn.Module, query, gallery, tfm, device: torch.device, batch_size: int, workers: int):
    model.eval()
    q_loader = DataLoader(EvalDS(query, tfm), batch_size=batch_size, shuffle=False, num_workers=workers)
    g_loader = DataLoader(EvalDS(gallery, tfm), batch_size=batch_size, shuffle=False, num_workers=workers)
    q_embs, q_wids = [], []
    for x, wid in q_loader:
        q_embs.append(model(x.to(device, non_blocking=True))["embedding"].cpu())
        q_wids.extend(wid)
    g_embs, g_wids = [], []
    for x, wid in g_loader:
        g_embs.append(model(x.to(device, non_blocking=True))["embedding"].cpu())
        g_wids.extend(wid)

    qe = F.normalize(torch.cat(q_embs), dim=1)
    ge = F.normalize(torch.cat(g_embs), dim=1)
    sim = qe @ ge.T

    m_ap = 0.0
    ranks = {1: 0, 5: 0, 10: 0}
    for i in range(sim.shape[0]):
        order = sim[i].argsort(descending=True)
        positives = [g_wids[j] == q_wids[i] for j in order.tolist()]
        if not any(positives):
            continue
        correct = 0
        precisions = []
        for k, is_pos in enumerate(positives, 1):
            if is_pos:
                correct += 1
                precisions.append(correct / k)
        m_ap += sum(precisions) / len(precisions)
        for k in ranks:
            if any(positives[:k]):
                ranks[k] += 1

    n_query = sim.shape[0]
    return {
        "mAP": m_ap / n_query,
        "R@1": ranks[1] / n_query,
        "R@5": ranks[5] / n_query,
        "R@10": ranks[10] / n_query,
    }


def pct(metrics: dict[str, float]) -> str:
    return " ".join(f"{key}={value:.2%}" for key, value in metrics.items())


def train_variant(
    name: str,
    spec: dict,
    args: argparse.Namespace,
    nclass: int,
    train_loader,
    query,
    gallery,
    eval_tfm,
    device: torch.device,
):
    print(f"\n===== TRAIN {name} =====", flush=True)
    seed_everything(args.train_seed)
    model = RetrievalModel(nclass=nclass, pool=spec["pool"], bnneck=spec["bnneck"], imagenet=True).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 45], gamma=0.1)
    ce_fn = LabelSmoothCE(epsilon=args.label_smooth)
    trip_fn = WeightedRegularizedTriplet()

    best_map = -1.0
    best_metrics = None
    best_state = None
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batch = 0
        for x, labels in train_loader:
            x = x.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            out = model(x)
            loss = ce_fn(out["logits"], labels) + trip_fn(out["embedding"], labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batch += 1
        scheduler.step()
        row = {"epoch": epoch, "loss": total_loss / max(n_batch, 1), "lr": scheduler.get_last_lr()[0]}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, query, gallery, eval_tfm, device, args.batch_size, args.num_workers)
            row.update(metrics)
            improved = metrics["mAP"] > best_map
            if improved:
                best_map = metrics["mAP"]
                best_metrics = metrics
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"{name} epoch {epoch:03d}/{args.epochs}: "
                f"loss={row['loss']:.4f} {pct(metrics)} {'*' if improved else ''}",
                flush=True,
            )
        else:
            print(f"{name} epoch {epoch:03d}/{args.epochs}: loss={row['loss']:.4f}", flush=True)
        history.append(row)

    final_metrics = evaluate(model, query, gallery, eval_tfm, device, args.batch_size, args.num_workers)
    if args.save_checkpoints and best_state is not None:
        torch.save(best_state, args.output_dir / f"{name}_best.pt")
    elapsed = time.time() - start
    print(f"{name} best: {pct(best_metrics or final_metrics)}", flush=True)
    print(f"{name} final: {pct(final_metrics)} elapsed={elapsed:.1f}s", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "spec": spec,
        "best": best_metrics,
        "final": final_metrics,
        "history": history,
        "elapsed_seconds": elapsed,
    }


def compute_deltas(results: dict) -> dict:
    def delta(a: str, b: str):
        if a not in results or b not in results:
            return None
        ma = results[a]["best"] if "best" in results[a] else results[a]["metrics"]
        mb = results[b]["best"] if "best" in results[b] else results[b]["metrics"]
        return {key: ma[key] - mb[key] for key in ["mAP", "R@1", "R@5", "R@10"]}

    return {
        "pooling_gem_vs_avg_with_bn_imagenet": delta("gem_bn_imagenet", "avg_bn_imagenet"),
        "bnneck_on_vs_off_with_gem_imagenet": delta("gem_bn_imagenet", "gem_nobn_imagenet"),
        "bnneck_on_vs_off_with_avg_imagenet": delta("avg_bn_imagenet", "avg_nobn_imagenet"),
        "m3_lsasrd_init_vs_gem_bn_imagenet": delta("asrse_m3_checkpoint", "gem_bn_imagenet"),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    unknown = [name for name in variants if name not in VARIANT_SPECS]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}. Known: {sorted(VARIANT_SPECS)}")

    seed_everything(args.train_seed)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    rows = read_rows(args.dataset_root)
    all_artists, train_artists, test_artists, train_rows, gallery, query = build_split(
        rows, args.dataset_root, args.split_seed
    )
    train_tfm, eval_tfm = make_transforms(args.resize_size, args.input_size)
    train_labels = sorted(train_artists)
    label_map = {wid: i for i, wid in enumerate(train_labels)}
    train_ds = MikuDS(train_rows, args.dataset_root, train_tfm, label_map)
    train_labels_list = [label_map[row["wid"]] for row in train_rows]
    sampler = PKSampler(train_labels_list, p=args.pk_p, k=args.pk_k)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    print(f"Run ID: {args.run_id}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dataset: {len(rows)} images, {len(all_artists)} artists")
    print(f"Train: {len(train_artists)} artists, {len(train_rows)} images")
    print(f"Test: {len(test_artists)} artists, Gallery={len(gallery)} Query={len(query)}")
    print(f"Variants: {variants}")
    print(f"PK sampler: P={args.pk_p}, K={args.pk_k}, batches/epoch={len(sampler)}")

    results = {}
    print(f"\n===== EVAL asrse_m3_checkpoint =====")
    m3_state = torch.load(args.m3_checkpoint, map_location="cpu")
    if "gem.p" in m3_state and "pool.p" not in m3_state:
        m3_state = dict(m3_state)
        m3_state["pool.p"] = m3_state.pop("gem.p")
    m3_model = RetrievalModel(nclass=m3_state["cls.weight"].shape[0], pool="gem", bnneck=True, imagenet=False).to(device)
    m3_model.load_state_dict(m3_state, strict=True)
    m3_metrics = evaluate(m3_model, query, gallery, eval_tfm, device, args.batch_size, args.num_workers)
    print(f"asrse_m3_checkpoint: {pct(m3_metrics)}", flush=True)
    results["asrse_m3_checkpoint"] = {
        "spec": {"pool": "gem", "bnneck": True, "init": "LSASRD checkpoint + Miku M3 training"},
        "metrics": m3_metrics,
    }
    del m3_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for variant in variants:
        results[variant] = train_variant(
            variant,
            VARIANT_SPECS[variant],
            args,
            len(train_labels),
            train_loader,
            query,
            gallery,
            eval_tfm,
            device,
        )

    deltas = compute_deltas(results)
    out = {
        "run_config": {
            "run_id": args.run_id,
            "dataset_root": str(args.dataset_root),
            "m3_checkpoint": str(args.m3_checkpoint),
            "variants": variants,
            "split_seed": args.split_seed,
            "train_seed": args.train_seed,
            "epochs": args.epochs,
            "optimizer": {
                "name": "sgd",
                "lr": args.lr,
                "momentum": args.momentum,
                "weight_decay": args.weight_decay,
                "nesterov": True,
            },
            "loss": {"ce": "label_smooth", "epsilon": args.label_smooth, "triplet": "wr"},
            "sampler": {"name": "pk", "p": args.pk_p, "k": args.pk_k},
            "scheduler": {"name": "multistep_60", "milestones": [30, 45], "gamma": 0.1},
            "augmentation": {"random_erasing": 0.0, "color_jitter": "none"},
            "input_size": args.input_size,
            "resize_size": args.resize_size,
        },
        "dataset": {
            "images": len(rows),
            "artists": len(all_artists),
            "train_artists": len(train_artists),
            "train_images": len(train_rows),
            "test_artists": len(test_artists),
            "gallery": len(gallery),
            "query": len(query),
        },
        "results": results,
        "deltas": deltas,
    }
    result_path = args.output_dir / f"{args.run_id}_results.json"
    with result_path.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    print(f"\nSaved results: {result_path}")

    print("\n===== SUMMARY =====")
    for name, row in results.items():
        metrics = row["best"] if "best" in row else row["metrics"]
        print(f"{name:28s} {pct(metrics)}")
    print("\n===== DELTAS =====")
    for name, row in deltas.items():
        if row is None:
            continue
        print(f"{name:40s} {pct(row)}")


if __name__ == "__main__":
    main()
