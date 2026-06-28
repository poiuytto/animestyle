"""Evaluate Miku M3 ASRSE checkpoint and train a same-recipe ResNet50 control.

This script is intentionally notebook-free so it can run unattended on a remote
GPU server. It keeps the Miku M3 protocol fixed and trains only the standard
ResNet50 control with the same recipe:

- artist-holdout split seed 2021
- WR triplet + label smoothing CE
- PK sampler P=16,K=4
- SGD lr=0.01, momentum=0.9, weight_decay=5e-4, nesterov
- 60 epochs, milestones [30,45]
- resize 256, crop 224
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--m3-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="miku_m3_recipe_resnet50_control")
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
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class GeMPool(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), x.size()[2:]).pow(1.0 / self.p)


class ASRSEModel(nn.Module):
    def __init__(self, nclass: int):
        super().__init__()
        rn = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        self.gem = GeMPool(p=3.0)
        self.bn_neck = nn.BatchNorm1d(2048)
        self.bn_neck.bias.requires_grad_(False)
        self.cls = nn.Linear(2048, nclass, bias=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.backbone(x)
        f = self.gem(f).flatten(1)
        emb = self.bn_neck(f)
        return {"embedding": F.normalize(emb, dim=1), "logits": self.cls(emb)}


class ResNet50FT(nn.Module):
    def __init__(self, nclass: int):
        super().__init__()
        rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.bn_neck = nn.BatchNorm1d(2048)
        self.bn_neck.bias.requires_grad_(False)
        self.cls = nn.Linear(2048, nclass, bias=False)
        nn.init.normal_(self.cls.weight, std=0.001)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.backbone(x)
        f = self.pool(f).flatten(1)
        emb = self.bn_neck(f)
        return {"embedding": F.normalize(emb, dim=1), "logits": self.cls(emb)}


class ResNet50Base(nn.Module):
    def __init__(self):
        super().__init__()
        rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.backbone(x)
        return {"embedding": F.normalize(self.pool(f).flatten(1), dim=1)}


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
    def __init__(self, labels: list[int], p: int = 16, k: int = 4):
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


class MikuDS(Dataset):
    def __init__(self, rows: list[dict[str, str]], root: Path, tfm, label_map: dict[str, int]):
        self.items = [(root / "images" / r["path"], label_map[r["wid"]]) for r in rows]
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


class PILToFloatTensor:
    """Convert RGB PIL image to CHW float tensor without numpy.

    The remote torch/torchvision environment can hit a numpy ABI edge case in
    torchvision.transforms.ToTensor(). This small converter avoids numpy.
    """

    def __call__(self, img: Image.Image) -> torch.Tensor:
        if img.mode != "RGB":
            img = img.convert("RGB")
        width, height = img.size
        data = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        return data.view(height, width, 3).permute(2, 0, 1).float().div(255.0)


def read_rows(dataset_root: Path) -> list[dict[str, str]]:
    image_txt = dataset_root / "image.txt"
    if not image_txt.exists():
        raise FileNotFoundError(f"Missing image.txt: {image_txt}")
    with image_txt.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_split(rows: list[dict[str, str]], root: Path, seed: int):
    all_artists = sorted({r["wid"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(all_artists)
    split = int(len(all_artists) * 0.6)
    train_artists = set(all_artists[:split])
    test_artists = set(all_artists[split:])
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
            for row in imgs:
                gallery.append((root / "images" / row["path"], wid))
            continue
        rng.shuffle(imgs)
        sp = max(1, int(len(imgs) * 0.6))
        g_set, q_set = imgs[:sp], imgs[sp:]
        if not q_set and len(g_set) >= 2:
            q_set = [g_set.pop()]
        if not g_set and len(q_set) >= 2:
            g_set = [q_set.pop()]
        gallery.extend((root / "images" / r["path"], wid) for r in g_set)
        query.extend((root / "images" / r["path"], wid) for r in q_set)
    return all_artists, train_artists, test_artists, train_rows, gallery, query


@torch.no_grad()
def evaluate(model: nn.Module, query, gallery, tfm, device: torch.device, batch_size: int, workers: int):
    model.eval()
    q_loader = DataLoader(EvalDS(query, tfm), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    g_loader = DataLoader(EvalDS(gallery, tfm), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    query_embs, query_wids = [], []
    for x, wid in q_loader:
        query_embs.append(model(x.to(device, non_blocking=True))["embedding"].cpu())
        query_wids.extend(wid)
    gallery_embs, gallery_wids = [], []
    for x, wid in g_loader:
        gallery_embs.append(model(x.to(device, non_blocking=True))["embedding"].cpu())
        gallery_wids.extend(wid)

    qe = F.normalize(torch.cat(query_embs), dim=1)
    ge = F.normalize(torch.cat(gallery_embs), dim=1)
    sim = qe @ ge.T

    m_ap = 0.0
    ranks = {1: 0, 5: 0, 10: 0}
    for i in range(sim.shape[0]):
        order = sim[i].argsort(descending=True)
        positives = [gallery_wids[j] == query_wids[i] for j in order.tolist()]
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
    return " ".join(f"{k}={v:.2%}" for k, v in metrics.items())


def main() -> None:
    args = parse_args()
    seed_everything(args.train_seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.dataset_root)
    all_artists, train_artists, test_artists, train_rows, gallery, query = build_split(
        rows, args.dataset_root, args.split_seed
    )
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dataset: {len(rows)} images, {len(all_artists)} artists")
    print(f"Train: {len(train_artists)} artists, {len(train_rows)} images")
    print(f"Test: {len(test_artists)} artists, Gallery={len(gallery)} Query={len(query)}")

    train_tfm = transforms.Compose(
        [
            transforms.Resize(args.resize_size),
            transforms.RandomCrop(args.input_size),
            transforms.RandomHorizontalFlip(0.5),
            PILToFloatTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    eval_tfm = transforms.Compose(
        [
            transforms.Resize(args.resize_size),
            transforms.CenterCrop(args.input_size),
            PILToFloatTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    train_labels = sorted(train_artists)
    label_map = {wid: i for i, wid in enumerate(train_labels)}
    nclass = len(train_labels)
    train_ds = MikuDS(train_rows, args.dataset_root, train_tfm, label_map)
    train_labels_list = [label_map[row["wid"]] for row in train_rows]
    sampler = PKSampler(train_labels_list, p=args.pk_p, k=args.pk_k)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    print(f"PK sampler: P={args.pk_p}, K={args.pk_k}, batches/epoch={len(sampler)}")

    print(f"Loading M3 ASRSE checkpoint: {args.m3_checkpoint}")
    m3_state = torch.load(args.m3_checkpoint, map_location="cpu")
    asrse = ASRSEModel(nclass=m3_state["cls.weight"].shape[0]).to(device)
    asrse.load_state_dict(m3_state, strict=True)
    asrse_metrics = evaluate(asrse, query, gallery, eval_tfm, device, args.batch_size, args.num_workers)
    print(f"ASRSE M3 checkpoint: {pct(asrse_metrics)}")

    resnet_base = ResNet50Base().to(device)
    resnet_imagenet_metrics = evaluate(resnet_base, query, gallery, eval_tfm, device, args.batch_size, args.num_workers)
    print(f"ResNet50 ImageNet: {pct(resnet_imagenet_metrics)}")
    del resnet_base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = ResNet50FT(nclass=nclass).to(device)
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
        avg_loss = total_loss / max(n_batch, 1)
        row = {"epoch": epoch, "loss": avg_loss, "lr": scheduler.get_last_lr()[0]}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, query, gallery, eval_tfm, device, args.batch_size, args.num_workers)
            row.update(metrics)
            improved = metrics["mAP"] > best_map
            if improved:
                best_map = metrics["mAP"]
                best_metrics = metrics
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"Epoch {epoch:03d}/{args.epochs}: "
                f"loss={avg_loss:.4f} {pct(metrics)} {'*' if improved else ''}",
                flush=True,
            )
        else:
            print(f"Epoch {epoch:03d}/{args.epochs}: loss={avg_loss:.4f}", flush=True)
        history.append(row)

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, args.output_dir / f"{args.run_id}_resnet50_best.pt")
    final_metrics = evaluate(model, query, gallery, eval_tfm, device, args.batch_size, args.num_workers)
    print(f"ResNet50 M3-recipe best: {pct(best_metrics or final_metrics)}")
    print(f"ResNet50 M3-recipe final: {pct(final_metrics)}")

    run_config = {
        "run_id": args.run_id,
        "dataset_root": str(args.dataset_root),
        "m3_checkpoint": str(args.m3_checkpoint),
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
    }
    results = {
        "run_config": run_config,
        "dataset": {
            "images": len(rows),
            "artists": len(all_artists),
            "train_artists": len(train_artists),
            "train_images": len(train_rows),
            "test_artists": len(test_artists),
            "gallery": len(gallery),
            "query": len(query),
        },
        "results": {
            "ASRSE M3 checkpoint": asrse_metrics,
            "ResNet50 ImageNet": resnet_imagenet_metrics,
            "ResNet50 M3-recipe fine-tuned best": best_metrics,
            "ResNet50 M3-recipe fine-tuned final": final_metrics,
        },
        "history": history,
        "elapsed_seconds": time.time() - start,
    }
    with (args.output_dir / f"{args.run_id}_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Saved results: {args.output_dir / f'{args.run_id}_results.json'}")


if __name__ == "__main__":
    main()
