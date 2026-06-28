"""Audit ASRD retrieval failures for trained fold checkpoints.

This script evaluates baseline retrieval for one or more ASRD runs and writes:

* per_query_baseline.csv: rank/AP per query for each run.
* work_summary_baseline.csv: per-work averages for each run.
* pairwise_delta_baseline.json: improved/regressed query counts between runs.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)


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
        raw = self.gem(f).flatten(1)
        emb = self.bn_neck(raw)
        return {"raw": raw, "embedding": F.normalize(emb, dim=1), "logits": self.cls(emb)}


class PILToTensorNoNumpy:
    def __call__(self, img: Image.Image) -> torch.Tensor:
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        data = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
        return data.view(h, w, 3).permute(2, 0, 1).contiguous().float().div_(255.0)


class EvalDS(Dataset):
    def __init__(self, rows: list[dict[str, str]], root: Path, tfm: Any):
        self.rows = list(rows)
        self.root = root
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img = Image.open(self.root / "imgs" / row["path"]).convert("RGB")
        return self.tfm(img), int(row["pid"]), int(row["camid"]), idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("ASRD"))
    parser.add_argument("--protocol-dir", type=Path, default=Path("data/asrd_author2021_protocol"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run spec as NAME=CHECKPOINT_DIR. CHECKPOINT_DIR must contain fold_0_asrse.pt and run_config.json.",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_eval_transform(cfg: dict[str, Any]):
    eval_cfg = cfg.get("eval", {})
    resize = int(eval_cfg.get("baseline_resize", cfg.get("resize_size", 256)))
    crop = int(eval_cfg.get("baseline_crop", cfg.get("input_size", 224)))
    return transforms.Compose(
        [
            transforms.Resize(resize),
            transforms.CenterCrop(crop),
            PILToTensorNoNumpy(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )


def extend_int_list(dst: list[int], values: Any) -> None:
    if torch.is_tensor(values):
        dst.extend(int(v) for v in values.cpu().tolist())
    else:
        dst.extend(int(v) for v in values)


def load_model(ckpt_path: Path, device: torch.device) -> ASRSEModel:
    state = torch.load(ckpt_path, map_location=device)
    nclass = int(state["cls.weight"].shape[0])
    model = ASRSEModel(nclass=nclass).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def extract_features(
    model: ASRSEModel,
    rows: list[dict[str, str]],
    root: Path,
    tfm: Any,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ds = EvalDS(rows, root, tfm)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    feats: list[torch.Tensor] = []
    pids: list[int] = []
    camids: list[int] = []
    for x, pid, camid, _ in loader:
        out = model(x.to(device, non_blocking=True))
        feats.append(out["embedding"].cpu())
        extend_int_list(pids, pid)
        extend_int_list(camids, camid)
    return F.normalize(torch.cat(feats), dim=1), torch.tensor(pids), torch.tensor(camids)


def euclidean_distance(qf: torch.Tensor, gf: torch.Tensor) -> torch.Tensor:
    m, n = qf.shape[0], gf.shape[0]
    dist = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n)
    dist = dist + torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist.addmm_(qf, gf.t(), beta=1, alpha=-2)
    return dist


def query_metrics(dist: torch.Tensor, q_pids: torch.Tensor, g_pids: torch.Tensor) -> list[dict[str, float]]:
    indices = torch.argsort(dist, dim=1)
    results: list[dict[str, float]] = []
    for q_idx in range(dist.shape[0]):
        order = indices[q_idx]
        matches = g_pids[order].eq(q_pids[q_idx])
        pos = torch.nonzero(matches, as_tuple=False).flatten()
        if len(pos) == 0:
            results.append({"rank": float("inf"), "ap": 0.0, "inp": 0.0})
            continue
        rank = int(pos[0].item()) + 1
        cmc = matches.float().cumsum(0)
        denom = torch.arange(1, len(matches) + 1, dtype=torch.float32)
        precision = cmc / denom
        ap = float((precision * matches.float()).sum().item() / float(matches.sum().item()))
        max_pos = int(pos.max().item())
        inp = float((cmc[max_pos] / (max_pos + 1.0)).item())
        results.append({"rank": rank, "ap": ap, "inp": inp})
    return results


def summarize_pairwise(per_query: list[dict[str, Any]], run_names: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for base in run_names:
        for other in run_names:
            if base == other:
                continue
            base_rank = f"{base}_rank"
            other_rank = f"{other}_rank"
            improved = regressed = same = 0
            top1_gain = top1_loss = top5_gain = top5_loss = top10_gain = top10_loss = 0
            for row in per_query:
                b = int(row[base_rank])
                o = int(row[other_rank])
                if o < b:
                    improved += 1
                elif o > b:
                    regressed += 1
                else:
                    same += 1
                top1_gain += int(o <= 1 and b > 1)
                top1_loss += int(o > 1 and b <= 1)
                top5_gain += int(o <= 5 and b > 5)
                top5_loss += int(o > 5 and b <= 5)
                top10_gain += int(o <= 10 and b > 10)
                top10_loss += int(o > 10 and b <= 10)
            rows.append(
                {
                    "base": base,
                    "other": other,
                    "queries": len(per_query),
                    "rank_improved": improved,
                    "rank_regressed": regressed,
                    "rank_same": same,
                    "top1_gain": top1_gain,
                    "top1_loss": top1_loss,
                    "top5_gain": top5_gain,
                    "top5_loss": top5_loss,
                    "top10_gain": top10_gain,
                    "top10_loss": top10_loss,
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = read_csv_rows(args.protocol_dir / "splits.csv")
    fold_rows = [r for r in splits if int(r["fold"]) == args.fold]
    query_rows = [r for r in fold_rows if r["split"] == "query"]
    gallery_rows = [r for r in fold_rows if r["split"] == "gallery"]
    if not query_rows or not gallery_rows:
        raise RuntimeError("Missing query/gallery rows.")

    run_specs: list[tuple[str, Path]] = []
    for raw in args.run:
        name, sep, path = raw.partition("=")
        if not sep:
            raise ValueError(f"Invalid --run spec: {raw}")
        run_specs.append((name, Path(path)))

    per_query: list[dict[str, Any]] = [
        {
            "query_index": idx,
            "path": row["path"],
            "wid": row["wid"],
            "pid": row["pid"],
            "cid": row["cid"],
        }
        for idx, row in enumerate(query_rows)
    ]
    work_rows: list[dict[str, Any]] = []

    for name, ckpt_dir in run_specs:
        cfg = json.loads((ckpt_dir / "run_config.json").read_text(encoding="utf-8"))
        tfm = make_eval_transform(cfg)
        model = load_model(ckpt_dir / f"fold_{args.fold}_asrse.pt", device)
        qf, q_pids, _ = extract_features(model, query_rows, args.dataset_root, tfm, args.batch_size, args.workers, device)
        gf, g_pids, _ = extract_features(model, gallery_rows, args.dataset_root, tfm, args.batch_size, args.workers, device)
        metrics = query_metrics(euclidean_distance(qf, gf), q_pids, g_pids)
        for row, metric in zip(per_query, metrics):
            row[f"{name}_rank"] = int(metric["rank"])
            row[f"{name}_ap"] = metric["ap"]
            row[f"{name}_inp"] = metric["inp"]
            row[f"{name}_top1"] = int(metric["rank"] <= 1)
            row[f"{name}_top5"] = int(metric["rank"] <= 5)
            row[f"{name}_top10"] = int(metric["rank"] <= 10)

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for query, metric in zip(query_rows, metrics):
            grouped[query["wid"]].append(metric)
        for wid, items in grouped.items():
            n = len(items)
            work_rows.append(
                {
                    "run": name,
                    "wid": wid,
                    "queries": n,
                    "mean_rank": sum(float(item["rank"]) for item in items) / n,
                    "mean_ap": sum(float(item["ap"]) for item in items) / n,
                    "mean_inp": sum(float(item["inp"]) for item in items) / n,
                    "top1": sum(int(item["rank"] <= 1) for item in items) / n,
                    "top5": sum(int(item["rank"] <= 5) for item in items) / n,
                    "top10": sum(int(item["rank"] <= 10) for item in items) / n,
                }
            )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"audited {name}: {ckpt_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_query_baseline.csv", per_query)
    write_csv(args.output_dir / "work_summary_baseline.csv", work_rows)
    pairwise = summarize_pairwise(per_query, [name for name, _ in run_specs])
    (args.output_dir / "pairwise_delta_baseline.json").write_text(
        json.dumps(pairwise, indent=2), encoding="utf-8"
    )
    print(f"saved audit: {args.output_dir}")


if __name__ == "__main__":
    main()
