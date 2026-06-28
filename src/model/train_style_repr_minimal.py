#!/usr/bin/env python
"""Minimal artist-style representation training and evaluation.

This script is intentionally smaller than the historical ASRSE notebook
pipeline. It answers one narrow question:

Can a lightweight supervised contrastive encoder learn artist identity across
Miku/non-Miku content in ``data/miku_dataset``?

Outputs are written to one run directory and include the artist split, initial
frozen-backbone metrics, epoch history, best/final metrics, top-1 failures, and
artist centers that later AIGC reference-selection experiments can consume.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from contextlib import nullcontext
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import models, transforms
from torchvision.transforms import functional as TF


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "miku_dataset"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "style_repr_minimal"

TIMM_BACKBONE_ALIASES = {
    "animetimm_vit_base_patch16_224": "hf_hub:animetimm/vit_base_patch16_224.dbv4-full",
    "animetimm_vit_base": "hf_hub:animetimm/vit_base_patch16_224.dbv4-full",
    "animetimm_convnextv2_huge": "hf_hub:animetimm/convnextv2_huge.dbv4-full",
}


@dataclass(frozen=True)
class ImageRecord:
    rel_path: str
    image_path: str
    artist_key: str
    artist_id: str
    artist_name: str
    role: str
    bookmarks: int | None = None
    width: int | None = None
    height: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/evaluate a minimal Miku artist-style representation model."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-id", default="minimal_resnet18_supcon")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--train-ratio", type=float, default=0.60)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--min-images-per-artist", type=int, default=4)
    parser.add_argument("--reliable-min-images", type=int, default=16)
    parser.add_argument("--max-artists", type=int, default=0)
    parser.add_argument("--max-images-per-artist", type=int, default=0)
    parser.add_argument("--allow-one-sided-artists", action="store_true")
    parser.add_argument(
        "--backbone",
        default="resnet18",
        help=(
            "Backbone name. Supports resnet18/resnet50, aliases such as "
            "animetimm_vit_base_patch16_224, or a raw timm name such as "
            "hf_hub:animetimm/vit_base_patch16_224.dbv4-full."
        ),
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze the feature backbone and train only projection/classifier heads.",
    )
    parser.add_argument(
        "--backbone-local-dir",
        type=Path,
        default=None,
        help=(
            "Optional local timm/HF snapshot directory containing config.json and "
            "model.safetensors or pytorch_model.bin. This avoids network access."
        ),
    )
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-p", type=int, default=12)
    parser.add_argument("--batch-k", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--normalize-mode",
        choices=["imagenet", "anime_half"],
        default="imagenet",
        help="Input normalization. animetimm models use anime_half: mean/std = 0.5.",
    )
    parser.add_argument(
        "--pad-square",
        action="store_true",
        help="Pad images to a white square before resize/crop. Useful for animetimm tagger backbones.",
    )
    parser.add_argument(
        "--eval-views",
        choices=["full", "local5", "full_local5"],
        default="full",
        help="Evaluation-time view set. full_local5 is an inference-only style-view fusion.",
    )
    parser.add_argument(
        "--local-crop-fraction",
        type=float,
        default=0.68,
        help="Fraction of the resized short side used by local5 crops.",
    )
    parser.add_argument(
        "--train-views",
        choices=["full", "full_local_pair"],
        default="full",
        help="Training-time view set. full_local_pair doubles each sample with one local crop.",
    )
    parser.add_argument("--local-train-crop-min", type=float, default=0.25)
    parser.add_argument("--local-train-crop-max", type=float, default=0.70)
    parser.add_argument(
        "--view-consistency-weight",
        type=float,
        default=0.0,
        help="Optional cosine consistency between paired full/local views.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--supcon-weight", type=float, default=0.35)
    parser.add_argument(
        "--cross-role-positive-weight",
        type=float,
        default=1.0,
        help=(
            "Weight same-artist positive pairs with different roles "
            "(Miku vs non-Miku) inside SupCon. 1.0 preserves old behavior."
        ),
    )
    parser.add_argument(
        "--same-role-negative-weight",
        type=float,
        default=1.0,
        help=(
            "Weight different-artist negatives with the same role inside "
            "SupCon. 1.0 preserves old behavior."
        ),
    )
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument(
        "--strict-role-balanced-sampler",
        action="store_true",
        help="When both roles exist for an artist, draw a near-even Miku/other split per PK group.",
    )
    parser.add_argument(
        "--selection-miku-to-other-weight",
        type=float,
        default=1.0,
        help="Validation checkpoint-selection weight for the Miku-query cross-content direction.",
    )
    parser.add_argument(
        "--selection-other-to-miku-weight",
        type=float,
        default=1.0,
        help="Validation checkpoint-selection weight for the non-Miku-query cross-content direction.",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--gallery-ratio", type=float, default=0.60)
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        return int(float(text))
    except Exception:
        return None


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "miku"}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, ensure_ascii=False, indent=2)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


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


def role_from_rel_path(rel_path: str, fallback: Any = None) -> str:
    name = Path(rel_path).name.lower()
    if name.startswith("miku_"):
        return "miku"
    if name.startswith("other_"):
        return "other"
    if fallback is not None:
        return "miku" if parse_bool(fallback) else "other"
    return "unknown"


def load_metadata_records(dataset_dir: Path) -> list[ImageRecord]:
    metadata_path = dataset_dir / "metadata.csv"
    image_root = dataset_dir / "images"
    rows: list[dict[str, str]] = []
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    elif (dataset_dir / "image.txt").exists():
        with (dataset_dir / "image.txt").open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        raise FileNotFoundError(
            f"Missing metadata.csv or image.txt under dataset dir: {dataset_dir}"
        )

    records: list[ImageRecord] = []
    for row in rows:
        rel_path = (
            row.get("file_path")
            or row.get("path")
            or row.get("image_path")
            or row.get("rel_path")
            or ""
        ).replace("\\", "/")
        if not rel_path:
            continue
        path = image_root / rel_path
        if not path.exists() or path.suffix.lower() not in IMG_EXTS:
            continue
        parent = Path(rel_path).parts[0] if Path(rel_path).parts else ""
        artist_id = str(row.get("artist_id") or row.get("wid") or parent).strip()
        artist_key = parent if parent.startswith("artist_") else f"artist_{artist_id}"
        role = role_from_rel_path(rel_path, row.get("is_miku") or row.get("cid"))
        records.append(
            ImageRecord(
                rel_path=rel_path,
                image_path=str(path),
                artist_key=artist_key,
                artist_id=artist_id,
                artist_name=str(row.get("artist_name") or ""),
                role=role,
                bookmarks=safe_int(row.get("bookmarks")),
                width=safe_int(row.get("width")),
                height=safe_int(row.get("height")),
            )
        )
    if not records:
        raise RuntimeError(f"No usable image records found in {dataset_dir}")
    return records


def filter_and_cap_records(args: argparse.Namespace, records: list[ImageRecord]) -> list[ImageRecord]:
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.artist_key].append(rec)

    rng = random.Random(args.seed)
    artists = sorted(grouped)
    if args.max_artists > 0 and len(artists) > args.max_artists:
        rng.shuffle(artists)
        artists = sorted(artists[: args.max_artists])

    kept: list[ImageRecord] = []
    for artist in artists:
        rows = sorted(grouped[artist], key=lambda r: r.rel_path)
        roles = Counter(r.role for r in rows)
        if len(rows) < args.min_images_per_artist:
            continue
        if not args.allow_one_sided_artists and (roles["miku"] == 0 or roles["other"] == 0):
            continue
        if args.max_images_per_artist > 0 and len(rows) > args.max_images_per_artist:
            miku_rows = [r for r in rows if r.role == "miku"]
            other_rows = [r for r in rows if r.role == "other"]
            capped: list[ImageRecord] = []
            if not args.allow_one_sided_artists and args.max_images_per_artist >= 2:
                if miku_rows:
                    capped.append(rng.choice(miku_rows))
                if other_rows:
                    capped.append(rng.choice(other_rows))
            remaining = [r for r in rows if r not in capped]
            rng.shuffle(remaining)
            capped.extend(remaining[: max(0, args.max_images_per_artist - len(capped))])
            rows = sorted(capped, key=lambda r: r.rel_path)
        kept.extend(rows)
    if not kept:
        raise RuntimeError("Dataset filtering removed all records.")
    return kept


def split_artists(
    records: list[ImageRecord],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    artists = sorted({r.artist_key for r in records})
    rng = random.Random(seed)
    rng.shuffle(artists)
    n = len(artists)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else max(0, n - n_train)
    if n_train + n_val >= n:
        n_val = max(1 if n >= 3 else 0, n - n_train - 1)
    n_test = n - n_train - n_val
    if n_test <= 0:
        raise RuntimeError(f"Need at least one test artist, got {n} artists.")
    return {
        "train": sorted(artists[:n_train]),
        "val": sorted(artists[n_train : n_train + n_val]),
        "test": sorted(artists[n_train + n_val :]),
    }


class TrainImageDataset(Dataset):
    def __init__(
        self,
        records: list[ImageRecord],
        label_map: dict[str, int],
        transform: transforms.Compose,
    ) -> None:
        self.records = records
        self.label_map = label_map
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        rec = self.records[idx]
        with Image.open(rec.image_path) as img:
            img = img.convert("RGB")
            x = self.transform(img)
        label = self.label_map[rec.artist_key]
        role = 1 if rec.role == "miku" else 0
        return x, label, role


class EvalImageDataset(Dataset):
    def __init__(self, records: list[ImageRecord], transform: Any) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(rec.image_path) as img:
            img = img.convert("RGB")
            x = self.transform(img)
        return x, idx


def normalization_stats(mode: str) -> tuple[list[float], list[float]]:
    if mode == "anime_half":
        return [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    if mode == "imagenet":
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    raise ValueError(f"Unknown normalize mode: {mode}")


class PadToSquare:
    def __init__(self, fill: int = 255) -> None:
        self.fill = int(fill)

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        side = max(w, h)
        if w == side and h == side:
            return img
        out = Image.new("RGB", (side, side), (self.fill, self.fill, self.fill))
        out.paste(img, ((side - w) // 2, (side - h) // 2))
        return out


class EvalViewTransform:
    def __init__(
        self,
        resize_size: int,
        image_size: int,
        eval_views: str,
        local_crop_fraction: float,
        normalize_mode: str,
        pad_square: bool,
    ) -> None:
        self.resize_size = int(resize_size)
        self.image_size = int(image_size)
        self.eval_views = eval_views
        self.local_crop_fraction = float(local_crop_fraction)
        self.mean, self.std = normalization_stats(normalize_mode)
        self.pad_square = bool(pad_square)
        self.pad = PadToSquare(fill=255)

    def _prepare(self, img: Image.Image) -> Image.Image:
        if self.pad_square:
            return self.pad(img)
        return img

    def _tensorize(self, img: Image.Image) -> torch.Tensor:
        x = TF.to_tensor(img)
        return TF.normalize(x, mean=self.mean, std=self.std)

    def _full_view(self, img: Image.Image) -> Image.Image:
        img = self._prepare(img)
        resized = TF.resize(img, self.resize_size, antialias=True)
        return TF.center_crop(resized, self.image_size)

    def _local_views(self, img: Image.Image) -> list[Image.Image]:
        img = self._prepare(img)
        resized = TF.resize(img, self.resize_size, antialias=True)
        w, h = resized.size
        short = max(1, min(w, h))
        crop = int(round(short * self.local_crop_fraction))
        crop = max(32, min(short, crop))
        positions = [
            (0, 0),
            (max(0, w - crop), 0),
            (0, max(0, h - crop)),
            (max(0, w - crop), max(0, h - crop)),
            (max(0, (w - crop) // 2), max(0, (h - crop) // 2)),
        ]
        views = []
        for left, top in positions:
            patch = resized.crop((left, top, left + crop, top + crop))
            views.append(TF.resize(patch, [self.image_size, self.image_size], antialias=True))
        return views

    def __call__(self, img: Image.Image) -> torch.Tensor:
        views: list[Image.Image] = []
        if self.eval_views in {"full", "full_local5"}:
            views.append(self._full_view(img))
        if self.eval_views in {"local5", "full_local5"}:
            views.extend(self._local_views(img))
        if not views:
            raise ValueError(f"Unknown eval_views: {self.eval_views}")
        tensors = [self._tensorize(view) for view in views]
        if len(tensors) == 1:
            return tensors[0]
        return torch.stack(tensors, dim=0)


class TrainFullLocalPairTransform:
    def __init__(
        self,
        resize_size: int,
        image_size: int,
        local_crop_min: float,
        local_crop_max: float,
        mean: list[float],
        std: list[float],
        pad_square: bool,
    ) -> None:
        prefix: list[Any] = [PadToSquare(fill=255)] if pad_square else []
        self.full = transforms.Compose(
            prefix
            + [
                transforms.Resize(resize_size, antialias=True),
                transforms.RandomResizedCrop(
                    image_size,
                    scale=(0.70, 1.0),
                    ratio=(0.75, 1.33),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        self.local = transforms.Compose(
            prefix
            + [
                transforms.Resize(resize_size, antialias=True),
                transforms.RandomResizedCrop(
                    image_size,
                    scale=(float(local_crop_min), float(local_crop_max)),
                    ratio=(0.75, 1.33),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return torch.stack([self.full(img), self.local(img)], dim=0)


class PKBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        labels: list[int],
        roles: list[int],
        p: int,
        k: int,
        batches_per_epoch: int,
        seed: int,
        strict_role_balance: bool = False,
    ) -> None:
        self.labels = labels
        self.roles = roles
        self.p = p
        self.k = k
        self.batches_per_epoch = batches_per_epoch
        self.seed = seed
        self.strict_role_balance = strict_role_balance
        self.by_label: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            self.by_label[label].append(idx)
        self.label_values = sorted(self.by_label)

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed)
        for _ in range(self.batches_per_epoch):
            if len(self.label_values) >= self.p:
                labels = rng.sample(self.label_values, self.p)
            else:
                labels = [rng.choice(self.label_values) for _ in range(self.p)]
            batch: list[int] = []
            for label in labels:
                pool = self.by_label[label]
                miku_pool = [idx for idx in pool if self.roles[idx] == 1]
                other_pool = [idx for idx in pool if self.roles[idx] == 0]
                selected: list[int] = []
                if self.strict_role_balance and self.k >= 2 and miku_pool and other_pool:
                    n_miku = self.k // 2
                    n_other = self.k - n_miku
                    selected.extend(rng.choice(miku_pool) for _ in range(n_miku))
                    selected.extend(rng.choice(other_pool) for _ in range(n_other))
                elif self.k >= 2 and miku_pool and other_pool:
                    selected.append(rng.choice(miku_pool))
                    selected.append(rng.choice(other_pool))
                while len(selected) < self.k:
                    selected.append(rng.choice(pool))
                rng.shuffle(selected)
                batch.extend(selected[: self.k])
            yield batch


class TimmFeatureBackbone(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model(x)
        if isinstance(feat, (tuple, list)):
            feat = feat[0]
        if feat.ndim == 4:
            feat = F.adaptive_avg_pool2d(feat, output_size=1).flatten(1)
        elif feat.ndim == 3:
            feat = feat.mean(dim=1)
        elif feat.ndim > 2:
            feat = feat.flatten(1)
        return feat


class StyleEncoder(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        embed_dim: int,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        backbone_local_dir: Path | None = None,
    ) -> None:
        super().__init__()
        backbone, feat_dim = build_backbone(
            backbone_name,
            pretrained=pretrained,
            local_dir=backbone_local_dir,
        )
        self.backbone = backbone
        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )
        self.classifier = nn.Linear(embed_dim, num_classes, bias=False)
        self.embed_dim = int(embed_dim)

    def train(self, mode: bool = True) -> "StyleEncoder":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.freeze_backbone:
            with torch.no_grad():
                feat = self.backbone(x)
        else:
            feat = self.backbone(x)
        emb = F.normalize(self.proj(feat), dim=1)
        logits = self.classifier(emb)
        return emb, logits


def resolve_backbone_name(backbone_name: str) -> str:
    return TIMM_BACKBONE_ALIASES.get(backbone_name, backbone_name)


def build_backbone(
    backbone_name: str,
    pretrained: bool,
    local_dir: Path | None = None,
) -> tuple[nn.Module, int]:
    if local_dir is not None:
        return build_timm_backbone_from_local(local_dir)
    resolved = resolve_backbone_name(backbone_name)
    if resolved in {"resnet18", "resnet50"}:
        return build_resnet_backbone(resolved, pretrained=pretrained)
    return build_timm_backbone(resolved, pretrained=pretrained)


def build_resnet_backbone(backbone_name: str, pretrained: bool) -> tuple[nn.Module, int]:
    def strip_fc(model: nn.Module) -> tuple[nn.Module, int]:
        feat_dim = int(model.fc.in_features)  # type: ignore[attr-defined]
        model.fc = nn.Identity()  # type: ignore[attr-defined]
        return model, feat_dim

    weights = None
    if pretrained:
        try:
            if backbone_name == "resnet18":
                weights = models.ResNet18_Weights.DEFAULT
            elif backbone_name == "resnet50":
                weights = models.ResNet50_Weights.DEFAULT
        except Exception:
            weights = None
    try:
        if backbone_name == "resnet18":
            return strip_fc(models.resnet18(weights=weights))
        if backbone_name == "resnet50":
            return strip_fc(models.resnet50(weights=weights))
    except Exception as exc:
        if not pretrained:
            raise
        print(f"ImageNet weight load failed, falling back to random init: {exc!r}")
        if backbone_name == "resnet18":
            return strip_fc(models.resnet18(weights=None))
        if backbone_name == "resnet50":
            return strip_fc(models.resnet50(weights=None))
    raise ValueError(f"Unsupported backbone: {backbone_name}")


def build_timm_backbone(backbone_name: str, pretrained: bool) -> tuple[nn.Module, int]:
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required for non-ResNet backbones. Install it with `pip install timm`."
        ) from exc

    try:
        model = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
    except TypeError:
        model = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
    feat_dim = getattr(model, "num_features", None)
    if feat_dim is None:
        raise RuntimeError(
            f"Could not infer feature dimension for timm backbone: {backbone_name}"
        )
    return TimmFeatureBackbone(model), int(feat_dim)


def load_local_state_dict(local_dir: Path) -> dict[str, torch.Tensor]:
    safetensors_path = local_dir / "model.safetensors"
    bin_path = local_dir / "pytorch_model.bin"
    if safetensors_path.exists():
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "safetensors is required to load model.safetensors. "
                "Install it or provide pytorch_model.bin."
            ) from exc
        return load_file(str(safetensors_path))
    if bin_path.exists():
        state = torch.load(bin_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        return state
    raise FileNotFoundError(
        f"Missing model.safetensors or pytorch_model.bin under {local_dir}"
    )


def build_timm_backbone_from_local(local_dir: Path) -> tuple[nn.Module, int]:
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required for local timm/HF backbones. Install it with `pip install timm`."
        ) from exc

    local_dir = Path(local_dir)
    config_path = local_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json under {local_dir}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    architecture = cfg.get("architecture")
    if not architecture:
        raise RuntimeError(f"Missing `architecture` in {config_path}")
    model_args = dict(cfg.get("model_args") or {})
    num_classes = int(cfg.get("num_classes") or cfg.get("pretrained_cfg", {}).get("num_classes") or 0)
    global_pool = cfg.get("global_pool") or cfg.get("pretrained_cfg", {}).get("global_pool") or "avg"
    model = timm.create_model(
        architecture,
        pretrained=False,
        num_classes=num_classes,
        **model_args,
    )
    state = load_local_state_dict(local_dir)
    missing, unexpected = model.load_state_dict(state, strict=False)
    meaningful_missing = [key for key in missing if not key.startswith("head.")]
    if meaningful_missing:
        print(f"Local backbone load missing keys: {meaningful_missing[:10]}")
    if unexpected:
        print(f"Local backbone load unexpected keys: {unexpected[:10]}")
    if hasattr(model, "reset_classifier"):
        model.reset_classifier(0, global_pool=global_pool)
    feat_dim = getattr(model, "num_features", None)
    if feat_dim is None:
        feat_dim = int(cfg.get("num_features") or 0)
    if not feat_dim:
        raise RuntimeError(f"Could not infer feature dimension from {local_dir}")
    return TimmFeatureBackbone(model), int(feat_dim)


def make_transforms(args: argparse.Namespace) -> tuple[Any, EvalViewTransform]:
    mean, std = normalization_stats(args.normalize_mode)
    prefix: list[Any] = [PadToSquare(fill=255)] if args.pad_square else []
    if args.train_views == "full_local_pair":
        train_tfm = TrainFullLocalPairTransform(
            resize_size=args.resize_size,
            image_size=args.image_size,
            local_crop_min=args.local_train_crop_min,
            local_crop_max=args.local_train_crop_max,
            mean=mean,
            std=std,
            pad_square=args.pad_square,
        )
    else:
        train_tfm = transforms.Compose(
            prefix
            + [
                transforms.Resize(args.resize_size, antialias=True),
                transforms.RandomResizedCrop(
                    args.image_size,
                    scale=(0.70, 1.0),
                    ratio=(0.75, 1.33),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    eval_tfm = EvalViewTransform(
        resize_size=args.resize_size,
        image_size=args.image_size,
        eval_views=args.eval_views,
        local_crop_fraction=args.local_crop_fraction,
        normalize_mode=args.normalize_mode,
        pad_square=args.pad_square,
    )
    return train_tfm, eval_tfm


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    roles: torch.Tensor | None = None,
    cross_role_positive_weight: float = 1.0,
    same_role_negative_weight: float = 1.0,
) -> torch.Tensor:
    if embeddings.size(0) <= 1:
        return embeddings.new_tensor(0.0)
    labels = labels.view(-1, 1)
    same_label = torch.eq(labels, labels.T).to(embeddings.device)
    logits = embeddings @ embeddings.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(same_label.size(0), device=embeddings.device, dtype=torch.bool)
    positive_weights = same_label.float() * (~self_mask).float()
    denominator_weights = (~self_mask).float()
    if roles is not None:
        roles = roles.view(-1, 1).to(embeddings.device)
        same_role = torch.eq(roles, roles.T)
        if float(cross_role_positive_weight) != 1.0:
            cross_role_positive = same_label & (~same_role) & (~self_mask)
            positive_weights = positive_weights + (
                cross_role_positive.float() * (float(cross_role_positive_weight) - 1.0)
            )
        if float(same_role_negative_weight) != 1.0:
            same_role_negative = (~same_label) & same_role & (~self_mask)
            denominator_weights = denominator_weights + (
                same_role_negative.float() * (float(same_role_negative_weight) - 1.0)
            )
    denominator_weights = denominator_weights.clamp_min(0.0)
    exp_logits = torch.exp(logits) * denominator_weights
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positives = positive_weights.sum(dim=1)
    valid = positives > 0
    if not valid.any():
        return embeddings.new_tensor(0.0)
    mean_log_prob_pos = (positive_weights * log_prob).sum(dim=1)[valid] / positives[valid]
    return -mean_log_prob_pos.mean()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    return torch.device(name)


def load_trusted_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


@torch.no_grad()
def encode_records(
    model: StyleEncoder,
    records: list[ImageRecord],
    transform: Any,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    model.eval()
    ds = EvalImageDataset(records, transform)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    out = np.zeros((len(records), model.embed_dim), dtype=np.float32)
    for x, idx in loader:
        if x.ndim == 5:
            b, v, c, h, w = x.shape
            x = x.view(b * v, c, h, w).to(device, non_blocking=True)
            emb, _ = model(x)
            emb = emb.view(b, v, -1).mean(dim=1)
            emb = F.normalize(emb, dim=1)
        else:
            x = x.to(device, non_blocking=True)
            emb, _ = model(x)
        out[idx.numpy()] = emb.detach().cpu().numpy().astype(np.float32)
    return out


def split_gallery_query_random(
    records: list[ImageRecord],
    seed: int,
    gallery_ratio: float,
) -> tuple[list[int], list[int]]:
    by_artist: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        by_artist[rec.artist_key].append(i)
    gallery: list[int] = []
    query: list[int] = []
    for artist, idxs in sorted(by_artist.items()):
        rng = random.Random(f"{seed}:{artist}:mixed")
        idxs = list(idxs)
        rng.shuffle(idxs)
        if len(idxs) < 2:
            continue
        n_gallery = max(1, min(len(idxs) - 1, int(round(len(idxs) * gallery_ratio))))
        gallery.extend(idxs[:n_gallery])
        query.extend(idxs[n_gallery:])
    return gallery, query


def split_gallery_query_cross(
    records: list[ImageRecord],
    direction: str,
) -> tuple[list[int], list[int]]:
    if direction not in {"miku_to_other", "other_to_miku"}:
        raise ValueError(direction)
    gallery_role = "other" if direction == "miku_to_other" else "miku"
    query_role = "miku" if direction == "miku_to_other" else "other"
    by_artist: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, rec in enumerate(records):
        by_artist[rec.artist_key][rec.role].append(i)
    gallery: list[int] = []
    query: list[int] = []
    for roles in by_artist.values():
        if roles[gallery_role] and roles[query_role]:
            gallery.extend(roles[gallery_role])
            query.extend(roles[query_role])
    return gallery, query


def average_precision(matches: np.ndarray) -> float:
    positives = int(matches.sum())
    if positives == 0:
        return float("nan")
    precision_at_k = np.cumsum(matches) / (np.arange(len(matches)) + 1)
    return float((precision_at_k * matches).sum() / positives)


def evaluate_retrieval(
    records: list[ImageRecord],
    embeddings: np.ndarray,
    mode: str,
    seed: int,
    gallery_ratio: float,
    failure_limit: int = 50,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if mode == "random":
        gallery, query = split_gallery_query_random(records, seed, gallery_ratio)
    else:
        gallery, query = split_gallery_query_cross(records, mode)
    if not gallery or not query:
        return {
            "mode": mode,
            "n_gallery": len(gallery),
            "n_query": len(query),
            "n_valid_query": 0,
            "mAP": None,
            "R@1": None,
            "R@5": None,
            "R@10": None,
        }, []

    gallery_emb = embeddings[gallery]
    gallery_artists = np.array([records[i].artist_key for i in gallery])
    aps: list[float] = []
    recalls = {1: [], 5: [], 10: []}
    failures: list[dict[str, Any]] = []

    for qi in query:
        q_artist = records[qi].artist_key
        positives = gallery_artists == q_artist
        if not positives.any():
            continue
        sims = gallery_emb @ embeddings[qi]
        order = np.argsort(-sims)
        matches = positives[order].astype(np.float32)
        ap = average_precision(matches)
        if math.isnan(ap):
            continue
        aps.append(ap)
        for k in recalls:
            recalls[k].append(float(matches[: min(k, len(matches))].max() > 0))
        if matches[0] <= 0:
            top_idx = gallery[int(order[0])]
            failures.append(
                {
                    "mode": mode,
                    "query_path": records[qi].rel_path,
                    "query_artist": q_artist,
                    "query_role": records[qi].role,
                    "top1_path": records[top_idx].rel_path,
                    "top1_artist": records[top_idx].artist_key,
                    "top1_role": records[top_idx].role,
                    "top1_score": float(sims[order[0]]),
                    "query_ap": ap,
                }
            )

    metrics = {
        "mode": mode,
        "n_gallery": len(gallery),
        "n_query": len(query),
        "n_valid_query": len(aps),
        "n_artists": len({records[i].artist_key for i in gallery + query}),
        "mAP": float(np.mean(aps)) if aps else None,
        "R@1": float(np.mean(recalls[1])) if recalls[1] else None,
        "R@5": float(np.mean(recalls[5])) if recalls[5] else None,
        "R@10": float(np.mean(recalls[10])) if recalls[10] else None,
    }
    failures.sort(key=lambda row: (row["query_ap"], -row["top1_score"]))
    return metrics, failures[:failure_limit]


def subset_by_artists(records: list[ImageRecord], artists: list[str]) -> list[ImageRecord]:
    artist_set = set(artists)
    return [rec for rec in records if rec.artist_key in artist_set]


def reliable_artists(records: list[ImageRecord], min_images: int) -> list[str]:
    counts = Counter(rec.artist_key for rec in records)
    return sorted(artist for artist, count in counts.items() if count >= min_images)


def weighted_mean(values: list[float], weights: list[float]) -> float | None:
    valid = [
        (float(value), max(0.0, float(weight)))
        for value, weight in zip(values, weights)
        if value is not None and max(0.0, float(weight)) > 0
    ]
    if not valid:
        return None
    numerator = sum(value * weight for value, weight in valid)
    denominator = sum(weight for _value, weight in valid)
    return float(numerator / max(denominator, 1e-12))


def summarize_metrics(
    metrics: dict[str, dict[str, Any]],
    miku_to_other_weight: float = 1.0,
    other_to_miku_weight: float = 1.0,
) -> dict[str, Any]:
    out: dict[str, Any] = dict(metrics)
    for split in ("val", "test"):
        values = []
        for mode in ("miku_to_other", "other_to_miku"):
            value = metrics.get(f"{split}_{mode}", {}).get("mAP")
            if value is not None:
                values.append(float(value))
        out[f"{split}_cross_content_mean_mAP"] = float(np.mean(values)) if values else None
        r1_values = []
        for mode in ("miku_to_other", "other_to_miku"):
            value = metrics.get(f"{split}_{mode}", {}).get("R@1")
            if value is not None:
                r1_values.append(float(value))
        out[f"{split}_cross_content_mean_R@1"] = float(np.mean(r1_values)) if r1_values else None
        map_values = [
            metrics.get(f"{split}_miku_to_other", {}).get("mAP"),
            metrics.get(f"{split}_other_to_miku", {}).get("mAP"),
        ]
        r1_pair_values = [
            metrics.get(f"{split}_miku_to_other", {}).get("R@1"),
            metrics.get(f"{split}_other_to_miku", {}).get("R@1"),
        ]
        weights = [miku_to_other_weight, other_to_miku_weight]
        out[f"{split}_cross_content_weighted_mAP"] = weighted_mean(map_values, weights)
        out[f"{split}_cross_content_weighted_R@1"] = weighted_mean(r1_pair_values, weights)
    return out


def evaluate_all_splits(
    model: StyleEncoder,
    records: list[ImageRecord],
    split: dict[str, list[str]],
    eval_tfm: Any,
    args: argparse.Namespace,
    device: torch.device,
    failures_prefix: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_failures: list[dict[str, Any]] = []
    metrics: dict[str, dict[str, Any]] = {}
    for split_name in ("val", "test"):
        split_records = subset_by_artists(records, split[split_name])
        if not split_records:
            continue
        emb = encode_records(
            model,
            split_records,
            eval_tfm,
            device,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
        )
        for mode in ("random", "miku_to_other", "other_to_miku"):
            key = f"{split_name}_{mode}"
            metrics[key], failures = evaluate_retrieval(
                split_records,
                emb,
                mode=mode,
                seed=args.seed,
                gallery_ratio=args.gallery_ratio,
                failure_limit=100 if split_name == "test" else 20,
            )
            for row in failures:
                row["eval_split"] = split_name
                row["checkpoint"] = failures_prefix or ""
            if split_name == "test":
                all_failures.extend(failures)

        reliable = reliable_artists(split_records, args.reliable_min_images)
        if reliable:
            reliable_records = subset_by_artists(split_records, reliable)
            reliable_emb = encode_records(
                model,
                reliable_records,
                eval_tfm,
                device,
                batch_size=args.eval_batch_size,
                num_workers=args.num_workers,
            )
            key = f"{split_name}_random_reliable{args.reliable_min_images}"
            metrics[key], _ = evaluate_retrieval(
                reliable_records,
                reliable_emb,
                mode="random",
                seed=args.seed,
                gallery_ratio=args.gallery_ratio,
                failure_limit=0,
            )
    return summarize_metrics(
        metrics,
        miku_to_other_weight=args.selection_miku_to_other_weight,
        other_to_miku_weight=args.selection_other_to_miku_weight,
    ), all_failures


def checkpoint_selection_metric_name(args: argparse.Namespace) -> str:
    if (
        abs(float(args.selection_miku_to_other_weight) - 1.0) > 1e-8
        or abs(float(args.selection_other_to_miku_weight) - 1.0) > 1e-8
    ):
        return "val_cross_content_weighted_mAP"
    return "val_cross_content_mean_mAP"


def train_one_epoch(
    model: StyleEncoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    totals = Counter()
    use_amp = device.type == "cuda" and not args.no_amp
    for x, labels, roles in loader:
        view_count = 1
        paired_shape = None
        if x.ndim == 5:
            b, v, c, h, w = x.shape
            view_count = int(v)
            paired_shape = (b, v)
            x = x.reshape(b * v, c, h, w)
            labels_for_loss = labels.repeat_interleave(v)
            roles_for_loss = roles.repeat_interleave(v)
        else:
            labels_for_loss = labels
            roles_for_loss = roles
        x = x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        labels_for_loss = labels_for_loss.to(device, non_blocking=True)
        roles_for_loss = roles_for_loss.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if use_amp and hasattr(torch, "amp"):
            amp_context = torch.amp.autocast(device_type="cuda", enabled=True)
        elif use_amp:
            amp_context = torch.cuda.amp.autocast(enabled=True)
        else:
            amp_context = nullcontext()
        with amp_context:
            emb, logits = model(x)
            ce = F.cross_entropy(logits, labels_for_loss, label_smoothing=args.label_smoothing)
            supcon = supervised_contrastive_loss(
                emb,
                labels_for_loss,
                args.temperature,
                roles=roles_for_loss,
                cross_role_positive_weight=args.cross_role_positive_weight,
                same_role_negative_weight=args.same_role_negative_weight,
            )
            consistency = emb.new_tensor(0.0)
            if (
                args.view_consistency_weight > 0
                and paired_shape is not None
                and paired_shape[1] >= 2
            ):
                emb_pair = emb.reshape(paired_shape[0], paired_shape[1], -1)
                consistency = (1.0 - (emb_pair[:, 0] * emb_pair[:, 1]).sum(dim=1)).mean()
            loss = (
                args.ce_weight * ce
                + args.supcon_weight * supcon
                + args.view_consistency_weight * consistency
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = int(labels_for_loss.size(0))
        totals["n"] += batch_size
        totals["loss"] += float(loss.detach().cpu()) * batch_size
        totals["ce"] += float(ce.detach().cpu()) * batch_size
        totals["supcon"] += float(supcon.detach().cpu()) * batch_size
        totals["consistency"] += float(consistency.detach().cpu()) * batch_size
        preds = logits.argmax(dim=1)
        totals["correct"] += int((preds == labels_for_loss).sum().item())
    n = max(1, totals["n"])
    return {
        "loss": totals["loss"] / n,
        "ce": totals["ce"] / n,
        "supcon": totals["supcon"] / n,
        "consistency": totals["consistency"] / n,
        "train_acc": totals["correct"] / n,
    }


def save_checkpoint(
    path: Path,
    model: StyleEncoder,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_metric: float,
    args: argparse.Namespace,
    split: dict[str, list[str]],
    label_map: dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "args": to_jsonable(vars(args)),
            "split": split,
            "label_map": label_map,
        },
        path,
    )


def export_artist_centers(
    out_dir: Path,
    model: StyleEncoder,
    records: list[ImageRecord],
    eval_tfm: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    emb = encode_records(
        model,
        records,
        eval_tfm,
        device,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )
    by_artist: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_artist[rec.artist_key].append(idx)

    centers: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    artist_keys = sorted(by_artist)
    for artist in artist_keys:
        idxs = by_artist[artist]
        artist_emb = emb[idxs]
        center = artist_emb.mean(axis=0)
        center = center / max(float(np.linalg.norm(center)), 1e-12)
        sims = artist_emb @ center
        centers.append(center.astype(np.float32))
        roles = Counter(records[i].role for i in idxs)
        rows.append(
            {
                "artist_key": artist,
                "n_images": len(idxs),
                "miku_count": roles["miku"],
                "other_count": roles["other"],
                "mean_center_sim": float(sims.mean()),
                "min_center_sim": float(sims.min()),
                "max_center_sim": float(sims.max()),
            }
        )
    center_tensor = torch.from_numpy(np.stack(centers, axis=0))
    torch.save(
        {
            "artist_keys": artist_keys,
            "centers": center_tensor,
            "rows": rows,
            "embed_dim": int(center_tensor.shape[1]),
        },
        out_dir / "artist_style_centers_minimal.pt",
    )
    write_csv(out_dir / "artist_style_centers.csv", rows)


def make_report(
    out_dir: Path,
    args: argparse.Namespace,
    split: dict[str, list[str]],
    initial: dict[str, Any],
    best: dict[str, Any],
) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{100 * value:.2f}%"
        return str(value)

    rows = []
    for key in [
        "val_cross_content_mean_mAP",
        "test_cross_content_mean_mAP",
        "test_random",
        "test_miku_to_other",
        "test_other_to_miku",
    ]:
        if key in ("test_random", "test_miku_to_other", "test_other_to_miku"):
            init_map = initial.get(key, {}).get("mAP")
            best_map = best.get(key, {}).get("mAP")
            init_r1 = initial.get(key, {}).get("R@1")
            best_r1 = best.get(key, {}).get("R@1")
        else:
            init_map = initial.get(key)
            best_map = best.get(key)
            init_r1 = initial.get(key.replace("mAP", "R@1"))
            best_r1 = best.get(key.replace("mAP", "R@1"))
        rows.append((key, init_map, best_map, init_r1, best_r1))

    lines = [
        "# Minimal Style Representation Run",
        "",
        f"Run ID: `{args.run_id}`",
        f"Backbone: `{args.backbone}`",
        f"Backbone local dir: `{args.backbone_local_dir}`",
        f"Freeze backbone: `{args.freeze_backbone}`",
        f"Eval views: `{args.eval_views}`",
        f"Normalize mode: `{args.normalize_mode}`",
        f"Pad square: `{args.pad_square}`",
        "",
        "## Data Split",
        "",
        f"- train artists: {len(split['train'])}",
        f"- val artists: {len(split['val'])}",
        f"- test artists: {len(split['test'])}",
        "",
        "## Metrics",
        "",
        "| Metric | Initial mAP | Best mAP | Initial R@1 | Best R@1 |",
        "|--------|------------:|---------:|------------:|---------:|",
    ]
    for key, init_map, best_map, init_r1, best_r1 in rows:
        lines.append(
            f"| `{key}` | {fmt(init_map)} | {fmt(best_map)} | {fmt(init_r1)} | {fmt(best_r1)} |"
        )
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `run_config.json`",
            "- `artist_holdout_split.json`",
            "- `initial_metrics.json`",
            "- `training_history.json`",
            "- `best_metrics.json`",
            "- `eval_only_metrics.json` when `--eval-only` is used",
            "- `test_top1_failures.csv`",
            "- `style_repr_best.pt`",
            "- `artist_style_centers_minimal.pt`",
            "- `artist_style_centers.csv`",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    out_dir = args.out_dir / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_metadata_records(args.dataset_dir)
    records = filter_and_cap_records(args, records)
    split = split_artists(records, args.train_ratio, args.val_ratio, args.seed)
    train_records = subset_by_artists(records, split["train"])
    label_map = {artist: i for i, artist in enumerate(split["train"])}
    train_tfm, eval_tfm = make_transforms(args)

    write_json(out_dir / "run_config.json", vars(args))
    write_json(out_dir / "artist_holdout_split.json", split)
    write_json(
        out_dir / "dataset_summary.json",
        {
            "n_records": len(records),
            "n_artists": len({r.artist_key for r in records}),
            "role_counts": dict(Counter(r.role for r in records)),
            "split_artist_counts": {k: len(v) for k, v in split.items()},
            "split_image_counts": {
                k: len(subset_by_artists(records, v)) for k, v in split.items()
            },
        },
    )

    print(f"Dataset: {args.dataset_dir}")
    print(f"Output: {out_dir}")
    print(f"Records: {len(records)} | artists: {len(set(r.artist_key for r in records))}")
    print(
        "Split artists:",
        {key: len(value) for key, value in split.items()},
        "| device:",
        device,
    )

    model = StyleEncoder(
        args.backbone,
        num_classes=len(label_map),
        embed_dim=args.embed_dim,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
        backbone_local_dir=args.backbone_local_dir,
    ).to(device)

    if args.resume_checkpoint is not None:
        ckpt = load_trusted_checkpoint(args.resume_checkpoint, device)
        model.load_state_dict(ckpt["model"])
        print(
            f"Loaded resume checkpoint: {args.resume_checkpoint} "
            f"(epoch={ckpt.get('epoch')}, best_metric={ckpt.get('best_metric')})"
        )
    elif args.eval_only:
        raise ValueError("--eval-only requires --resume-checkpoint")

    if args.eval_only:
        print(f"Evaluating checkpoint only with eval_views={args.eval_views}...")
        metrics, failures = evaluate_all_splits(
            model, records, split, eval_tfm, args, device, failures_prefix="eval_only"
        )
        write_json(out_dir / "eval_only_metrics.json", metrics)
        write_json(out_dir / "best_metrics.json", metrics)
        write_json(
            out_dir / "decision.json",
            {
                "eval_only": True,
                "source_checkpoint": str(args.resume_checkpoint),
                "eval_views": args.eval_views,
                "selection_metric": "not_applicable_eval_only",
                "test_cross_content_mean_mAP": metrics.get("test_cross_content_mean_mAP"),
                "test_cross_content_mean_R@1": metrics.get("test_cross_content_mean_R@1"),
                "test_random_mAP": metrics.get("test_random", {}).get("mAP"),
                "test_random_R@1": metrics.get("test_random", {}).get("R@1"),
            },
        )
        if failures:
            write_csv(out_dir / "test_top1_failures.csv", failures)
        export_artist_centers(out_dir, model, records, eval_tfm, args, device)
        make_report(out_dir, args, split, metrics, metrics)
        print(f"Done. Report: {out_dir / 'report.md'}")
        return

    train_ds = TrainImageDataset(train_records, label_map, train_tfm)
    labels = [label_map[rec.artist_key] for rec in train_records]
    roles = [1 if rec.role == "miku" else 0 for rec in train_records]
    batch_size = args.batch_p * args.batch_k
    batches_per_epoch = max(1, math.ceil(len(train_records) / batch_size))
    sampler = PKBatchSampler(
        labels,
        roles,
        p=args.batch_p,
        k=args.batch_k,
        batches_per_epoch=batches_per_epoch,
        seed=args.seed,
        strict_role_balance=args.strict_role_balanced_sampler,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters. Check --freeze-backbone and head setup.")
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and not args.no_amp)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * 0.05,
    )

    print("Evaluating initial encoder...")
    initial_metrics, _ = evaluate_all_splits(
        model, records, split, eval_tfm, args, device, failures_prefix="initial"
    )
    write_json(out_dir / "initial_metrics.json", initial_metrics)
    selection_metric_name = checkpoint_selection_metric_name(args)
    best_metric = initial_metrics.get(selection_metric_name)
    best_metric_float = float(best_metric) if best_metric is not None else -1.0
    best_metrics = initial_metrics
    best_epoch = 0
    history: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "phase": "initial",
            selection_metric_name: initial_metrics.get(selection_metric_name),
            "val_cross_content_mean_mAP": initial_metrics.get("val_cross_content_mean_mAP"),
            "val_cross_content_weighted_mAP": initial_metrics.get("val_cross_content_weighted_mAP"),
            "test_cross_content_mean_mAP": initial_metrics.get("test_cross_content_mean_mAP"),
            "test_cross_content_weighted_mAP": initial_metrics.get("test_cross_content_weighted_mAP"),
        }
    ]

    if args.epochs > 0:
        save_checkpoint(
            out_dir / "style_repr_initial.pt",
            model,
            optimizer,
            epoch=0,
            best_metric=best_metric_float,
            args=args,
            split=split,
            label_map=label_map,
        )
        save_checkpoint(
            out_dir / "style_repr_best.pt",
            model,
            optimizer,
            epoch=0,
            best_metric=best_metric_float,
            args=args,
            split=split,
            label_map=label_map,
        )

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_stats = train_one_epoch(model, train_loader, optimizer, scaler, args, device)
        scheduler.step()
        metrics, _ = evaluate_all_splits(
            model, records, split, eval_tfm, args, device, failures_prefix=f"epoch{epoch}"
        )
        val_metric = metrics.get(selection_metric_name)
        val_metric_float = float(val_metric) if val_metric is not None else -1.0
        row = {
            "epoch": epoch,
            "elapsed_sec": time.time() - t0,
            "lr": optimizer.param_groups[0]["lr"],
            **train_stats,
            selection_metric_name: metrics.get(selection_metric_name),
            "val_cross_content_mean_mAP": metrics.get("val_cross_content_mean_mAP"),
            "val_cross_content_mean_R@1": metrics.get("val_cross_content_mean_R@1"),
            "val_cross_content_weighted_mAP": metrics.get("val_cross_content_weighted_mAP"),
            "val_cross_content_weighted_R@1": metrics.get("val_cross_content_weighted_R@1"),
            "test_cross_content_mean_mAP": metrics.get("test_cross_content_mean_mAP"),
            "test_cross_content_mean_R@1": metrics.get("test_cross_content_mean_R@1"),
            "test_cross_content_weighted_mAP": metrics.get("test_cross_content_weighted_mAP"),
            "test_cross_content_weighted_R@1": metrics.get("test_cross_content_weighted_R@1"),
        }
        history.append(row)
        write_json(out_dir / "training_history.json", history)
        print(
            f"epoch {epoch:03d} loss={train_stats['loss']:.4f} "
            f"train_acc={train_stats['train_acc']:.3f} "
            f"{selection_metric_name}={val_metric_float:.4f} "
            f"test_xcontent_mAP={row['test_cross_content_mean_mAP']}"
        )
        if args.save_every_epoch:
            save_checkpoint(
                out_dir / f"style_repr_epoch{epoch:03d}.pt",
                model,
                optimizer,
                epoch=epoch,
                best_metric=max(best_metric_float, val_metric_float),
                args=args,
                split=split,
                label_map=label_map,
            )
        if val_metric_float > best_metric_float:
            best_metric_float = val_metric_float
            best_epoch = epoch
            best_metrics = metrics
            save_checkpoint(
                out_dir / "style_repr_best.pt",
                model,
                optimizer,
                epoch=epoch,
                best_metric=best_metric_float,
                args=args,
                split=split,
                label_map=label_map,
            )

    if args.epochs == 0:
        save_checkpoint(
            out_dir / "style_repr_best.pt",
            model,
            optimizer,
            epoch=0,
            best_metric=best_metric_float,
            args=args,
            split=split,
            label_map=label_map,
        )
    elif not (out_dir / "style_repr_best.pt").exists():
        save_checkpoint(
            out_dir / "style_repr_best.pt",
            model,
            optimizer,
            epoch=best_epoch,
            best_metric=best_metric_float,
            args=args,
            split=split,
            label_map=label_map,
        )

    ckpt = load_trusted_checkpoint(out_dir / "style_repr_best.pt", device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded best checkpoint from epoch {ckpt['epoch']} with val metric {ckpt['best_metric']:.4f}")
    best_metrics, failures = evaluate_all_splits(
        model, records, split, eval_tfm, args, device, failures_prefix="best"
    )
    write_json(out_dir / "best_metrics.json", best_metrics)
    write_json(
        out_dir / "decision.json",
        {
            "best_epoch": int(ckpt["epoch"]),
            "selection_metric": selection_metric_name,
            "selection_miku_to_other_weight": args.selection_miku_to_other_weight,
            "selection_other_to_miku_weight": args.selection_other_to_miku_weight,
            "initial_selection_metric": initial_metrics.get(selection_metric_name),
            "best_selection_metric": best_metrics.get(selection_metric_name),
            "initial_val_cross_content_mean_mAP": initial_metrics.get(
                "val_cross_content_mean_mAP"
            ),
            "initial_val_cross_content_weighted_mAP": initial_metrics.get(
                "val_cross_content_weighted_mAP"
            ),
            "best_val_cross_content_mean_mAP": best_metrics.get(
                "val_cross_content_mean_mAP"
            ),
            "best_val_cross_content_weighted_mAP": best_metrics.get(
                "val_cross_content_weighted_mAP"
            ),
            "initial_test_cross_content_mean_mAP": initial_metrics.get(
                "test_cross_content_mean_mAP"
            ),
            "initial_test_cross_content_weighted_mAP": initial_metrics.get(
                "test_cross_content_weighted_mAP"
            ),
            "best_test_cross_content_mean_mAP": best_metrics.get(
                "test_cross_content_mean_mAP"
            ),
            "best_test_cross_content_weighted_mAP": best_metrics.get(
                "test_cross_content_weighted_mAP"
            ),
            "test_delta_mAP": (
                None
                if initial_metrics.get("test_cross_content_mean_mAP") is None
                or best_metrics.get("test_cross_content_mean_mAP") is None
                else float(best_metrics["test_cross_content_mean_mAP"])
                - float(initial_metrics["test_cross_content_mean_mAP"])
            ),
            "promote_if_test_delta_ge_0.03": (
                best_metrics.get("test_cross_content_mean_mAP") is not None
                and initial_metrics.get("test_cross_content_mean_mAP") is not None
                and float(best_metrics["test_cross_content_mean_mAP"])
                - float(initial_metrics["test_cross_content_mean_mAP"])
                >= 0.03
            ),
        },
    )
    if failures:
        write_csv(out_dir / "test_top1_failures.csv", failures)
    export_artist_centers(out_dir, model, records, eval_tfm, args, device)
    make_report(out_dir, args, split, initial_metrics, best_metrics)
    print(f"Done. Report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
