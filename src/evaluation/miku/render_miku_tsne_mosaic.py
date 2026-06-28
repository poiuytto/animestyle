"""Render a t-SNE thumbnail mosaic for the Miku-centered Pixiv dataset.

The figure is intended to mirror the ASRD-style black-background thumbnail map:
each image is embedded by the ASRSE M3 encoder, reduced with PCA+t-SNE, and
drawn as a small square thumbnail at its 2-D coordinate.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    artist_id: str
    artist_name: str
    is_miku: bool
    file_path: Path


class GeMPool(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=self.eps).pow(self.p)
        x = F.avg_pool2d(x, (x.size(-2), x.size(-1)))
        return x.pow(1.0 / self.p).flatten(1)


class ASRSEModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.gem = GeMPool(p=3.0)
        self.bn_neck = nn.BatchNorm1d(2048)
        self.cls = nn.Linear(2048, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        pooled = self.gem(feat)
        neck = self.bn_neck(pooled)
        return F.normalize(neck, dim=1)


class MikuImageDataset(Dataset):
    def __init__(self, records: list[ImageRecord], tfm: transforms.Compose):
        self.records = records
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(record.file_path) as img:
            img = img.convert("RGB")
            return self.tfm(img), index


def load_records(dataset_root: Path, max_images: int | None) -> list[ImageRecord]:
    metadata_path = dataset_root / "metadata.csv"
    records: list[ImageRecord] = []
    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            path = dataset_root / "images" / row["file_path"]
            if not path.exists():
                continue
            records.append(
                ImageRecord(
                    image_id=row["image_id"],
                    artist_id=row["artist_id"],
                    artist_name=row["artist_name"],
                    is_miku=row["is_miku"].strip().lower() == "true",
                    file_path=path,
                )
            )
    records.sort(key=lambda r: (r.artist_id, not r.is_miku, r.file_path.name))
    if max_images is not None:
        records = records[:max_images]
    return records


def load_model(checkpoint: Path, device: torch.device) -> ASRSEModel:
    state = torch.load(checkpoint, map_location="cpu")
    num_classes = int(state["cls.weight"].shape[0])
    model = ASRSEModel(num_classes=num_classes)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected[:5]}")
    missing = [key for key in missing if not key.startswith("cls.")]
    if missing:
        raise RuntimeError(f"Missing checkpoint keys: {missing[:5]}")
    model.to(device)
    model.eval()
    return model


def make_transform(resize_size: int, input_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


@torch.inference_mode()
def extract_embeddings(
    records: list[ImageRecord],
    checkpoint: Path,
    cache_path: Path,
    batch_size: int,
    num_workers: int,
    resize_size: int,
    input_size: int,
    force: bool,
) -> np.ndarray:
    if cache_path.exists() and not force:
        cached = np.load(cache_path, allow_pickle=True)
        if len(cached["paths"]) == len(records):
            print(f"Using cached embeddings: {cache_path}")
            return cached["embeddings"].astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting ASRSE embeddings on {device} for {len(records)} images")
    model = load_model(checkpoint, device)
    dataset = MikuImageDataset(records, make_transform(resize_size, input_size))
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    embeddings = np.zeros((len(records), 2048), dtype=np.float32)
    seen = 0
    for images, indices in loader:
        images = images.to(device, non_blocking=True)
        out = model(images).cpu().numpy().astype(np.float32)
        embeddings[indices.numpy()] = out
        seen += len(indices)
        if seen % max(batch_size * 10, 1) == 0 or seen == len(records):
            print(f"  encoded {seen}/{len(records)}")

    np.savez_compressed(
        cache_path,
        embeddings=embeddings,
        paths=np.array([str(r.file_path) for r in records], dtype=object),
        artist_ids=np.array([r.artist_id for r in records], dtype=object),
        is_miku=np.array([r.is_miku for r in records], dtype=bool),
    )
    print(f"Saved embeddings: {cache_path}")
    return embeddings


def compute_tsne(
    embeddings: np.ndarray,
    cache_path: Path,
    seed: int,
    perplexity: float,
    force: bool,
) -> np.ndarray:
    if cache_path.exists() and not force:
        cached = np.load(cache_path)
        if len(cached["coords"]) == len(embeddings):
            print(f"Using cached t-SNE coordinates: {cache_path}")
            return cached["coords"].astype(np.float32)

    n = len(embeddings)
    pca_dims = min(50, embeddings.shape[1], n - 1)
    print(f"Running PCA to {pca_dims} dims before t-SNE")
    reduced = PCA(n_components=pca_dims, random_state=seed).fit_transform(embeddings)
    effective_perplexity = min(float(perplexity), max(5.0, (n - 1) / 3.0))
    print(f"Running t-SNE: n={n}, perplexity={effective_perplexity:.1f}")
    kwargs = {
        "n_components": 2,
        "perplexity": effective_perplexity,
        "learning_rate": "auto",
        "init": "pca",
        "random_state": seed,
        "verbose": 1,
    }
    if "max_iter" in inspect.signature(TSNE).parameters:
        kwargs["max_iter"] = 1500
    else:
        kwargs["n_iter"] = 1500
    coords = TSNE(**kwargs).fit_transform(reduced).astype(np.float32)
    np.savez_compressed(cache_path, coords=coords)
    print(f"Saved t-SNE coordinates: {cache_path}")
    return coords


def square_thumbnail(path: Path, size: int) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        img = img.crop((left, top, left + side, top + side))
        return img.resize((size, size), Image.Resampling.LANCZOS)


def normalize_coords(
    coords: np.ndarray,
    canvas_width: int,
    canvas_height: int,
    thumb_size: int,
    margin: int,
) -> np.ndarray:
    lo = np.percentile(coords, 0.5, axis=0)
    hi = np.percentile(coords, 99.5, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    norm = np.clip((coords - lo) / span, 0.0, 1.0)
    x = margin + norm[:, 0] * (canvas_width - 2 * margin - thumb_size)
    y = margin + (1.0 - norm[:, 1]) * (canvas_height - 2 * margin - thumb_size)
    return np.stack([x, y], axis=1).astype(np.int32)


def render_mosaic(
    records: list[ImageRecord],
    coords: np.ndarray,
    out_path: Path,
    canvas_width: int,
    canvas_height: int,
    thumb_size: int,
    margin: int,
    outline: bool,
    transparent_background: bool,
) -> None:
    if transparent_background:
        canvas = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
    else:
        canvas = Image.new("RGB", (canvas_width, canvas_height), "black")
    draw = ImageDraw.Draw(canvas)
    positions = normalize_coords(coords, canvas_width, canvas_height, thumb_size, margin)

    order = np.argsort(positions[:, 1] + positions[:, 0] * 0.001)
    for idx in order:
        record = records[int(idx)]
        thumb = square_thumbnail(record.file_path, thumb_size)
        x, y = positions[int(idx)]
        canvas.paste(thumb, (int(x), int(y)))
        if outline:
            color = (0, 220, 210) if record.is_miku else (240, 170, 70)
            draw.rectangle(
                [int(x), int(y), int(x) + thumb_size - 1, int(y) + thumb_size - 1],
                outline=color,
                width=1,
            )

    if outline:
        draw.rectangle([18, 18, 34, 34], outline=(0, 220, 210), width=2)
        draw.text((42, 18), "Miku", fill=(220, 220, 220))
        draw.rectangle([18, 44, 34, 60], outline=(240, 170, 70), width=2)
        draw.text((42, 44), "Other", fill=(220, 220, 220))

    canvas.save(out_path)
    print(f"Saved mosaic: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("data/miku_dataset"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/m3/M3_epochs60_asrse_best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/miku_tsne_mosaic"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--canvas-width", type=int, default=2600)
    parser.add_argument("--canvas-height", type=int, default=1900)
    parser.add_argument("--thumb-size", type=int, default=22)
    parser.add_argument("--margin", type=int, default=40)
    parser.add_argument("--perplexity", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--force-embeddings", action="store_true")
    parser.add_argument("--force-tsne", action="store_true")
    parser.add_argument("--transparent-background", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(args.dataset_root, args.max_images)
    if not records:
        raise RuntimeError(f"No images found under {args.dataset_root}")
    print(f"Loaded records: {len(records)}")

    suffix = f"_{len(records)}"
    emb_cache = args.out_dir / f"miku_asrse_m3_embeddings{suffix}.npz"
    tsne_cache = args.out_dir / f"miku_asrse_m3_tsne{suffix}.npz"
    embeddings = extract_embeddings(
        records=records,
        checkpoint=args.checkpoint,
        cache_path=emb_cache,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        resize_size=args.resize_size,
        input_size=args.input_size,
        force=args.force_embeddings,
    )
    coords = compute_tsne(
        embeddings=embeddings,
        cache_path=tsne_cache,
        seed=args.seed,
        perplexity=args.perplexity,
        force=args.force_tsne,
    )

    suffix_name = "_transparent" if args.transparent_background else ""
    pure_path = args.out_dir / f"miku_dataset_tsne_mosaic{suffix_name}.png"
    outline_path = args.out_dir / f"miku_dataset_tsne_mosaic_miku_outline{suffix_name}.png"
    render_mosaic(
        records,
        coords,
        pure_path,
        args.canvas_width,
        args.canvas_height,
        args.thumb_size,
        args.margin,
        outline=False,
        transparent_background=args.transparent_background,
    )
    render_mosaic(
        records,
        coords,
        outline_path,
        args.canvas_width,
        args.canvas_height,
        args.thumb_size,
        args.margin,
        outline=True,
        transparent_background=args.transparent_background,
    )

    summary = {
        "dataset_root": str(args.dataset_root),
        "checkpoint": str(args.checkpoint),
        "records": len(records),
        "canvas": [args.canvas_width, args.canvas_height],
        "thumb_size": args.thumb_size,
        "seed": args.seed,
        "perplexity": args.perplexity,
        "pure_mosaic": str(pure_path),
        "outline_mosaic": str(outline_path),
    }
    with (args.out_dir / "miku_dataset_tsne_mosaic_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
