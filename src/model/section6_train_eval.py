"""Train/evaluate ASRSE on the ASRD Section 6 5-fold protocol.

This script intentionally reads the ASR-main ``ASRDf`` fold tree directly, so
the train/test/query/gallery protocol matches ``data.ASRD.KCrossASRD``:

* fold k is held out for testing;
* the other four folds are training data;
* inside each held-out work, sorted character ids are split into query/gallery
  by the original 40/60 rule.

The model is the ASRSE recipe used elsewhere in this project:
torchvision ResNet50 ImageNet backbone + GeM + BNNeck.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.optim import SGD
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import Sampler
from torchvision import models


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASRDF = ROOT / "repro" / "asrd_section6" / "data_root" / "ASRDf"
DEFAULT_OUTPUT = ROOT / "repro" / "asrd_section6" / "asrse_section6"

ASRD_COUNTRY_CODE = {
    "US": "840",
    "GB": "826",
    "FR": "250",
    "KR": "410",
    "CA": "124",
    "FI": "246",
    "DE": "276",
    "CS": "203",
    "JP": "392",
    "CN": "156",
    "TW": "158",
    "HK": "344",
    "PL": "616",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)


@dataclass
class ImageRow:
    path: str
    wid: str
    cid: int
    pid: int
    camid: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ASRDF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folds", default="0,1,2,3,4", help="0-based folds, e.g. 0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--instances", type=int, default=4, help="K in PK sampling")
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--milestones", default="40,80")
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--warmup-factor", type=float, default=0.01)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--padding", type=int, default=10)
    parser.add_argument("--random-erasing", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--pretrain-path", default="", help="Torchvision ResNet50 checkpoint, 'none', or empty auto")
    parser.add_argument("--allow-download-pretrain", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-every", type=int, default=0, help="0 means evaluate final epoch only")
    parser.add_argument("--max-train-batches", type=int, default=0, help="Debug: cap train batches per epoch")
    parser.add_argument("--max-eval-batches", type=int, default=0, help="Debug: cap eval batches")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def fold_list(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("No folds selected")
    for fold in values:
        if fold < 0 or fold > 4:
            raise ValueError(f"Fold must be 0..4, got {fold}")
    return values


def milestone_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def resolve_asrdf(path: Path) -> Path:
    path = path.resolve()
    if (path / "ASRDf").is_dir():
        return path / "ASRDf"
    if path.name == "ASRDf" and path.is_dir():
        return path
    raise FileNotFoundError(f"Could not locate ASRDf fold tree under {path}")


def asrd_eval_pid(wid: str) -> int:
    prefix = wid[:2]
    if prefix not in ASRD_COUNTRY_CODE:
        raise KeyError(f"Unknown ASRD country prefix in work id {wid}")
    return int(ASRD_COUNTRY_CODE[prefix] + wid[2:])


def split_filename(path: Path) -> tuple[str, int]:
    parts = path.name.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected ASRD image filename: {path}")
    return parts[0], int(parts[1])


def iter_images(char_dir: Path) -> Iterable[Path]:
    for path in sorted(char_dir.iterdir()):
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTS:
            yield path


def scan_train_fold(fold_dir: Path, label_map: dict[str, int]) -> list[ImageRow]:
    rows: list[ImageRow] = []
    for work_dir in sorted([p for p in fold_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]):
        for char_dir in sorted([p for p in work_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]):
            for img_path in iter_images(char_dir):
                wid, cid = split_filename(img_path)
                rows.append(ImageRow(str(img_path), wid, cid, int(label_map[wid]), 0))
    return rows


def scan_test_fold(fold_dir: Path) -> tuple[list[ImageRow], list[ImageRow]]:
    query: list[ImageRow] = []
    gallery: list[ImageRow] = []
    for work_dir in sorted([p for p in fold_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]):
        characters = sorted(
            int(p.name)
            for p in work_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        boundary = max(int(len(characters) * 0.4), 1)
        query_chars = set(characters[:boundary])
        gallery_chars = set(characters[boundary:])
        for cid in characters:
            char_dir = work_dir / f"{cid:04d}"
            target = query if cid in query_chars else gallery
            for img_path in iter_images(char_dir):
                wid, file_cid = split_filename(img_path)
                target.append(ImageRow(str(img_path), wid, file_cid, asrd_eval_pid(wid), 1 if cid in query_chars else 0))
    return query, gallery


def build_fold_rows(asrdf: Path, fold: int) -> tuple[list[ImageRow], list[ImageRow], list[ImageRow], dict[str, int]]:
    fold_dirs = {int(p.name): p for p in asrdf.iterdir() if p.is_dir() and p.name.isdigit()}
    missing = sorted(set(range(5)) - set(fold_dirs))
    if missing:
        raise FileNotFoundError(f"ASRDf is missing folds: {missing}")

    train_wids = sorted(
        work_dir.name
        for fold_id, fold_dir in fold_dirs.items()
        if fold_id != fold
        for work_dir in fold_dir.iterdir()
        if work_dir.is_dir() and not work_dir.name.startswith(".")
    )
    label_map = {wid: idx for idx, wid in enumerate(train_wids)}
    train_rows: list[ImageRow] = []
    for fold_id, fold_dir in sorted(fold_dirs.items()):
        if fold_id != fold:
            train_rows.extend(scan_train_fold(fold_dir, label_map))
    query_rows, gallery_rows = scan_test_fold(fold_dirs[fold])
    return train_rows, query_rows, gallery_rows, label_map


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PILToTensorNoNumpy:
    def __call__(self, img: Image.Image) -> torch.Tensor:
        if img.mode != "RGB":
            img = img.convert("RGB")
        width, height = img.size
        data = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        return data.view(height, width, 3).permute(2, 0, 1).contiguous().float().div_(255.0)


class RandomErasingASR:
    """ASR-main style random erasing applied after normalization."""

    def __init__(self, probability: float = 0.5, sl: float = 0.02, sh: float = 0.4, r1: float = 0.3):
        self.probability = probability
        self.sl = sl
        self.sh = sh
        self.r1 = r1

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.uniform(0, 1) >= self.probability:
            return img
        for _ in range(100):
            area = img.size(1) * img.size(2)
            target_area = random.uniform(self.sl, self.sh) * area
            aspect_ratio = random.uniform(self.r1, 1 / self.r1)
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < img.size(2) and h < img.size(1):
                x1 = random.randint(0, img.size(1) - h)
                y1 = random.randint(0, img.size(2) - w)
                img[0, x1 : x1 + h, y1 : y1 + w] = NORM_MEAN[0]
                img[1, x1 : x1 + h, y1 : y1 + w] = NORM_MEAN[1]
                img[2, x1 : x1 + h, y1 : y1 + w] = NORM_MEAN[2]
                return img
        return img


def train_transform(input_size: int, padding: int, random_erasing: float) -> T.Compose:
    ops: list[object] = [
        T.Resize((input_size, input_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.Pad(padding),
        T.RandomCrop((input_size, input_size)),
        PILToTensorNoNumpy(),
        T.Normalize(NORM_MEAN, NORM_STD),
    ]
    if random_erasing > 0:
        ops.append(RandomErasingASR(probability=random_erasing))
    return T.Compose(ops)


def eval_transform(input_size: int) -> T.Compose:
    return T.Compose(
        [
            T.Resize((input_size, input_size)),
            PILToTensorNoNumpy(),
            T.Normalize(NORM_MEAN, NORM_STD),
        ]
    )


class TrainDataset(Dataset):
    def __init__(self, rows: list[ImageRow], transform: T.Compose):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        img = Image.open(row.path).convert("RGB")
        return self.transform(img), row.pid


class EvalDataset(Dataset):
    def __init__(self, rows: list[ImageRow], transform: T.Compose):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int, str]:
        row = self.rows[index]
        img = Image.open(row.path).convert("RGB")
        return self.transform(img), row.pid, row.camid, row.path


class RandomIdentitySampler(Sampler[int]):
    """Sampler copied from ASR-main behavior, including replacement for small classes."""

    def __init__(self, data_source: list[ImageRow], batch_size: int, num_instances: int):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances
        if self.num_pids_per_batch <= 0:
            raise ValueError("batch_size must be >= num_instances")
        self.index_dic: dict[int, list[int]] = defaultdict(list)
        for index, row in enumerate(data_source):
            self.index_dic[int(row.pid)].append(index)
        self.pids = list(self.index_dic.keys())
        if len(self.pids) < self.num_pids_per_batch:
            raise ValueError(f"Need at least {self.num_pids_per_batch} classes, got {len(self.pids)}")

        self.length = 0
        for pid in self.pids:
            num = len(self.index_dic[pid])
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict: dict[int, list[list[int]]] = defaultdict(list)
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = random.choices(idxs, k=self.num_instances)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs: list[int] = []
        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)
        return iter(final_idxs)

    def __len__(self) -> int:
        return self.length


class GeMPool(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), x.size()[2:]).pow(1.0 / self.p)


def find_pretrain_path(explicit: str) -> Path | None:
    if explicit.lower() == "none":
        return None
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Missing --pretrain-path: {path}")
        return path

    candidates = [
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "resnet50-0676ba61.pth",
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "resnet50-11ad3fa6.pth",
        Path("/root/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth"),
        Path("/root/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_resnet50(pretrain_path: Path | None, allow_download: bool) -> nn.Module:
    if pretrain_path is None:
        if allow_download:
            rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        else:
            rn = models.resnet50(weights=None)
            print("Warning: running without ImageNet pretrain. Pass --pretrain-path for paper-comparable ASRSE.")
    else:
        rn = models.resnet50(weights=None)
        state = torch.load(pretrain_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model" in state and not any(k.startswith("conv1.") for k in state):
            state = state["model"]
        state = {k.replace("module.", ""): v for k, v in state.items()}
        missing, unexpected = rn.load_state_dict(state, strict=False)
        if unexpected:
            print(f"Warning: unexpected pretrain keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
        missing_non_fc = [k for k in missing if not k.startswith("fc.")]
        if missing_non_fc:
            raise RuntimeError(f"Pretrain checkpoint is missing non-fc keys: {missing_non_fc[:8]}")
    return rn


class ASRSEModel(nn.Module):
    def __init__(self, nclass: int, pretrain_path: Path | None, allow_download: bool):
        super().__init__()
        rn = load_resnet50(pretrain_path, allow_download)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        self.gem = GeMPool(p=3.0)
        self.bn_neck = nn.BatchNorm1d(2048)
        self.bn_neck.bias.requires_grad_(False)
        self.classifier = nn.Linear(2048, nclass, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat_map = self.backbone(x)
        raw = self.gem(feat_map).flatten(1)
        neck = self.bn_neck(raw)
        return {
            "raw": raw,
            "neck": neck,
            "embedding": F.normalize(neck, dim=1),
            "logits": self.classifier(neck),
        }


class LabelSmoothCE(nn.Module):
    def __init__(self, num_classes: int, epsilon: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = self.logsoftmax(logits)
        smooth = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
        smooth = (1 - self.epsilon) * smooth + self.epsilon / self.num_classes
        return (-smooth * log_probs).mean(0).sum()


def euclidean_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy - 2 * torch.matmul(x, y.t())
    return dist.clamp(min=1e-12).sqrt()


def softmax_weights(dist: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    max_v = torch.max(dist * mask, dim=1, keepdim=True)[0]
    diff = dist - max_v
    z = torch.sum(torch.exp(diff) * mask, dim=1, keepdim=True) + 1e-6
    return torch.exp(diff) * mask / z


class WeightedRegularizedTriplet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ranking_loss = nn.SoftMarginLoss()

    def forward(self, global_feat: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist_mat = euclidean_dist(global_feat, global_feat)
        n = dist_mat.size(0)
        labels = labels.view(n, 1)
        is_pos = labels.eq(labels.t()).float()
        is_neg = labels.ne(labels.t()).float()
        dist_ap = dist_mat * is_pos
        dist_an = dist_mat * is_neg
        weights_ap = softmax_weights(dist_ap, is_pos)
        weights_an = softmax_weights(-dist_an, is_neg)
        furthest_positive = torch.sum(dist_ap * weights_ap, dim=1)
        closest_negative = torch.sum(dist_an * weights_an, dim=1)
        y = torch.ones_like(furthest_positive)
        return self.ranking_loss(closest_negative - furthest_positive, y)


class WarmupMultiStepLR(_LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        milestones: list[int],
        gamma: float = 0.1,
        warmup_factor: float = 0.01,
        warmup_iters: int = 10,
        last_epoch: int = -1,
    ):
        self.milestones = sorted(milestones)
        self.gamma = gamma
        self.warmup_factor = warmup_factor
        self.warmup_iters = warmup_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        warmup_factor = 1.0
        if self.last_epoch < self.warmup_iters:
            alpha = self.last_epoch / self.warmup_iters
            warmup_factor = self.warmup_factor * (1 - alpha) + alpha
        decay = self.gamma ** sum(self.last_epoch >= milestone for milestone in self.milestones)
        return [base_lr * warmup_factor * decay for base_lr in self.base_lrs]


def collate_train(batch):
    imgs, pids = zip(*batch)
    return torch.stack(imgs, 0), torch.as_tensor(pids, dtype=torch.long)


def collate_eval(batch):
    imgs, pids, camids, paths = zip(*batch)
    return (
        torch.stack(imgs, 0),
        torch.as_tensor(pids, dtype=torch.long),
        torch.as_tensor(camids, dtype=torch.long),
        list(paths),
    )


@torch.no_grad()
def extract_features(
    model: ASRSEModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    feats: list[torch.Tensor] = []
    pids: list[torch.Tensor] = []
    camids: list[torch.Tensor] = []
    for batch_idx, (imgs, pid, camid, _paths) in enumerate(loader, start=1):
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs)
        feats.append(out["neck"].detach().cpu())
        pids.append(pid.cpu())
        camids.append(camid.cpu())
        if max_batches and batch_idx >= max_batches:
            break
    return torch.cat(feats, 0), torch.cat(pids, 0), torch.cat(camids, 0)


def eval_reid(
    distmat: torch.Tensor,
    q_pids: torch.Tensor,
    g_pids: torch.Tensor,
    q_camids: torch.Tensor,
    g_camids: torch.Tensor,
    max_rank: int = 50,
) -> tuple[torch.Tensor, float, float, int]:
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)
    indices = torch.argsort(distmat.cpu(), dim=1)
    matches = g_pids[indices] == q_pids.view(-1, 1)

    all_cmc: list[torch.Tensor] = []
    all_ap: list[float] = []
    all_inp: list[float] = []
    valid_q = 0
    for q_idx in range(num_q):
        order = indices[q_idx]
        remove = (g_pids[order] == q_pids[q_idx]) & (g_camids[order] == q_camids[q_idx])
        keep = ~remove
        orig_cmc = matches[q_idx][keep]
        if not torch.any(orig_cmc):
            continue
        orig_cmc_f = orig_cmc.float()
        cmc = orig_cmc_f.cumsum(0)
        pos_idx = torch.nonzero(orig_cmc, as_tuple=False).flatten()
        max_pos_idx = int(pos_idx.max().item())
        all_inp.append(float((cmc[max_pos_idx] / (max_pos_idx + 1.0)).item()))
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        num_rel = orig_cmc_f.sum()
        tmp_cmc = orig_cmc_f.cumsum(0)
        tmp_cmc = tmp_cmc / torch.arange(1, tmp_cmc.shape[0] + 1, dtype=torch.float32)
        tmp_cmc *= orig_cmc_f
        all_ap.append(float((tmp_cmc.sum() / num_rel).item()))
        valid_q += 1

    if valid_q == 0:
        raise RuntimeError("No valid queries have matching gallery samples")
    cmc_mean = torch.stack(all_cmc).float().mean(0)
    return cmc_mean, float(sum(all_ap) / len(all_ap)), float(sum(all_inp) / len(all_inp)), valid_q


@torch.no_grad()
def evaluate(
    model: ASRSEModel,
    query_rows: list[ImageRow],
    gallery_rows: list[ImageRow],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float | int]:
    tfm = eval_transform(args.input_size)
    query_loader = DataLoader(
        EvalDataset(query_rows, tfm),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_eval,
    )
    gallery_loader = DataLoader(
        EvalDataset(gallery_rows, tfm),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_eval,
    )
    qf, q_pids, q_camids = extract_features(model, query_loader, device, args.max_eval_batches)
    gf, g_pids, g_camids = extract_features(model, gallery_loader, device, args.max_eval_batches)
    qf = F.normalize(qf, p=2, dim=1)
    gf = F.normalize(gf, p=2, dim=1)
    distmat = (
        torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(qf.size(0), gf.size(0))
        + torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(gf.size(0), qf.size(0)).t()
        - 2 * qf.mm(gf.t())
    )
    cmc, map_score, minp, valid_q = eval_reid(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50)
    return {
        "mINP": minp,
        "mAP": map_score,
        "R@1": float(cmc[0].item()),
        "R@5": float(cmc[4].item()) if len(cmc) > 4 else float("nan"),
        "R@10": float(cmc[9].item()) if len(cmc) > 9 else float("nan"),
        "valid_queries": valid_q,
        "query_images": int(qf.size(0)),
        "gallery_images": int(gf.size(0)),
    }


def train_one_fold(
    fold: int,
    asrdf: Path,
    args: argparse.Namespace,
    pretrain_path: Path | None,
) -> dict[str, object]:
    set_seed(args.seed + fold)
    device = torch.device(args.device)
    fold_out = args.output_dir / f"fold{fold + 1}"
    fold_out.mkdir(parents=True, exist_ok=True)
    result_path = fold_out / "result.json"
    if args.skip_existing and result_path.exists():
        print(f"[fold {fold + 1}] using existing result: {result_path}")
        return json.loads(result_path.read_text(encoding="utf-8"))

    train_rows, query_rows, gallery_rows, label_map = build_fold_rows(asrdf, fold)
    print(
        f"[fold {fold + 1}] train={len(train_rows)} images/{len(label_map)} works, "
        f"query={len(query_rows)}, gallery={len(gallery_rows)}"
    )
    model = ASRSEModel(len(label_map), pretrain_path, args.allow_download_pretrain).to(device)
    ce_loss = LabelSmoothCE(len(label_map)).to(device)
    tri_loss = WeightedRegularizedTriplet().to(device)
    optimizer = SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = WarmupMultiStepLR(
        optimizer,
        milestones=milestone_list(args.milestones),
        gamma=args.gamma,
        warmup_factor=args.warmup_factor,
        warmup_iters=args.warmup_iters,
    )
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")

    train_ds = TrainDataset(train_rows, train_transform(args.input_size, args.padding, args.random_erasing))
    sampler = RandomIdentitySampler(train_rows, args.batch_size, args.instances)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_train,
        drop_last=True,
    )

    history: list[dict[str, float | int]] = []
    start_time = time.time()
    best_map = -1.0
    best_epoch = 0
    best_metrics: dict[str, float | int] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        ce_sum = 0.0
        tri_sum = 0.0
        acc_sum = 0.0
        seen = 0
        epoch_start = time.time()
        for batch_idx, (imgs, labels) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=args.amp and device.type == "cuda"):
                out = model(imgs)
                ce = ce_loss(out["logits"], labels)
                tri = tri_loss(out["raw"], labels)
                loss = ce + tri
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_n = int(labels.size(0))
            seen += batch_n
            loss_sum += float(loss.detach().item()) * batch_n
            ce_sum += float(ce.detach().item()) * batch_n
            tri_sum += float(tri.detach().item()) * batch_n
            acc_sum += float((out["logits"].argmax(1) == labels).float().mean().detach().item()) * batch_n
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
        scheduler.step()

        epoch_row: dict[str, float | int] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "loss": loss_sum / max(seen, 1),
            "ce": ce_sum / max(seen, 1),
            "tri": tri_sum / max(seen, 1),
            "acc": acc_sum / max(seen, 1),
            "seconds": time.time() - epoch_start,
        }
        do_eval = epoch == args.epochs or (args.eval_every > 0 and epoch % args.eval_every == 0)
        if do_eval:
            metrics = evaluate(model, query_rows, gallery_rows, args, device)
            epoch_row.update({f"eval_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
            if float(metrics["mAP"]) > best_map:
                best_map = float(metrics["mAP"])
                best_epoch = epoch
                best_metrics = metrics
        history.append(epoch_row)
        print(
            f"[fold {fold + 1}] epoch {epoch:03d}/{args.epochs} "
            f"loss={epoch_row['loss']:.4f} acc={epoch_row['acc']:.2%} "
            f"lr={epoch_row['lr']:.3g}"
            + (
                f" eval mAP={epoch_row['eval_mAP']:.2%} R1={epoch_row['eval_R@1']:.2%}"
                if do_eval
                else ""
            )
        )

    final_eval_key = f"eval_mAP"
    if history and final_eval_key in history[-1]:
        final_metrics = {
            key.removeprefix("eval_"): value
            for key, value in history[-1].items()
            if key.startswith("eval_")
        }
    else:
        final_metrics = evaluate(model, query_rows, gallery_rows, args, device)
    result: dict[str, object] = {
        "fold": fold + 1,
        "fold_0based": fold,
        "epochs": args.epochs,
        "train_images": len(train_rows),
        "train_works": len(label_map),
        "query_images": len(query_rows),
        "gallery_images": len(gallery_rows),
        "final": final_metrics,
        "best_epoch": best_epoch or args.epochs,
        "best": best_metrics or final_metrics,
        "history": history,
        "elapsed_seconds": time.time() - start_time,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.save_checkpoints:
        torch.save(
            {
                "model": model.state_dict(),
                "num_classes": len(label_map),
                "label_map": label_map,
                "args": vars(args),
                "result": result,
            },
            fold_out / "asrse_final.pt",
        )
    return result


def summarize(results: list[dict[str, object]], output_dir: Path, config: dict[str, object]) -> None:
    metrics = ["mINP", "mAP", "R@1", "R@5", "R@10"]
    rows = []
    for result in sorted(results, key=lambda r: int(r["fold"])):
        final = result["final"]
        assert isinstance(final, dict)
        rows.append({m: float(final[m]) for m in metrics} | {"fold": int(result["fold"])})

    summary: dict[str, object] = {"config": config, "folds": rows, "mean": {}, "std": {}}
    for metric in metrics:
        vals = torch.tensor([row[metric] for row in rows], dtype=torch.float32)
        summary["mean"][metric] = float(vals.mean().item())
        summary["std"][metric] = float(vals.std(unbiased=False).item())
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def pct(x: float) -> str:
        return f"{x * 100:.2f}%"

    md = [
        "# ASRSE Section 6 5-Fold Retest",
        "",
        "Protocol: ASR-main `KCrossASRD`, epoch-100 by default.",
        "",
        "| Fold | mINP | mAP | R@1 | R@5 | R@10 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        md.append(
            f"| {row['fold']} | {pct(row['mINP'])} | {pct(row['mAP'])} | "
            f"{pct(row['R@1'])} | {pct(row['R@5'])} | {pct(row['R@10'])} |"
        )
    mean = summary["mean"]
    std = summary["std"]
    assert isinstance(mean, dict) and isinstance(std, dict)
    md.append(
        f"| Mean | {pct(mean['mINP'])} | {pct(mean['mAP'])} | {pct(mean['R@1'])} | "
        f"{pct(mean['R@5'])} | {pct(mean['R@10'])} |"
    )
    md.append(
        f"| Std | {pct(std['mINP'])} | {pct(std['mAP'])} | {pct(std['R@1'])} | "
        f"{pct(std['R@5'])} | {pct(std['R@10'])} |"
    )
    md.append("")
    md.append("## Config")
    md.append("")
    md.append("```json")
    md.append(json.dumps(config, indent=2))
    md.append("```")
    (output_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    asrdf = resolve_asrdf(args.data_root)
    folds = fold_list(args.folds)
    pretrain_path = find_pretrain_path(args.pretrain_path)
    config = vars(args).copy()
    config["data_root"] = str(asrdf)
    config["output_dir"] = str(args.output_dir)
    config["pretrain_path_resolved"] = str(pretrain_path) if pretrain_path else None
    config["architecture"] = "torchvision_resnet50_imagenet + GeM(p=3) + BNNeck"
    config["protocol"] = "ASR-main KCrossASRD Section 6 fold tree"
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("=" * 78)
    print("ASRSE SECTION 6 RETEST")
    print("=" * 78)
    print(f"ASRDf: {asrdf}")
    print(f"Output: {args.output_dir}")
    print(f"Folds: {[f + 1 for f in folds]}")
    print(f"Epochs: {args.epochs}")
    print(f"Pretrain: {pretrain_path if pretrain_path else 'none'}")
    print("=" * 78)

    results = []
    for fold in folds:
        results.append(train_one_fold(fold, asrdf, args, pretrain_path))
    summarize(results, args.output_dir, config)
    print(f"Saved summary: {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
