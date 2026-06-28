"""Smoke-test ASR-main Section 6 reproduction configs.

This runs a cheap forward/backward/optimizer-step check against the bundled
ASR-main implementation before launching full 100-epoch reproduction runs.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


class DummyWriter:
    def add_text(self, *args, **kwargs):
        return None

    def add_scalar(self, *args, **kwargs):
        return None

    def add_scalars(self, *args, **kwargs):
        return None


class SimpleLogger:
    writer = DummyWriter()

    def info(self, message):
        print(message)

    def warning(self, message):
        print(f"WARNING: {message}")

    def error(self, message):
        print(f"ERROR: {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr-main", type=Path, default=Path("ASR-main"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def main() -> None:
    args = parse_args()
    asr_main = args.asr_main.resolve()
    config_path = args.config.resolve()
    if not asr_main.is_dir():
        raise FileNotFoundError(f"Missing ASR-main directory: {asr_main}")
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config: {config_path}")

    sys.path.insert(0, str(asr_main))
    os.chdir(asr_main)

    from config import get_cfg_defaults
    from data import make_dataloader
    from modeling import get_criterion, make_model
    from solver import make_optimizer

    logger = SimpleLogger()
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(config_path))
    cfg.defrost()
    cfg.MODEL.DEVICE = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.TEST.IMS_PER_BATCH = min(int(cfg.TEST.IMS_PER_BATCH), 64)
    cfg.freeze()

    print(f"Config: {config_path}")
    print(f"Device: {cfg.MODEL.DEVICE}")
    print(f"Dataset root: {cfg.DATASETS.ROOT_DIR}")
    print(f"Fold: {cfg.DATALOADER.FOLD}")
    print(f"Sampler: {cfg.DATALOADER.SAMPLER}")
    print(f"Pretrain: {cfg.MODEL.PRETRAIN_PATH}")

    generator = set_seed(args.seed)
    dataloaders, num_query, num_classes, camera_num, view_num = make_dataloader(cfg, logger, generator)
    print(f"Classes: {num_classes} | num_query: {num_query}")
    print(f"Train batches: {len(dataloaders['train'])} | Eval batches: {len(dataloaders['eval'])}")

    model = make_model(cfg, logger, num_classes, camera_num=camera_num, view_num=view_num)
    if cfg.MODEL.PRETRAIN_CHOICE == "imagenet":
        model.base.load_param(cfg.MODEL.PRETRAIN_PATH)
        print("Loaded ImageNet pretrain into backbone.")
    if cfg.MODEL.DEVICE == "cuda":
        model = model.cuda()

    criterion = get_criterion(cfg, num_classes, logger)
    optimizer = make_optimizer(cfg, model, criterion, logger)["model"]

    batch = next(iter(dataloaders["train"]))
    img, target, target_cam, target_view = batch
    if cfg.MODEL.DEVICE == "cuda":
        img = img.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        target_cam = target_cam.cuda(non_blocking=True)
        target_view = target_view.cuda(non_blocking=True)

    def loss_for_batch():
        score, feat = model(img, target, cam_label=target_cam, view_label=target_view)
        if cfg.MODEL.BACKBONE == "cnn":
            loss_ce = criterion["ce"](score, target)
            loss_tri = criterion["tri"](feat, target)[0]
            loss = loss_ce + loss_tri
        else:
            if "ce" in criterion:
                loss_ce = criterion["ce"](score, target)
                loss_tri = torch.zeros((), device=loss_ce.device)
                loss = loss_ce
            else:
                loss_ce = criterion["id"](score, target)
                loss_tri = criterion["tri"](feat, target)
                loss = cfg.MODEL.ID_LOSS_WEIGHT * loss_ce + cfg.MODEL.TRIPLET_LOSS_WEIGHT * loss_tri
        return loss, loss_ce, loss_tri

    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, loss_ce, loss_tri = loss_for_batch()
    if not torch.isfinite(loss):
        raise RuntimeError(f"Train loss is not finite: {loss}")
    loss.backward()
    grad_norm = sum(
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.grad is not None and torch.isfinite(p.grad).all()
    )
    if grad_norm <= 0:
        raise RuntimeError("No non-zero gradient flowed through the model.")
    optimizer.step()

    with torch.no_grad():
        loss_after, _, _ = loss_for_batch()
    if not torch.isfinite(loss_after):
        raise RuntimeError(f"Loss after optimizer step is not finite: {loss_after}")

    print(
        f"Tier 1/2 PASS: loss={loss.item():.4f} "
        f"ce={loss_ce.item():.4f} tri={loss_tri.item():.4f} "
        f"grad_norm={grad_norm:.4f} loss_after_step={loss_after.item():.4f}"
    )

    losses = [float(loss_after.item())]
    train_iter = iter(dataloaders["train"])
    for step in range(max(args.iters - 1, 0)):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(dataloaders["train"])
            batch = next(train_iter)
        img, target, target_cam, target_view = batch
        if cfg.MODEL.DEVICE == "cuda":
            img = img.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            target_cam = target_cam.cuda(non_blocking=True)
            target_view = target_view.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = loss_for_batch()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at smoke step {step + 2}: {loss}")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    if len(losses) >= 5:
        rolling = [sum(losses[i : i + 5]) / 5 for i in range(len(losses) - 4)]
        print(f"Tier 3 losses: first={losses[0]:.4f} last={losses[-1]:.4f}")
        print("Tier 3 rolling:", " -> ".join(f"{v:.4f}" for v in rolling[:5]), "...")
    else:
        print(f"Tier 3 skipped trend check; only {len(losses)} losses collected.")

    model.eval()
    eval_batch = next(iter(dataloaders["eval"]))
    eval_img = eval_batch[0]
    if cfg.MODEL.DEVICE == "cuda":
        eval_img = eval_img.cuda(non_blocking=True)
    with torch.no_grad():
        out = model(eval_img)
    if not torch.isfinite(out).all():
        raise RuntimeError("Eval output contains NaN/Inf.")
    print(f"Eval forward PASS: output_shape={tuple(out.shape)}")
    print("SMOKE PASS")


if __name__ == "__main__":
    main()
