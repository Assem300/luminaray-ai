"""
train.py
--------
End-to-end training script for the 14-class chest X-ray classifier.

Usage
-----
    python train.py                          # default settings
    python train.py --data ../data           # custom data path
    python train.py --epochs 30 --lr 3e-4   # custom hyperparams
    python train.py --no-pretrained          # train from scratch

Outputs (written to ./checkpoints/)
-------
    best_model.pth        — best validation AUC checkpoint (full model state)
    label_map.json        — disease index → name mapping
    training_log.csv      — per-epoch metrics
"""

import os
import csv
import json
import logging
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import roc_auc_score, average_precision_score

from data_loader import get_dataloaders, DISEASES, NUM_CLASSES
from model import build_model, count_parameters

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train chest X-ray classifier")
    p.add_argument("--data",        default="../data",  help="Path to dataset root")
    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--batch-size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--img-size",    type=int,   default=224)
    p.add_argument("--val-split",   type=float, default=0.15)
    p.add_argument("--dropout",     type=float, default=0.5)
    p.add_argument("--workers",     type=int,   default=0)
    p.add_argument("--patience",    type=int,   default=7,
                   help="Early stopping patience (epochs)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="Train from scratch instead of fine-tuning ImageNet weights")
    p.add_argument("--freeze-backbone", action="store_true",
                   help="Freeze backbone and train head only (fast baseline)")
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    """Per-class AUC-ROC. Returns NaN for classes with no positive samples."""
    aucs = []
    for i in range(y_true.shape[1]):
        if y_true[:, i].sum() == 0:
            aucs.append(float("nan"))
        else:
            aucs.append(roc_auc_score(y_true[:, i], y_score[:, i]))
    return np.array(aucs)


def compute_map(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mean average precision across classes that have positive samples."""
    aps = []
    for i in range(y_true.shape[1]):
        if y_true[:, i].sum() > 0:
            aps.append(average_precision_score(y_true[:, i], y_score[:, i]))
    return float(np.mean(aps)) if aps else 0.0


def threshold_accuracy(y_true: np.ndarray, y_score: np.ndarray,
                        threshold: float = 0.5) -> float:
    """Element-wise accuracy after thresholding probabilities."""
    preds = (y_score >= threshold).astype(float)
    return float((preds == y_true).mean())


# ---------------------------------------------------------------------------
# One epoch: training
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, epoch, scaler):
    model.train()
    total_loss = 0.0
    n_batches  = len(loader)
    use_amp    = device.type == "cuda"

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        # Mixed precision forward pass (halves VRAM usage, ~2x faster on RTX)
        with autocast(enabled=use_amp):
            logits = model(images)
            loss   = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % max(1, n_batches // 5) == 0:
            log.info(
                f"  Epoch {epoch} [{batch_idx+1}/{n_batches}]  "
                f"loss={loss.item():.4f}"
            )

    return total_loss / n_batches


# ---------------------------------------------------------------------------
# One epoch: validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_probs  = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, labels)
        total_loss += loss.item()

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())

    y_true  = np.concatenate(all_labels, axis=0)
    y_score = np.concatenate(all_probs,  axis=0)

    aucs    = compute_auc(y_true, y_score)
    mean_auc = float(np.nanmean(aucs))
    mAP     = compute_map(y_true, y_score)
    acc     = threshold_accuracy(y_true, y_score)

    return {
        "loss":     total_loss / len(loader),
        "mean_auc": mean_auc,
        "mAP":      mAP,
        "accuracy": acc,
        "per_class_auc": aucs,
    }


# ---------------------------------------------------------------------------
# Save checkpoint
# ---------------------------------------------------------------------------
def save_checkpoint(model, optimizer, epoch, metrics, path: Path):
    torch.save({
        "epoch":      epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics":    metrics,
        "diseases":   DISEASES,
    }, path)
    log.info(f"  ✓ Checkpoint saved → {path}")


# ---------------------------------------------------------------------------
# Print per-class AUC table
# ---------------------------------------------------------------------------
def print_per_class_auc(aucs: np.ndarray):
    log.info("  Per-class AUC:")
    for name, auc in zip(DISEASES, aucs):
        bar = "█" * int(auc * 20) if not np.isnan(auc) else "  (no positives)"
        val = f"{auc:.4f}" if not np.isnan(auc) else "  N/A "
        log.info(f"    {name:25s} {val}  {bar}")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        log.info(f"Device: {device}  [{gpu_name}  {vram_gb:.1f} GB VRAM]")
    else:
        log.info(f"Device: {device} (no GPU found — training will be slow)")

    log.info(f"Config: epochs={args.epochs}, lr={args.lr}, batch={args.batch_size}, amp={'yes' if device.type=='cuda' else 'no'}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    log.info(f"\n{'='*60}\nLoading dataset from: {args.data}\n{'='*60}")
    train_loader, val_loader, stats, pos_weight = get_dataloaders(
        data_root   = args.data,
        img_size    = args.img_size,
        batch_size  = args.batch_size,
        val_split   = args.val_split,
        num_workers = args.workers,
        seed        = args.seed,
    )
    log.info(f"Batches — train: {len(train_loader)} | val: {len(val_loader)}")

    # ------------------------------------------------------------------
    # 2. Model
    # ------------------------------------------------------------------
    log.info(f"\n{'='*60}\nBuilding model\n{'='*60}")
    model = build_model(
        num_classes = NUM_CLASSES,
        dropout     = args.dropout,
        pretrained  = not args.no_pretrained,
    ).to(device)

    if args.freeze_backbone:
        # Only train the classification head
        for param in model.features.parameters():
            param.requires_grad = False
        log.info("Backbone frozen — training head only.")

    log.info(f"Trainable params: {count_parameters(model):,}")

    # ------------------------------------------------------------------
    # 3. Loss, optimizer, scheduler
    # ------------------------------------------------------------------
    pos_weight = pos_weight.to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer  = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # Mixed-precision scaler (no-op on CPU)
    scaler = GradScaler(enabled=device.type == "cuda")

    # ------------------------------------------------------------------
    # 4. Logging setup
    # ------------------------------------------------------------------
    log_path = CHECKPOINT_DIR / "training_log.csv"
    csv_file = open(log_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "train_loss", "val_loss",
                          "val_mean_auc", "val_mAP", "val_accuracy", "lr"])

    # Save label map for the inference pipeline
    label_map = {str(i): name for i, name in enumerate(DISEASES)}
    with open(CHECKPOINT_DIR / "label_map.json", "w") as f:
        json.dump(label_map, f, indent=2)
    log.info(f"Label map saved → {CHECKPOINT_DIR / 'label_map.json'}")

    # ------------------------------------------------------------------
    # 5. Training loop
    # ------------------------------------------------------------------
    best_auc       = 0.0
    patience_count = 0
    best_epoch     = 0

    log.info(f"\n{'='*60}\nStarting training\n{'='*60}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        log.info(f"\nEpoch {epoch}/{args.epochs}  (lr={scheduler.get_last_lr()[0]:.2e})")

        # Train
        train_loss = train_one_epoch(model, train_loader, criterion,
                                     optimizer, device, epoch, scaler)

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        scheduler.step()
        elapsed = time.time() - t0

        # Log
        log.info(
            f"  train_loss={train_loss:.4f}  "
            f"val_loss={val_metrics['loss']:.4f}  "
            f"val_AUC={val_metrics['mean_auc']:.4f}  "
            f"val_mAP={val_metrics['mAP']:.4f}  "
            f"val_acc={val_metrics['accuracy']:.4f}  "
            f"[{elapsed:.0f}s]"
        )

        csv_writer.writerow([
            epoch, f"{train_loss:.6f}", f"{val_metrics['loss']:.6f}",
            f"{val_metrics['mean_auc']:.6f}", f"{val_metrics['mAP']:.6f}",
            f"{val_metrics['accuracy']:.6f}",
            f"{scheduler.get_last_lr()[0]:.2e}",
        ])
        csv_file.flush()

        # Checkpoint: always save latest
        save_checkpoint(model, optimizer, epoch, val_metrics,
                        CHECKPOINT_DIR / "latest_model.pth")

        # Checkpoint: save best by mean AUC
        if val_metrics["mean_auc"] > best_auc:
            best_auc   = val_metrics["mean_auc"]
            best_epoch = epoch
            patience_count = 0
            save_checkpoint(model, optimizer, epoch, val_metrics,
                            CHECKPOINT_DIR / "best_model.pth")
            log.info(f"  ★ New best AUC: {best_auc:.4f}")
            print_per_class_auc(val_metrics["per_class_auc"])
        else:
            patience_count += 1
            log.info(f"  No improvement ({patience_count}/{args.patience})")

        # Early stopping
        if patience_count >= args.patience:
            log.info(f"\nEarly stopping triggered at epoch {epoch}.")
            break

    csv_file.close()

    # ------------------------------------------------------------------
    # 6. Final summary
    # ------------------------------------------------------------------
    log.info(f"\n{'='*60}")
    log.info("TRAINING COMPLETE")
    log.info(f"{'='*60}")
    log.info(f"Best epoch  : {best_epoch}")
    log.info(f"Best val AUC: {best_auc:.4f}")
    log.info(f"Checkpoint  : {CHECKPOINT_DIR / 'best_model.pth'}")
    log.info(f"Training log: {log_path}")
    log.info(f"{'='*60}")

    # Reload best checkpoint and print final per-class AUC
    log.info("\nFinal per-class AUC on validation set (best model):")
    ckpt = torch.load(CHECKPOINT_DIR / "best_model.pth",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    final_metrics = validate(model, val_loader, criterion, device)
    print_per_class_auc(final_metrics["per_class_auc"])

    log.info("\nDone. Model ready for Grad-CAM and inference pipeline.")


if __name__ == "__main__":
    main()
