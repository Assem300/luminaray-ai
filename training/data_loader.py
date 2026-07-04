"""
data_loader.py
--------------
Loads the Indiana University Chest X-Ray dataset, maps MeSH terms to 14
CheXNet pathology labels, and returns PyTorch DataLoaders for train / val.

Dataset layout expected:
    <data_root>/
        indiana_projections.csv
        indiana_reports.csv
        images/images_normalized/*.png
"""

import os
import csv
import json
import logging
from pathlib import Path
from typing import Tuple, Dict, List

import numpy as np
from PIL import Image, ImageFile

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

ImageFile.LOAD_TRUNCATED_IMAGES = True
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 14 CheXNet disease labels
# ---------------------------------------------------------------------------
DISEASES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural Thickening",
    "Hernia",
]

NUM_CLASSES = len(DISEASES)

# ---------------------------------------------------------------------------
# MeSH → label mapping (keyword matching against MeSH root terms)
# Each entry: (disease_index, [keywords_that_imply_it])
# ---------------------------------------------------------------------------
MESH_MAP: List[Tuple[int, List[str]]] = [
    (0,  ["atelectasis", "pulmonary atelectasis"]),
    (1,  ["cardiomegaly", "cardiac enlargement"]),
    (2,  ["pleural effusion", "effusion"]),
    (3,  ["opacity", "infiltration", "infiltrate", "airspace disease"]),
    (4,  ["mass"]),
    (5,  ["nodule"]),
    (6,  ["pneumonia", "consolidation/pneumonia"]),
    (7,  ["pneumothorax"]),
    (8,  ["consolidation"]),
    (9,  ["edema", "pulmonary edema", "pulmonary congestion"]),
    (10, ["emphysema", "hyperexpan", "hyperdisten"]),
    (11, ["fibrosis", "cicatrix"]),
    (12, ["pleural thickening", "thickening/pleura", "thickening"]),
    (13, ["hernia"]),
]


def mesh_to_label_vector(mesh_str: str) -> np.ndarray:
    """Convert a raw MeSH string into a 14-dim binary label vector."""
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    if not mesh_str or mesh_str.strip().lower() == "normal":
        return vec

    # Each semicolon-separated entry → take root term (before first '/')
    terms_lower = [
        t.strip().split("/")[0].lower()
        for t in mesh_str.split(";")
        if t.strip()
    ]

    for disease_idx, keywords in MESH_MAP:
        for kw in keywords:
            if any(kw in term for term in terms_lower):
                vec[disease_idx] = 1.0
                break

    return vec


# ---------------------------------------------------------------------------
# Build flat list of (image_path, label_vector) from CSVs
# ---------------------------------------------------------------------------
def build_samples(data_root: str) -> Tuple[List[Tuple[str, np.ndarray]], Dict]:
    data_root = Path(data_root)
    img_dir   = data_root / "images" / "images_normalized"
    proj_csv  = data_root / "indiana_projections.csv"
    rep_csv   = data_root / "indiana_reports.csv"

    # Load reports keyed by uid
    reports: Dict[str, str] = {}
    with open(rep_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            reports[row["uid"]] = row["MeSH"]

    existing_files = set(os.listdir(img_dir))

    samples: List[Tuple[str, np.ndarray]] = []
    skipped = 0

    with open(proj_csv) as f:
        for row in csv.DictReader(f):
            if row["projection"] != "Frontal":          # frontal views only
                continue
            filename = row["filename"]
            uid      = row["uid"]
            if filename not in existing_files:          # guard missing images
                skipped += 1
                continue
            if uid not in reports:
                skipped += 1
                continue

            img_path = str(img_dir / filename)
            label    = mesh_to_label_vector(reports[uid])
            samples.append((img_path, label))

    log.info(f"Loaded {len(samples)} samples ({skipped} skipped).")

    # Label statistics
    label_matrix = np.stack([s[1] for s in samples])
    pos_counts   = label_matrix.sum(axis=0)
    stats = {
        "total": len(samples),
        "pos_counts": {DISEASES[i]: int(pos_counts[i]) for i in range(NUM_CLASSES)},
        "neg_counts": {DISEASES[i]: int(len(samples) - pos_counts[i]) for i in range(NUM_CLASSES)},
    }
    log.info("Positive counts per class:")
    for name, cnt in stats["pos_counts"].items():
        log.info(f"  {name:25s}: {cnt:4d} / {len(samples)}")

    return samples, stats


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------
class ChestXRayDataset(Dataset):
    """Chest X-ray multi-label dataset."""

    def __init__(self, samples: List[Tuple[str, np.ndarray]], transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def get_train_transform(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size + 32, img_size + 32)),   # slight oversize then crop
        T.RandomCrop(img_size),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def get_val_transform(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Weighted sampler for class imbalance
# ---------------------------------------------------------------------------
def make_weighted_sampler(samples: List[Tuple[str, np.ndarray]]) -> WeightedRandomSampler:
    """
    Assigns each sample a weight proportional to the rarity of its labels.
    Samples with at least one positive label get higher weight.
    """
    labels = np.stack([s[1] for s in samples])
    has_finding = labels.sum(axis=1) > 0          # 1 if any disease present

    n_pos = has_finding.sum()
    n_neg = len(has_finding) - n_pos

    w_pos = 1.0 / (n_pos + 1e-6)
    w_neg = 1.0 / (n_neg + 1e-6)

    weights = np.where(has_finding, w_pos, w_neg)
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True,
    )
    return sampler


# ---------------------------------------------------------------------------
# Main function: build DataLoaders
# ---------------------------------------------------------------------------
def get_dataloaders(
    data_root: str,
    img_size:  int  = 224,
    batch_size: int = 16,
    val_split:  float = 0.15,
    num_workers: int  = 0,
    use_weighted_sampler: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, Dict, np.ndarray]:
    """
    Returns (train_loader, val_loader, label_stats, pos_weight_tensor).

    pos_weight_tensor : shape (14,) — for BCEWithLogitsLoss pos_weight.
    """
    np.random.seed(seed)

    samples, stats = build_samples(data_root)

    # Shuffle and split
    indices = np.random.permutation(len(samples))
    n_val   = int(len(samples) * val_split)
    val_idx   = indices[:n_val]
    train_idx = indices[n_val:]

    train_samples = [samples[i] for i in train_idx]
    val_samples   = [samples[i] for i in val_idx]

    log.info(f"Train: {len(train_samples)} | Val: {len(val_samples)}")

    train_ds = ChestXRayDataset(train_samples, transform=get_train_transform(img_size))
    val_ds   = ChestXRayDataset(val_samples,   transform=get_val_transform(img_size))

    # Sampler vs shuffle
    if use_weighted_sampler:
        sampler      = make_weighted_sampler(train_samples)
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  sampler=sampler, num_workers=num_workers,
                                  pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  shuffle=True, num_workers=num_workers,
                                  pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=True)

    # pos_weight for BCEWithLogitsLoss: neg_count / pos_count per class
    label_matrix = np.stack([s[1] for s in train_samples])
    pos = label_matrix.sum(axis=0).clip(min=1)
    neg = (len(train_samples) - label_matrix.sum(axis=0)).clip(min=1)
    pos_weight = torch.tensor(neg / pos, dtype=torch.float32)

    return train_loader, val_loader, stats, pos_weight


if __name__ == "__main__":
    # Quick smoke test
    DATA_ROOT = "../data"
    train_loader, val_loader, stats, pos_weight = get_dataloaders(
        DATA_ROOT, batch_size=4, num_workers=0
    )
    imgs, labels = next(iter(train_loader))
    print("Batch images shape:", imgs.shape)
    print("Batch labels shape:", labels.shape)
    print("pos_weight:", pos_weight)
