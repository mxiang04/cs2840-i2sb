# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION.
# Modified for macOS / CPU compatibility (no lambdas)
# ---------------------------------------------------------------

import os
from torchvision import transforms, datasets
from torchvision.transforms.functional import InterpolationMode


# ---------- Top-level helpers (safe for pickling) ----------
def to_rgb(img):
    """Convert image to RGB mode (picklable replacement for lambda im: im.convert('RGB'))."""
    return img.convert("RGB")


def scale_to_minus1_1(tensor):
    """Scale tensor from [0,1] to [-1,1] (picklable replacement for lambda t: t*2-1)."""
    return tensor * 2.0 - 1.0


# ---------- Transform builders ----------
def build_train_transform(opt):
    """Training-time data augmentation and normalization."""
    return transforms.Compose([
        transforms.Resize(opt.image_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(opt.image_size),
        transforms.RandomHorizontalFlip(),
        transforms.Lambda(to_rgb),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # [-1,1]
    ])


def build_test_transform(opt):
    """Validation/test-time normalization."""
    return transforms.Compose([
        transforms.Resize(opt.image_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(opt.image_size),
        transforms.Lambda(to_rgb),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # [-1,1]
    ])


# ---------- Example dataset builders ----------
def build_lmdb_dataset_val10k(opt, log):
    """Subset of validation dataset for quick evaluation."""
    val_dir = os.path.join(opt.dataset_dir, "val")
    transform = build_test_transform(opt)
    log.info(f"Building ImageFolder dataset from {val_dir}")
    dataset = datasets.ImageFolder(val_dir, transform=transform)
    return dataset


def build_lmdb_dataset(opt, log, train=True):
    """Full dataset build (used for LMDB-backed training)."""
    split = "train" if train else "val"
    data_dir = os.path.join(opt.dataset_dir, split)
    transform = build_train_transform(opt) if train else build_test_transform(opt)
    log.info(f"Building ImageFolder dataset from {data_dir}")
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    return dataset
