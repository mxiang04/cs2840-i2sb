# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION.
# Cross-version, CPU/MPS-safe FID utilities for I2SB
# ---------------------------------------------------------------

import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from cleanfid import features

# ---------------------------------------------------------------
# Helper: unified feature extractor
# ---------------------------------------------------------------

def _get_feat_model(device="cpu"):
    """
    Get a cleanfid feature extractor compatible with any version of cleanfid.
    Some versions return a model with .eval(), others a callable function.
    """
    feat_model = features.feature_extractor(
        name="pytorch_inception",
        resize_inside=False,
        device=device,
        use_dataparallel=False
    )
    # Some versions return a callable, others return a module
    if hasattr(feat_model, "eval"):
        feat_model.eval()
    return feat_model


# ---------------------------------------------------------------
# Core FID computation helpers
# ---------------------------------------------------------------

def collect_features(dataset, device="cpu", batch_size=32):
    """
    Extract Inception features from all images in the dataset.
    Compatible with both function- and module-returning versions of cleanfid.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    feat_model = _get_feat_model(device=device)

    all_feats = []
    with torch.no_grad():
        for x, _ in loader:
            x = (x * 255).to(device)
            # Call model regardless of whether it's a function or module
            feats = feat_model(x)
            if isinstance(feats, torch.Tensor):
                feats = feats.cpu().numpy()
            all_feats.append(feats)
    all_feats = np.concatenate(all_feats, axis=0)
    return all_feats


def compute_fid_from_numpy(numpy_arr, ref_mu, ref_sigma, mode="legacy_pytorch"):
    """
    Compute FID given generated samples (numpy_arr) and reference statistics.
    numpy_arr: uint8 [0,255] array of shape (N, H, W, C)
    ref_mu, ref_sigma: mean and covariance from reference features
    """
    from scipy import linalg

    # Choose device
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Dataset wrapper for numpy images
    class _TempDataset(torch.utils.data.Dataset):
        def __init__(self, imgs):
            self.imgs = imgs
            self.to_tensor = transforms.ToTensor()
        def __len__(self):
            return len(self.imgs)
        def __getitem__(self, idx):
            x = self.imgs[idx]
            if x.dtype != np.uint8:
                x = np.clip(x, 0, 255).astype(np.uint8)
            x = self.to_tensor(x)
            return x, 0

    temp_dataset = _TempDataset(numpy_arr)
    feats = collect_features(temp_dataset, device=device, batch_size=32)

    mu = np.mean(feats, axis=0)
    sigma = np.cov(feats, rowvar=False)

    # Frechet Distance
    diff = mu - ref_mu
    covmean, _ = linalg.sqrtm(sigma.dot(ref_sigma), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma + ref_sigma - 2 * covmean)
    return float(fid)


def compute_fid_ref_stat(opt, log):
    """
    Compute and cache reference FID statistics (μ, Σ) for the validation set.
    Works on CPU or MPS; robust to cleanfid version differences.
    """
    dataset_dir = str(opt.dataset_dir)
    image_size = getattr(opt, "image_size", 256)
    split = getattr(opt, "split", "val")

    # Prepare Tiny-ImageNet val set
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    val_dir = os.path.join(dataset_dir, "val")
    dataset = datasets.ImageFolder(val_dir, transform=transform)
    log.info(f"[FID] Loaded {len(dataset)} validation images from {val_dir}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    feats = collect_features(dataset, device=device, batch_size=32)

    mu = np.mean(feats, axis=0)
    sigma = np.cov(feats, rowvar=False)

    out_path = Path("data/fid_imagenet_256_val.npz")
    os.makedirs(out_path.parent, exist_ok=True)
    np.savez(out_path, mu=mu, sigma=sigma)
    log.info(f"[FID] Saved reference stats → {out_path}")
    return mu, sigma
