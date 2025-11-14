# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import copy
import argparse
import random
from pathlib import Path
from easydict import EasyDict as edict

import numpy as np
import torch
import torch.distributed as dist
from torch.multiprocessing import Process
from torch.utils.data import DataLoader, Subset
from torch_ema import ExponentialMovingAverage
import torchvision.utils as tu

from logger import Logger
import distributed_util as dist_util
from i2sb import Runner, download_ckpt
from corruption import build_corruption
from dataset import imagenet
from i2sb import ckpt_util

import colored_traceback.always
from ipdb import set_trace as debug

RESULT_DIR = Path("results")


# ---------- Utility ----------
def set_seed(seed):
    """Reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_subset_per_gpu(opt, dataset, log):
    n_data = len(dataset)
    n_gpu = opt.global_size
    n_dump = (n_data % n_gpu > 0) * (n_gpu - n_data % n_gpu)

    total_idx = np.concatenate([np.arange(n_data), np.zeros(n_dump)]).astype(int)
    idx_per_gpu = total_idx.reshape(-1, n_gpu)[:, opt.global_rank]
    log.info(f"[Dataset] Add {n_dump} data to divide by {n_gpu=}. Total length={len(total_idx)}!")

    indices = idx_per_gpu.tolist()
    subset = Subset(dataset, indices)
    log.info(f"[Dataset] Built subset for gpu={opt.global_rank}, size={len(subset)}!")
    return subset


def collect_all_subset(sample, log):
    batch, *xdim = sample.shape
    gathered_samples = dist_util.all_gather(sample, log)
    gathered_samples = [s.cpu() for s in gathered_samples]
    return torch.stack(gathered_samples, dim=1).reshape(-1, *xdim)


def build_partition(opt, full_dataset, log):
    n_samples = len(full_dataset)
    part_idx, n_part = [int(s) for s in opt.partition.split("_")]
    assert 0 <= part_idx < n_part
    assert n_samples % n_part == 0
    n_samples_per_part = n_samples // n_part
    start_idx = part_idx * n_samples_per_part
    end_idx = (part_idx + 1) * n_samples_per_part
    subset = Subset(full_dataset, list(range(start_idx, end_idx)))
    log.info(f"[Dataset] Built partition={opt.partition}, [{start_idx}:{end_idx})")
    return subset


def build_val_dataset(opt, log, corrupt_type):
    if "sr4x" in corrupt_type:
        val_dataset = imagenet.build_lmdb_dataset(opt, log, train=False)
    elif "inpaint" in corrupt_type:
        mask = corrupt_type.split("-")[1]
        val_dataset = imagenet.InpaintingVal10kSubset(opt, log, mask)
    elif corrupt_type == "mixture":
        from corruption.mixture import MixtureCorruptDatasetVal
        val_dataset = imagenet.build_lmdb_dataset_val10k(opt, log)
        val_dataset = MixtureCorruptDatasetVal(opt, val_dataset)
    else:
        val_dataset = imagenet.build_lmdb_dataset_val10k(opt, log)

    if opt.partition is not None:
        val_dataset = build_partition(opt, val_dataset, log)
    return val_dataset


def get_recon_imgs_fn(opt, nfe):
    sample_dir = RESULT_DIR / opt.ckpt / f"samples_nfe{nfe}{'_clip' if opt.clip_denoise else ''}"
    os.makedirs(sample_dir, exist_ok=True)
    recon_imgs_fn = sample_dir / f"recon{'' if opt.partition is None else f'_{opt.partition}'}.pt"
    return recon_imgs_fn


def compute_batch(ckpt_opt, corrupt_type, corrupt_method, out, opt):
    if "inpaint" in corrupt_type:
        clean_img, y, mask = out
        corrupt_img = clean_img * (1. - mask) + mask
        x1 = clean_img * (1. - mask) + mask * torch.randn_like(clean_img)
    elif corrupt_type == "mixture":
        clean_img, corrupt_img, y = out
        mask = None
    else:
        clean_img, y = out
        mask = None
        corrupt_img = corrupt_method(clean_img.to(opt.device))
        x1 = corrupt_img.to(opt.device)

    cond = x1.detach() if ckpt_opt.cond_x1 else None
    if ckpt_opt.add_x1_noise:
        x1 = x1 + torch.randn_like(x1)
    return corrupt_img, x1, mask, cond, y


# ---------- Main ----------
@torch.no_grad()
def main(opt):
    log = Logger(opt.global_rank, ".log")

    ckpt_opt = ckpt_util.build_ckpt_option(opt, log, RESULT_DIR / opt.ckpt)
    corrupt_type = ckpt_opt.corrupt
    nfe = opt.nfe or ckpt_opt.interval - 1

    corrupt_method = build_corruption(opt, log, corrupt_type=corrupt_type)
    val_dataset = build_val_dataset(opt, log, corrupt_type)
    n_samples = len(val_dataset)

    subset_dataset = build_subset_per_gpu(opt, val_dataset, log)
    pin_memory = (opt.device.type == "cuda")
    val_loader = DataLoader(
        subset_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=1,
        drop_last=False,
    )

    runner = Runner(ckpt_opt, log, save_opt=False)
    if opt.use_fp16 and torch.cuda.is_available():
        runner.ema.copy_to()
        runner.net.diffusion_model.convert_to_fp16()
        runner.ema = ExponentialMovingAverage(runner.net.parameters(), decay=0.99)

    recon_imgs_fn = get_recon_imgs_fn(opt, nfe)
    log.info(f"Recon images will be saved to {recon_imgs_fn}!")

    recon_imgs, ys = [], []
    num = 0
    for loader_itr, out in enumerate(val_loader):
        corrupt_img, x1, mask, cond, y = compute_batch(ckpt_opt, corrupt_type, corrupt_method, out, opt)
        xs, _ = runner.ddpm_sampling(
            ckpt_opt, x1, mask=mask, cond=cond, clip_denoise=opt.clip_denoise,
            nfe=nfe, verbose=opt.n_gpu_per_node == 1
        )
        recon_img = xs[:, 0, ...].to(opt.device)
        assert recon_img.shape == corrupt_img.shape

        if loader_itr == 0 and opt.global_rank == 0:
            os.makedirs(".debug", exist_ok=True)
            tu.save_image((corrupt_img + 1) / 2, ".debug/corrupt.png")
            tu.save_image((recon_img + 1) / 2, ".debug/recon.png")
            log.info("Saved debug images!")

        gathered_recon_img = collect_all_subset(recon_img, log)
        recon_imgs.append(gathered_recon_img)
        gathered_y = collect_all_subset(y.to(opt.device), log)
        ys.append(gathered_y)

        num += len(gathered_recon_img)
        log.info(f"Collected {num} recon images!")
        dist_util.barrier()
        # 💾 Save partial progress every N batches (e.g., every 10)
        if loader_itr % 10 == 0 and opt.global_rank == 0:
            partial_path = Path("results") / opt.ckpt / "samples_partial"
            partial_path.mkdir(parents=True, exist_ok=True)
            torch.save({
                "arr": torch.cat(recon_imgs, dim=0),
                "label_arr": torch.cat(ys, dim=0)
            }, partial_path / "recon_partial.pt")
            log.info(f"💾 Saved partial recon at iteration {loader_itr} to {partial_path}/recon_partial.pt")

    arr = torch.cat(recon_imgs, axis=0)[:n_samples]
    label_arr = torch.cat(ys, axis=0)[:n_samples]
    if opt.global_rank == 0:
        torch.save({"arr": arr, "label_arr": label_arr}, recon_imgs_fn)
        log.info(f"Saved at {recon_imgs_fn}")
    dist_util.barrier()
    log.info(f"Sampling complete! arr={arr.shape}, ys={label_arr.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-gpu-per-node", type=int, default=1)
    parser.add_argument("--master-address", type=str, default="localhost")
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--num-proc-node", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--dataset-dir", type=Path, default="./data/tiny-imagenet-lmdb")
    parser.add_argument("--partition", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ckpt", type=str, default="jpeg-5")
    parser.add_argument("--nfe", type=int, default=None)
    parser.add_argument("--clip-denoise", action="store_true")
    parser.add_argument("--use-fp16", action="store_true")

    arg = parser.parse_args()

    # Choose safe device for macOS/CPU/MPS
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    opt = edict(distributed=(arg.n_gpu_per_node > 1), device=device)
    opt.update(vars(arg))

    # Download ADM checkpoint (required once)
    download_ckpt("data/")

    set_seed(opt.seed)

    # Single-process case
    if not opt.distributed:
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        opt.global_rank = 0
        opt.local_rank = 0
        opt.global_size = 1
        dist_util.init_processes(0, opt.n_gpu_per_node, main, opt)
    else:
        # Multi-GPU case (not used on macOS)
        size = opt.n_gpu_per_node
        processes = []
        for rank in range(size):
            subopt = copy.deepcopy(opt)
            subopt.local_rank = rank
            subopt.global_rank = rank + opt.node_rank * opt.n_gpu_per_node
            subopt.global_size = opt.num_proc_node * opt.n_gpu_per_node
            print(f"Node rank {opt.node_rank}, local {rank}, global {subopt.global_rank}")
            p = Process(target=dist_util.init_processes, args=(subopt.global_rank, subopt.global_size, main, subopt))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
