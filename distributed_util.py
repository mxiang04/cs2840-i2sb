# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA.
# Safe cross-platform distributed utils (CPU/MPS/CUDA)
# ---------------------------------------------------------------

import os
import torch
import torch.distributed as dist


def _dist_enabled(size: int) -> bool:
    return size is not None and size > 1


def init_processes(rank, size, fn, args):
    """Initialize distributed env if needed, then run fn(args)."""
    # Master address/port
    os.environ.setdefault('MASTER_ADDR', getattr(args, 'master_address', 'localhost'))
    os.environ.setdefault('MASTER_PORT', '6020')

    # Choose backend
    backend = 'nccl' if torch.cuda.is_available() else 'gloo'

    # Set device only if CUDA is available
    if torch.cuda.is_available():
        # Guard: local_rank may be missing in single-process mode
        local_rank = getattr(args, 'local_rank', 0)
        torch.cuda.set_device(local_rank)

    # Initialize process group only when running multi-process
    if _dist_enabled(size):
        dist.init_process_group(
            backend=backend,
            init_method='env://',
            rank=rank,
            world_size=size
        )

    # Run user function
    fn(args)

    # Barrier & cleanup if we initialized dist
    if _dist_enabled(size) and dist.is_available() and dist.is_initialized():
        dist.barrier()
        cleanup()


def cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _world_size_or_one():
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1

def barrier():
    """Call dist.barrier() only if a process group exists."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def average_grads(params):
    """Average gradients across workers (no-op if not distributed)."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    size = float(dist.get_world_size())
    for p in params:
        if p is not None and p.requires_grad and p.grad is not None:
            with torch.no_grad():
                dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM)
                p.grad.data /= size


def average_params(params):
    """Average parameters across workers (no-op if not distributed)."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    size = float(dist.get_world_size())
    for p in params:
        if p is not None:
            with torch.no_grad():
                dist.all_reduce(p.data, op=dist.ReduceOp.SUM)
                p.data /= size


def sync_params(params):
    """Broadcast params from rank 0 (no-op if not distributed)."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    for p in params:
        with torch.no_grad():
            dist.broadcast(p, src=0)


def all_gather(tensor, log=None):
    """
    Gather a tensor from all ranks.
    Returns a list of tensors with length = world_size.
    In single-process mode, returns [tensor].
    """
    ws = _world_size_or_one()
    if log:
        log.info(f"Gathering tensor across {ws} device(s)...")
    if ws == 1 or not (dist.is_available() and dist.is_initialized()):
        return [tensor]
    gathered = [torch.zeros_like(tensor) for _ in range(ws)]
    with torch.no_grad():
        dist.all_gather(gathered, tensor)
    return gathered
