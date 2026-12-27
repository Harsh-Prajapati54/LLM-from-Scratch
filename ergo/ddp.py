"""
    Multi-GPU training (DDP) helpers for train.py
    Every function also works without DDP (one GPU or the CPU): then it does nothing.

    2 GPUs:     torchrun --standalone --nproc_per_node=2 train.py
    normal:     python train.py
"""
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def is_ddp():
    """True when this process is one of several started by torchrun"""
    return dist.is_available() and dist.is_initialized()

def setup():
    """start DDP if torchrun launched this script; returns rank, world_size, device, master"""
    if "RANK" not in os.environ:                       # plain: python train.py
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device, True

    if torch.cuda.is_available():
        local_rank = int(os.environ["LOCAL_RANK"])     # which GPU on this machine: 0 or 1
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        backend = "nccl"                               # fast GPU-to-GPU
    else:
        device = torch.device("cpu")
        backend = "gloo"                               # CPU test run
    dist.init_process_group(backend=backend)
    rank, world_size = dist.get_rank(), dist.get_world_size()
    return rank, world_size, device, rank == 0         # master: only GPU 0 prints and saves

def wrap(model, device):
    """
        find_unused_parameters: an expert no token chose gets no gradient (MoE.forward skips it);
                                without this, DDP stops with an error the first time that happens
        broadcast_buffers=False: expert_bias is kept equal by sync_expert_counts, no need to copy it
    """
    if not is_ddp():
        return model
    device_ids = [device.index] if device.type == "cuda" else None
    return DDP(model, device_ids=device_ids, find_unused_parameters=True, broadcast_buffers=False)


def unwrap(model):
    """the real Ergo model inside the DDP wrapper"""
    return model.module if isinstance(model, DDP) else model

def sync_expert_counts(model):
    """add up every GPU's tokens_per_expert, so update_bias sets the same expert_bias everywhere"""
    if not is_ddp():
        return
    for m in unwrap(model).modules():
        if hasattr(m, "tokens_per_expert"):            # the Router in every MoE block
            dist.all_reduce(m.tokens_per_expert)       # default op is SUM
            

def agree(flag, device):
    """GPU 0's True/False, sent to every GPU, so all of them stop on the same step"""
    if not is_ddp():
        return flag
    t = torch.tensor(int(flag), device=device)
    dist.broadcast(t, src=0)
    return bool(t.item())

def cleanup():
    if is_ddp():
        dist.destroy_process_group()