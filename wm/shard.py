"""Sharded training (FSDP2): parameters, gradients and optimizer states are split over the GPUs; checkpoints stay full, so 1-GPU and N-GPU runs can resume each other."""
import torch, torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
def shard(m, world):
    """m must be on the CPU and identical on every rank. Afterwards its parameters are DTensors (new objects)."""
    from torch.distributed.fsdp import fully_shard
    mesh = dist.init_device_mesh("cuda", (world,)) if hasattr(dist, "init_device_mesh") else __import__("torch.distributed.device_mesh", fromlist=["x"]).init_device_mesh("cuda", (world,))
    for b in m.wan.blocks: fully_shard(b, mesh=mesh)
    return fully_shard(m, mesh=mesh)
def local(t): return t._local_tensor if isinstance(t, DTensor) else t
def full(t, like=None):
    """Whole tensor (collective call). like: the DTensor parameter that a plain local shard t belongs to."""
    if isinstance(like, DTensor): t = DTensor.from_local(t, like.device_mesh, like.placements, shape=like.shape, stride=like.stride())
    return t.full_tensor() if isinstance(t, DTensor) else t
def part(t, like):
    """This rank's slice of a whole tensor t."""
    if not isinstance(like, DTensor): return t
    n, o = compute_local_shape_and_global_offset(like.shape, like.device_mesh, like.placements); return t[tuple(slice(a, a + k) for a, k in zip(o, n))]
def clip(ps, limit, world):
    g = [local(p.grad) for p in ps if p.grad is not None]; s = torch.stack([x.float().pow(2).sum() for x in g]).sum()
    if world > 1: dist.all_reduce(s)
    n = s.sqrt(); torch._foreach_mul_(g, (limit / (n + 1e-6)).clamp(max=1.)); return n
