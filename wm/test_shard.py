"""torchrun --nproc_per_node N test_shard.py : sharded training must match one-GPU training on the same global batch, and checkpoints must round-trip."""
import os, sys, torch, torch.distributed as dist
from common import *; from shard import shard, full, clip, local; from optim import AdamWLean; from model import build
r, w = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]); d = torch.device("cuda", int(os.environ["LOCAL_RANK"])); torch.cuda.set_device(d); dist.init_process_group("nccl")
st = torch.load("stats.pt", weights_only=True); H_, F_ = HIST, FUT
def data():
    g = torch.Generator().manual_seed(5); R = lambda *s: torch.randn(*s, generator=g).to(d); return dict(zv=R(w, 48, 1 + F_, 8, 8), zt=R(w, H_ + F_, SUB, 10, 70), sg=torch.linspace(.2, .9, w).to(d), state=R(w, 65), action=R(w, H_ + F_, ACT, 65), text=R(w, 512, 4096), tv=R(w, 48, 1 + F_, 8, 8), tt=R(w, H_ + F_, SUB, 10, 70))
def make(touch, sharded):
    torch.manual_seed(1); m = build(dict(touch=touch, lora=0, touch_dim=64), st, tiny=True); m = shard(m, w) if sharded else m.to(d); m.grad_ckpt = True; return m, AdamWLean([p for p in m.parameters()], 1e-3)
def step(m, o, b, k):
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False): v, t = m(b["zv"], b["zt"] if m.touch != "none" else None, b["sg"], b["state"], b["action"], b["text"])
    l = (v - b["tv"]).pow(2).mean() + ((t - b["tt"]).pow(2).mean() if t is not None else 0); l.backward(); n = clip(list(m.parameters()), 1., k); o.step(); o.zero_grad(set_to_none=True); return n.item()
B = data(); mine = {k: v[r:r + 1] for k, v in B.items()}
for touch in sys.argv[1:] or ("none", "mixed", "finger"):
    m1, o1 = make(touch, False); m2, o2 = make(touch, True); init = {n: p.detach().clone() for n, p in m1.named_parameters()}
    N = [(step(m1, o1, B, 1), step(m2, o2, mine, w)) for _ in range(5)]; e = c = 0.
    for (n, p), (k, q) in zip(m1.named_parameters(), m2.named_parameters()): assert n == k; x = full(q.detach()); e += (x - p).pow(2).sum().item(); c += (p - init[n]).pow(2).sum().item()
    sd = o2.full_state_dict(True); W = {n: full(p.detach()).cpu() for n, p in m2.named_parameters()}
    if r == 0: torch.save(dict(model=W, opt=sd), "/dev/shm/opentacwm_shard_test.pt")
    dist.barrier(); S = torch.load("/dev/shm/opentacwm_shard_test.pt", weights_only=True, mmap=True, map_location="cpu"); eq = lambda a, b: all(torch.equal(local(x), local(y)) for x, y in zip(a.parameters(), b.parameters())); L = []
    for _ in range(2): m3, o3 = make(touch, True); load_trainable(m3, "/dev/shm/opentacwm_shard_test.pt"); o3.load_state_dict(S["opt"]); L.append((m3, o3))
    same = all(eq(m2, m) and all(torch.equal(o2.state[p][k], o.state[q][k]) for p, q in zip(m2.parameters(), m.parameters()) for k in "mv") and [g["t"] for g in o.param_groups] == [g["t"] for g in o2.param_groups] for m, o in L)
    old = [local(p).clone() for p in m2.parameters()]; [step(m, o, mine, w) for m, o in [(m2, o2)] + L]; dist_ = lambda a, b: (sum((local(x) - local(y)).pow(2).sum().item() for x, y in zip(a.parameters(), b.parameters())) / max(1e-30, sum((x - local(y)).pow(2).sum().item() for x, y in zip(old, a.parameters())))) ** .5
    after, control = dist_(m2, L[0][0]), dist_(L[0][0], L[1][0]); m4, o4 = make(touch, False); load_trainable(m4, "/dev/shm/opentacwm_shard_test.pt"); o4.load_state_dict(S["opt"]); one = all(torch.equal(p.detach().cpu(), W[n]) for n, p in m4.named_parameters()); rel = (e / c) ** .5
    if r == 0: print(touch, "grad norms", [(round(a, 4), round(b, 4)) for a, b in N], "| param diff / total change %.4f" % rel, "| restored state exact", same, "| next step: resumed vs original %.1e, two identical restores %.1e" % (after, control), "| loads on 1 GPU", one, flush=True)
    assert rel < .1 and same and one and after < 3 * control + 1e-3; dist.barrier()
if r == 0: os.remove("/dev/shm/opentacwm_shard_test.pt"); print("ALL PASSED", flush=True)
dist.destroy_process_group()
