"""Flow-matching training. Single GPU: python train.py CONFIG OUT [--wan DIR] ... Multi-GPU: torchrun --nproc_per_node N train.py ...
Resumes from OUT/last.pt automatically. Without --wan it trains a tiny random network with a fake VAE (pipeline test only)."""
import argparse, ctypes, faulthandler, json, math, os, signal, sys, time
os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"      # before numpy: on fragmented memory each huge-page request makes the kernel compact memory, which froze all data workers
import numpy as np, torch, torch.distributed as dist
from common import *; from shard import shard, full, clip; from optim import AdamWLean; from data import TrainStream, Clips; from model import build; from tactile import TouchCodec
a = argparse.ArgumentParser(); a.add_argument("config"); a.add_argument("out"); a.add_argument("--wan"); a.add_argument("--cache", default="../cache"); a.add_argument("--stats", default="stats.pt"); a.add_argument("--text"); a.add_argument("--steps", type=int); a.add_argument("--no-save", action="store_true"); a.add_argument("--mem-gb", type=float); a.add_argument("--workers", type=int, default=12); a.add_argument("--save-every", type=int, default=500); a.add_argument("--val-every", type=int, default=500); a.add_argument("--keep-every", type=int, default=5000); a.add_argument("--hang-s", type=int, default=300); a.add_argument("--set", nargs="*", default=[]); a = a.parse_args()
cfg = load_cfg(a.config); cfg.update({k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}); steps = a.steps or cfg["steps"]
rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)); dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))); torch.cuda.set_device(dev)
if world > 1: dist.init_process_group("nccl")
if a.mem_gb: torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(dev).total_memory)
torch.manual_seed(1000);      # same initial weights on every rank; reseeded per rank below
torch.backends.cuda.matmul.allow_tf32 = True; os.makedirs(a.out, exist_ok=True); say = lambda *x: print(*x, flush=True) if rank == 0 else None
stats = torch.load(a.stats, weights_only=True); m = build(cfg, stats, a.wan, tiny=a.wan is None); assert world == 1 or not (cfg["lora"] or cfg["ema"]), "multi-GPU supports full fine-tuning without EMA"; m = shard(m, world) if world > 1 else m.to(dev); m.grad_ckpt = cfg["grad_ckpt"]; m.ckpt_skip = cfg.get("ckpt_skip", 0); m.train(); vae = VAE(a.wan, dev); codec = TouchCodec(a.stats, cfg["touch_dim"]).to(dev) if cfg["touch"] != "none" else None; text = Text(a.text)
new = {id(p) for p in m.new_parameters()}; P = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
opt = (AdamWLean if cfg.get('lean_optim') else torch.optim.AdamW)([dict(params=[p for _, p in P if id(p) in new], lr=cfg["lr_new"]), dict(params=[p for _, p in P if id(p) not in new], lr=cfg["lr_wan"])], betas=(.9, .95), weight_decay=.01, **({} if cfg.get('lean_optim') else dict(fused=True))); base = [g["lr"] for g in opt.param_groups]
say(f"{cfg['touch']}: trainable {sum(p.numel() for _, p in P)/1e6:.1f}M (new {sum(p.numel() for p in m.new_parameters())/1e6:.1f}M), world {world}"); start = 0; ema = {n: p.detach().clone() for n, p in P} if cfg["ema"] else None
if os.path.exists(a.out + "/last.pt"):
    s = torch.load(a.out + "/last.pt", map_location="cpu", weights_only=True, mmap=True); assert s["cfg"]["touch"] == cfg["touch"]; load_trainable(m, a.out + "/last.pt"); opt.load_state_dict(s["opt"]); start = s["step"]; ema = {k: v.to(dev) for k, v in s["ema"].items()} if ema else None; say("resumed at", start); del s
torch.manual_seed(1000 + rank + 7919 * start)
if rank == 0: json.dump(dict(cfg, args=vars(a)), open(a.out + "/config.json", "w"), indent=1)
def die_with_parent(_): ctypes.CDLL(None).prctl(1, signal.SIGKILL)      # after a hang exit, stuck data workers would keep the GPU memory and block the restart
dl = iter(torch.utils.data.DataLoader(TrainStream(a.cache, cfg["finger_ratio"], seed=start, rank=rank), batch_size=cfg["batch"], num_workers=a.workers, pin_memory=True, prefetch_factor=2, persistent_workers=True, worker_init_fn=die_with_parent))
stop = []; signal.signal(signal.SIGTERM, lambda *_: stop.append(1))                       # save before the machine goes away
def whole(dtype=None):
    """All trainable weights on rank 0's CPU. Collective."""
    w = {}
    for n, p in P:
        x = full(p.detach())
        if rank == 0: w[n] = x.to("cpu", dtype or x.dtype)
    return w
def norm(x):
    """Global denominator / world, so that averaging over ranks equals one big batch."""
    if world > 1: x = x.detach().clone(); dist.all_reduce(x)
    return x.clamp_min(1) / world
def save(i):
    if a.no_save: return
    o = opt.full_state_dict(rank == 0) if cfg.get("lean_optim") else opt.state_dict(); w = whole()
    if rank == 0: torch.save(dict(step=i, cfg=cfg, model=w, ema={k: v.cpu() for k, v in ema.items()} if ema else None, opt=o), a.out + "/tmp.pt"); os.replace(a.out + "/tmp.pt", a.out + "/last.pt")
    if world > 1: dist.barrier()
def losses(b, sg=None, g=None):
    B = len(b["zv"]); rnd = lambda z: torch.randn(z.shape, generator=g, device=dev); drop = cfg["text_drop"] if sg is None else 0.; sg = shift(torch.rand(B, device=dev), cfg["shift"]) if sg is None else sg; e = rnd(b["zv"]); s = sg.view(-1, 1, 1, 1, 1); x = (1 - s) * b["zv"] + s * e; x[:, :, 0] = b["zv"][:, :, 0]; zt = et = None
    if codec: et = rnd(b["zt"]); zt = (1 - s) * b["zt"] + s * et; zt[:, :HIST] = b["zt"][:, :HIST]
    # no weight cache: it would hold a second (bf16) copy of the 5B weights, ~9 GB, on top of accumulated gradients
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False): v, t = m(x, zt, sg, b["state"], b["action"], text(b["text"], dev, drop))
    L = dict(video=(v - (e - b["zv"]))[:, :, 1:].pow(2).mean())
    if codec:
        d = (t - (et - b["zt"]))[:, HIST:].pow(2); D = cfg["touch_dim"]; w = 1 + (cfg["contact_weight"] - 1) * (b["zt"][:, HIST:, ..., :D].abs().amax(-1) > .05).float()     # contact is only ~16% of finger-time
        f = w * b["force_ok"].view(-1, 1, 1, 1); L["deform"] = (d[..., :D].mean(-1) * w).sum() / norm(w.sum()); L["wrench"] = (d[..., D:].mean(-1) * f).sum() / norm(f.sum())
    return L
VAL = None
@torch.no_grad()
def validate(i):
    """Fixed clips, noise and noise levels. 'swap' gives each clip another clip's state and actions: the gap shows how much the model listens to actions."""
    global VAL
    if VAL is None: C = Clips(a.cache, ("val",)); r = np.random.default_rng(11); VAL = [torch.utils.data.default_collate([C.get(*(C.uniform if (j + k) % 2 else C.finger)(r)) for k in range(2)]) for j in range(8)]
    m.eval(); R = {}
    for j, b in enumerate(VAL):
        b = encode_batch(b, vae, codec, dev); w = dict(b, state=b["state"].flip(0), action=b["action"].flip(0))
        for q in (.5, .9):
            for n, c in (("val", b), ("swap", w)):
                for k, x in losses(c, torch.full((2,), q, device=dev), torch.Generator(dev).manual_seed(100 + j)).items(): R[f"{n}_{k}"] = R.get(f"{n}_{k}", 0) + float(x) / 16
    m.train(); torch.cuda.empty_cache(); R = {k: round(v, 4) for k, v in R.items()} | dict(step=i); say(json.dumps(R))
    if rank == 0: open(a.out + "/val.jsonl", "a").write(json.dumps(R) + "\n")
if a.val_every and start == 0: validate(0)
t0, wait, acc, last = time.time(), 0., {}, start
for i in range(start + 1, steps + 1):
    faulthandler.dump_traceback_later(a.hang_s, exit=True)      # stuck step: print every thread's stack and exit, the supervisor restarts
    k = min(1, i / cfg["warmup"]) * (.1 + .45 * (1 + math.cos(math.pi * min(1, i / steps))))
    for g, l in zip(opt.param_groups, base): g["lr"] = l * k
    q = time.time(); raw = [next(dl) for _ in range(cfg["accum"])]; wait += time.time() - q
    micro = [{k: v for k, v in encode_batch(b, vae, codec, dev).items() if k not in ("video", "deform")} for b in raw]      # encode before gradients exist. Never empty_cache() here: re-mapping ~30 GB every step stalls the driver
    for j, b in enumerate(micro):
        L = losses(b); (sum(L[n] * cfg["loss"][n] for n in L) / cfg["accum"]).backward()
        for n, x in L.items(): acc[n] = acc.get(n, 0) + x.detach() / cfg["accum"]
    gn = clip([p for _, p in P], 1., world)
    if not torch.isfinite(gn): say("non-finite gradient, step skipped", i); opt.zero_grad(set_to_none=True); continue
    opt.step(); opt.zero_grad(set_to_none=True)
    if ema:
        with torch.no_grad(): d = min(cfg["ema"], i / (i + 10)); torch._foreach_lerp_([ema[n] for n, _ in P], [p for _, p in P], 1 - d)
    if i % cfg["log_every"] == 0:
        if world > 1: [dist.all_reduce(x, dist.ReduceOp.AVG) for x in acc.values()]
        r = {n: round(float(x) / cfg["log_every"], 4) for n, x in acc.items()}; acc = {}; dt = (time.time() - t0) / (i - last); r.update(step=i, gn=round(float(gn), 2), s_per_step=round(dt, 3), data_wait=round(wait / (time.time() - t0), 3), mem_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)); say(json.dumps(r))
        if rank == 0: open(a.out + "/log.jsonl", "a").write(json.dumps(r) + "\n")
        t0, wait, last = time.time(), 0., i
    faulthandler.dump_traceback_later(1800, exit=True)            # saving and validation may take longer
    if os.path.exists(a.out + "/STOP"): stop.append(1)
    if world > 1:                                                 # all ranks must stop at the same step
        q = torch.tensor(float(bool(stop)), device=dev); dist.all_reduce(q)
        if q > 0: stop.append(1)
    if i % a.save_every == 0 or i == steps or stop: save(i)
    if a.val_every and (i % a.val_every == 0 or i == steps): validate(i)
    if not a.no_save and (i % a.keep_every == 0 or i == steps):
        w = whole(torch.bfloat16)
        if rank == 0: torch.save(dict(step=i, cfg=cfg, model=w), a.out + f"/weights_{i}.pt")
    if stop: say("stopped and saved at", i); break
faulthandler.cancel_dump_traceback_later(); say("DONE" if not stop else "STOPPED")
if world > 1: dist.barrier()
sys.stdout.flush(); os._exit(0)      # data workers can hang the normal interpreter shutdown and keep the GPU memory
