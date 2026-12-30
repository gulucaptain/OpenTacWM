"""Fine-tune the Sharpa deformation autoencoder (architecture and I/O unchanged). usage: finetune.py OUT STEPS LR
Model selection uses val only; the test sets are never read here."""
import glob, json, math, os, sys, threading, queue, time
import numpy as np, torch
from evaluate import load, per_tile, agg, show, official
out, STEPS, LR = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); BS = 256
torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = True; os.makedirs(out, exist_ok=True)
fs = sorted(glob.glob("tiles/train/*.npz")); Z = np.load("tiles/train_index.npz"); fin, pk, n = Z["finger"], Z["peak"], Z["count"]
mm = [np.load(f[:-1] + "y", mmap_mode="r") if c else None for f, c in zip(fs, n)]; assert [len(a) if a is not None else 0 for a in mm] == n.tolist(); off = np.r_[0, np.cumsum(n)]
def get(ix):
    s = np.searchsorted(off, ix, "right") - 1; return np.stack([mm[a][b - off[a]] for a, b in zip(s, ix)])
con = pk > 10; print("train tiles", len(pk), "contact", int(con.sum()), "per finger", np.bincount(fin[con], minlength=10).tolist(), flush=True)
lev = np.digitize(pk, [80, 140]); cell = fin * 3 + lev; cnt = np.bincount(cell[con], minlength=30); w = np.where(con, 1 / np.sqrt(np.maximum(cnt[cell], 1)), 0.); w /= w.sum(); w = np.where(con, .95 * w, .05 / max(1, (~con).sum())); cdf = np.cumsum(w / w.sum())
Q = queue.Queue(16)
def feed(seed):
    r = np.random.default_rng(seed)
    while True: Q.put(torch.from_numpy(get(np.minimum(np.searchsorted(cdf, r.random(BS)), len(pk) - 1))).pin_memory())
for s in range(8): threading.Thread(target=feed, args=(s,), daemon=True).start()
m = official(); m.train().to(memory_format=torch.channels_last); torch.backends.cudnn.benchmark = True; opt = torch.optim.AdamW(m.parameters(), LR, weight_decay=.01, fused=True); ema = {k: v.detach().clone() for k, v in m.state_dict().items()}
def loss_fn(y, x):
    e = (y - x) / 255; c = (x > 10).float(); fg = (e.abs() * c).sum() / c.sum().clamp_min(1); f2 = (e ** 2 * c).sum() / c.sum().clamp_min(1); bg = (e.abs() * (1 - c)).sum() / (1 - c).sum().clamp_min(1)
    return fg + 2 * f2 + 2 * bg, fg, bg
def check(step):
    cur = {k: v.detach().clone() for k, v in m.state_dict().items()}; m.load_state_dict(ema); m.eval(); r = agg(per_tile(m, V)[0]); show(f"val step {step}", r); m.load_state_dict(cur); m.train(); return r
V = load("val")[0]; best = check(0)["mae"]; t0 = time.time(); log = open(out + "/log.jsonl", "a")
for i in range(1, STEPS + 1):
    lr = LR * min(1, i / 500) * (.02 + .98 * .5 * (1 + math.cos(math.pi * i / STEPS)))
    for g in opt.param_groups: g["lr"] = lr
    x = Q.get().cuda(non_blocking=True).float()[:, None]
    with torch.autocast("cuda", torch.bfloat16): f = m.decoder.deformation_head(m.decoder.upsample_layer(m.encode(x)))
    y = m.decoder.kmap_conv(m.decoder._dequantize(f.float()))[:, :1]; L, fg, bg = loss_fn(y, x); opt.zero_grad(set_to_none=True); L.backward(); gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    if not torch.isfinite(gn): sys.exit(f"non-finite gradient at {i}")
    with torch.no_grad(): d = min(.999, i / (i + 10)); [ema[k].lerp_(v, 1 - d) if v.is_floating_point() else ema[k].copy_(v) for k, v in m.state_dict().items()]
    if i % 200 == 0: print(f"{i} loss {L.item():.4f} fg-MAE {fg.item()*255:.2f} bg {bg.item()*255:.3f} gn {gn:.2f} {i/(time.time()-t0):.1f} it/s mem {torch.cuda.max_memory_reserved()/1e9:.1f}GB", flush=True)
    if i % 1000 == 0 or i == STEPS:
        r = check(i); log.write(json.dumps(dict(step=i, **r)) + "\n"); log.flush(); torch.save(ema, out + "/last.pt")
        if r["mae"] < best: best = r["mae"]; torch.save(ema, out + "/best.pt")
print("DONE best val MAE", round(best, 3))
