"""Roll out fixed held-out clips and score video and touch against the recording and against copying the last observation.
usage: evaluate.py RUN_DIR SPLIT N [--wan DIR] [--text F] [--sample-steps 30] [--actions real|hold|swap] [--ema]"""
import argparse, json
import numpy as np, torch
from common import *; from data import Clips; from model import build; from tactile import TouchCodec
a = argparse.ArgumentParser(); a.add_argument("run"); a.add_argument("split"); a.add_argument("n", type=int); a.add_argument("--wan"); a.add_argument("--text"); a.add_argument("--cache", default="../cache"); a.add_argument("--stats", default="stats.pt"); a.add_argument("--sample-steps", type=int, default=30); a.add_argument("--actions", default="real"); a.add_argument("--ema", action="store_true"); a.add_argument("--mem-gb", type=float); a = a.parse_args(); dev = "cuda"
limit_memory(a.mem_gb)
cfg = json.load(open(a.run + "/config.json")); m = build(cfg, torch.load(a.stats, weights_only=True), a.wan, tiny=a.wan is None).to(dev).eval(); load_trainable(m, checkpoint(a.run), "ema" if a.ema else "model"); vae, text = VAE(a.wan, dev), Text(a.text); codec = TouchCodec(a.stats, cfg["touch_dim"]).to(dev)
C = Clips(a.cache, (a.split,)); r = np.random.default_rng(7); pick = [C.uniform(r) for _ in range(a.n)]; other = pick[1:] + pick[:1]
@torch.no_grad()
def rollout(b, seed):
    g = torch.Generator(dev).manual_seed(seed); x = torch.randn(b["zv"].shape, generator=g, device=dev); z = torch.randn(b["zt"].shape, generator=g, device=dev) if cfg["touch"] != "none" else None; S = shift(torch.linspace(1, 0, a.sample_steps + 1), cfg["shift"]).tolist(); tx = text(b["text"], dev)
    for s, n in zip(S[:-1], S[1:]):
        x[:, :, 0] = b["zv"][:, :, 0]
        if z is not None: z[:, :HIST] = b["zt"][:, :HIST]
        with torch.autocast("cuda", torch.bfloat16): v, t = m(x, z, torch.full((len(x),), s, device=dev), b["state"], b["action"], tx)
        x = x + (n - s) * v; z = z + (n - s) * t if z is not None else None
    x[:, :, 0] = b["zv"][:, :, 0]; return x, z
def touch_stats(y, w, Y, W, ok, changed):
    """Counts for F1 (all fingers, and only fingers whose contact changes), deformation error, force error."""
    p, q = y.amax((-1, -2)) > 10, Y.amax((-1, -2)) > 10; c = changed.expand_as(q); u = p | q; f = (w[..., :3].norm(dim=-1) - W[..., :3].norm(dim=-1)).abs()
    return [(p & q).sum(), (p & ~q).sum(), (~p & q).sum(), (p & q & c).sum(), (p & ~q & c).sum(), (~p & q & c).sum(), (y - Y).abs()[u].mean(-1).mean(-1).sum(), u.sum(), f[u].sum() * ok, u.sum() * ok]
T, V = {k: np.zeros(10) for k in ("model", "copy_last")}, {"model": [], "copy_last": []}
for n, ((i, row), (i2, row2)) in enumerate(zip(pick, other)):
    b = C.get(i, row)
    if a.actions == "hold": b["action"][:] = b["action"][HIST - 1, -1]
    if a.actions == "swap": o = torch.from_numpy(C.rows(i2)[np.maximum(row2 + ACTION_ROWS, 0).ravel(), 65:130].reshape(-1, ACT, 65).copy()); b["action"][HIST:] = b["action"][HIST - 1, -1] + o[HIST:] - o[HIST - 1, -1]
    b = {k: (v[None] if torch.is_tensor(v) else [v]) for k, v in b.items()}; b = encode_batch(b, vae, codec, dev); x, z = rollout(b, n)
    tgt = b["zv"][:, :, 1:]; last = b["zv"][:, :, :1].expand_as(tgt); V["model"].append(float((x[:, :, 1:] - tgt).pow(2).mean())); V["copy_last"].append(float((last - tgt).pow(2).mean()))     # latent MSE; pixel metrics need the real VAE
    if not vae.fake:
        G = b["video"][:, 1:].float(); mse = lambda p: float((p.float() - G).pow(2).mean()); V.setdefault("psnr_model", []).append(-10 * np.log10(mse(vae.decode(x)[:, 1:]) / 255 ** 2)); V.setdefault("psnr_copy_last", []).append(-10 * np.log10(max(1e-6, mse(b["video"][:, :1].expand_as(G))) / 255 ** 2))
    Y, W = b["deform"][0, HIST:].float(), b["wrench"][0, HIST:]; c = Y.amax((-1, -2)) > 10; ch = (c.flatten(0, 1).any(0) & ~c.flatten(0, 1).all(0))[None, None]; ok = float(b["force_ok"])
    cand = {"copy_last": (b["deform"][:, HIST - 1, -1:].float().expand(FUT, SUB, -1, -1, -1), b["wrench"][:, HIST - 1, -1:].expand(FUT, SUB, -1, -1))}
    if z is not None: cand["model"] = codec.decode(z[0, HIST:])
    for k, (y, w) in cand.items(): T[k] += [float(v) for v in touch_stats(y, w, Y, W, ok, ch)]
f1 = lambda t, p, n: round(2 * t / max(1, 2 * t + p + n), 3); R = dict(split=a.split, clips=a.n, actions=a.actions, video={k: round(float(np.mean(v)), 4) for k, v in V.items()})
for k, t in T.items():
    if t.any(): R[k] = dict(contact_f1=f1(*t[:3]), contact_f1_changing=f1(*t[3:6]), deform_mae=round(t[6] / max(1, t[7]), 3), force_mae_N=round(t[8] / max(1, t[9]), 3))
print(json.dumps(R, indent=1)); json.dump(R, open(f"{a.run}/eval_{a.split}_{a.actions}.json", "w"), indent=1)
