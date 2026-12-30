"""Checks with the real Wan weights: VAE reconstruction on our clips, and whether the untouched base model denoises our video latents.
usage: check_base.py WAN_DIR text_emb.pt"""
import sys, time, numpy as np, torch
from common import *; from data import Clips; from model import build
wan, txt = sys.argv[1:]; dev = "cuda"; C = Clips("../cache", ("val",)); r = np.random.default_rng(3); D = [C.get(*C.uniform(r)) for _ in range(4)]; vae = VAE(wan, dev); u = torch.stack([d["video"] for d in D]).to(dev)
t = time.time(); z = vae.encode(u); torch.cuda.synchronize(); te = (time.time() - t) / 4; y = vae.decode(z); mse = (y.float() - u.float()).pow(2).flatten(1).mean(1); print("latent", tuple(z.shape), "mean %.2f std %.2f" % (z.mean(), z.std()), "encode %.2f s/clip" % te, "VAE PSNR", (10 * torch.log10(255 ** 2 / mse)).round(decimals=1).tolist(), flush=True)
m = build(dict(touch="none", lora=0, touch_dim=64), torch.load("stats.pt", weights_only=True), wan); m = m.to(torch.bfloat16).to(dev).eval(); print("params %.2fB" % (sum(p.numel() for p in m.wan.parameters()) / 1e9)); T = Text(txt); st, ac = (torch.stack([d[k] for d in D]).to(dev) for k in ("state", "action")); e = torch.randn_like(z)
for s in (.3, .6, .9):
    x = (1 - s) * z + s * e; x[:, :, 0] = z[:, :, 0]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): v = m(x, None, torch.full((4,), s, device=dev), st, ac, T([d["text"] for d in D], dev))[0]
    g = (v - (e - z))[:, :, 1:].pow(2).mean().item(); print(f"sigma {s}: base velocity MSE {g:.3f} (predicting zero: {(e - z)[:, :, 1:].pow(2).mean().item():.3f})", flush=True)
