"""Fit touch PCA/scales and joint statistics on TRAIN data only; report reconstruction loss by PCA size on val tiles.
usage: fit_stats.py CACHE OUT.pt DIM"""
import glob, json, sys
import numpy as np, torch
from tactile import AE_DIR, load_ae
cache, out, DIM = sys.argv[1], sys.argv[2], int(sys.argv[3]); r = np.random.default_rng(0); ae = load_ae().cuda()
def tiles(split, n):
    fs = [f for f in sorted(glob.glob(f"{AE_DIR}/tiles/{split}/*.npz")) if len(np.load(f)["finger"])]; X, W = [], []
    for f in fs:
        z = np.load(f); m = np.load(f[:-1] + "y", mmap_mode="r"); k = np.sort(r.choice(len(m), min(len(m), n // len(fs)), False)); X.append(m[k]); W.append(z["wrench"][k])
    X, W = np.concatenate(X), np.concatenate(W); c = X.max((1, 2)) > 10; return torch.from_numpy(X[c]), torch.from_numpy(W[c])
@torch.inference_mode()
def enc(X): return torch.cat([ae.encode(x.cuda().float()[:, None]).flatten(1).double() for x in X.split(256)])
X, W = tiles("train", 60000); h0 = enc(torch.zeros(1, 240, 240))[0]; D = enc(X) - h0
ev, V = torch.linalg.eigh(D.T @ D / len(D)); ev, V = ev.flip(0), V.flip(1); print("energy kept", {k: round(float(ev[:k].sum() / ev.sum()), 4) for k in (8, 16, 32, 64, 128)})
scale = (ev.clamp_min(1e-12) * ev[0]).pow(.25)                                    # half-whitened: later components stay smaller, so noise there costs less
W = W[torch.isfinite(W).all(1)]; unit = torch.tensor([.5, .5, .5, .01, .01, .01]); ws = torch.asinh(W / unit).pow(2).mean(0).sqrt()
S = json.load(open(cache + "/index.json")); J = [np.load(f"{cache}/{s['id']:03d}.npy", mmap_mode="r")[::97, :130] for s in S if s["split"] == "train"]; J = np.concatenate(J)
sd = np.maximum(J.std(0), np.radians(1.)); torch.save(dict(dim=DIM, h0=h0.cpu(), basis=V.cpu(), scale=scale.cpu(), w_unit=unit, w_std=ws, state_mean=torch.tensor(J[:, :65].mean(0)), state_std=torch.tensor(sd[:65]), action_mean=torch.tensor(J[:, 65:].mean(0)), action_std=torch.tensor(sd[65:])), out)
print("latent std of first/32nd/64th/128th", [round(float((ev[i].sqrt() / scale[i])), 3) for i in (0, 31, 63, 127)], "wrench scale", ws.tolist())
Xv, _ = tiles("val", 4000); Hv = enc(Xv) - h0
with torch.inference_mode():
    for k in (8, 16, 32, 64, 128, 512):
        h = (Hv @ V[:, :k] @ V[:, :k].T + h0).float(); a = np.zeros(6)
        for hb, xb in zip(h.split(128), Xv.split(128)):
            x = xb.cuda().float(); on = x > 10; y = ae.decoder(hb[:, :, None, None], torch.ones(len(hb), 1, 240, 240, dtype=torch.bool, device="cuda")).clamp(0, 255)[:, 0]; q = y > 10
            a += [v.item() for v in ((y - x).abs()[on].sum(), on.sum(), ((on & q).sum((1, 2)) / (on | q).sum((1, 2)).clamp_min(1)).sum(), len(x) * torch.ones(()), y[~on].sum(), (~on).sum())]
        print(f"PCA {k:3d}: contact MAE {a[0]/a[1]:.2f}  IoU {a[2]/a[3]:.3f}  background {a[4]/a[5]:.3f}", flush=True)
