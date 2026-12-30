"""Reconstruction and force-readout metrics. Decoding uses NO input mask, because a world model will not have one."""
import glob, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/third_party/sharpawave-deform-encoder")
LEVELS = [(10, 80), (80, 140), (140, 256)]          # tile peak: light / medium / strong contact
def load(split, root="tiles"):
    fs = sorted(glob.glob(f"{root}/{split}/*.npz")); Z = [np.load(f) for f in fs]; k = [i for i, z in enumerate(Z) if len(z["finger"])]
    return np.concatenate([np.load(fs[i][:-1] + "y") for i in k]), {n: np.concatenate([Z[i][n] for i in k]) for n in ("finger", "wrench", "season")}
@torch.inference_mode()
def per_tile(model, X, bs=256, feats=False):
    """Per-tile sums, so any subset or bootstrap can be aggregated exactly."""
    out, H = [], []; yy, xx = torch.meshgrid(torch.arange(240., device="cuda"), torch.arange(240., device="cuda"), indexing="ij")
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).cuda().float()[:, None]
        with torch.autocast("cuda", torch.bfloat16): h = model.encode(x)
        h = h.float(); y = model.decoder(h, torch.ones_like(x, dtype=torch.bool)).clamp(0, 255); c = x > 10; q = y > 10; s = lambda t: t.flatten(1).sum(1).double()
        cen = lambda t: torch.stack([s(t * yy), s(t * xx)], 1) / s(t).clamp_min(1e-6)[:, None]
        out.append(torch.stack([s(c), s((x - y).abs() * c), s((y - x) * c), s((x - y) ** 2 * c), s(x * c), s(x * x * c), s(c & q), s(c | q), s(~c), s(y * ~c), (cen(x) - cen(y)).norm(dim=1), x.amax((1, 2, 3)).double(), y.amax((1, 2, 3)).double()], 1).cpu())
        if feats: H.append(h.flatten(1).cpu())
    return torch.cat(out).numpy(), (torch.cat(H).numpy() if feats else None)
def agg(P):
    P = P[P[:, 11] > 10]; n = P[:, 0].sum(); r = dict(tiles=len(P), mae=P[:, 1].sum() / n, bias=P[:, 2].sum() / n, r2=1 - P[:, 3].sum() / (P[:, 5].sum() - P[:, 4].sum() ** 2 / n), iou=np.mean(P[:, 6] / np.maximum(P[:, 7], 1)), bg=P[:, 9].sum() / P[:, 8].sum(), centroid=np.median(P[:, 10]))
    for (a, b), nme in zip(LEVELS, ("light", "medium", "strong")):
        q = P[(P[:, 11] > a) & (P[:, 11] <= b)]; m = q[:, 0].sum()
        if len(q): r[nme] = dict(tiles=len(q), mae=q[:, 1].sum() / m, bias=q[:, 2].sum() / m, level=q[:, 4].sum() / m)
    return r
def show(n, r): print(f"{n:24s} n={r['tiles']} MAE {r['mae']:.2f} bias {r['bias']:+.2f} R2 {r['r2']:.3f} IoU {r['iou']:.3f} bg {r['bg']:.3f} centroid {r['centroid']:.2f}px | " + " | ".join(f"{k} n={r[k]['tiles']} level {r[k]['level']:.0f} MAE {r[k]['mae']:.1f} bias {r[k]['bias']:+.1f}" for k in ("light", "medium", "strong") if k in r), flush=True)
def official():
    from sharpawave_deform_encoder import load_autoencoder
    return load_autoencoder("sharpawave_deform_autoencoder.safetensors", "cuda")
if __name__ == "__main__":
    m = official()
    for s in sys.argv[1:] or ["val"]: X, _ = load(s); show("official " + s, agg(per_tile(m, X)[0]))
