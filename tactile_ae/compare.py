"""Final, one-time test comparison: official vs fine-tuned, with the four adoption rules fixed before training finished.
usage: compare.py RUN/best.pt OUT_PREFIX"""
import json, sys, numpy as np, torch
from evaluate import load, per_tile, agg, show, official
ck, out = sys.argv[1:3]
def probe(Htr, Ytr, H, Y):                                                     # ridge: 512-D feature -> 6-axis wrench
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6; A = np.c_[(Htr - mu) / sd, np.ones(len(Htr))]; W = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ Ytr); p = np.c_[(H - mu) / sd, np.ones(len(H))] @ W
    return (1 - ((Y - p) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)).round(3).tolist()
D = {s: load(s) for s in ("val", "test_seen", "test_unseen")}; R, P, H = {}, {}, {}
for n in ("official", "finetuned"):
    m = official()
    if n == "finetuned": m.load_state_dict(torch.load(ck, map_location="cuda", weights_only=True))
    m.eval()
    for s in D: P[n, s], H[n, s] = per_tile(m, D[s][0], feats=True); R[n, s] = agg(P[n, s]); show(f"{n} {s}", R[n, s])
rng = np.random.default_rng(0); V = {}
for s in ("test_seen", "test_unseen"):
    S = D[s][1]["season"]; u = np.unique(S); ix = {k: np.where(S == k)[0] for k in u}; d = []
    for _ in range(1000):
        j = np.concatenate([ix[k] for k in rng.choice(u, len(u))]); a, b = agg(P["official", s][j]), agg(P["finetuned", s][j]); d.append((b["mae"] - a["mae"], abs(b["strong"]["bias"]) - abs(a["strong"]["bias"]), b["iou"] - a["iou"], b["bg"] - a["bg"]))
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0); a, b = R["official", s], R["finetuned", s]
    V[s] = dict(mae_lower=bool(hi[0] < 0), strong_bias_smaller=bool(abs(b["strong"]["bias"]) < abs(a["strong"]["bias"])), iou_not_lower=bool(b["iou"] >= a["iou"]), background_not_higher=bool(b["bg"] <= a["bg"]))
    print(s, "95%% CI by season: dMAE [%.2f, %.2f] d|strong bias| [%.2f, %.2f] dIoU [%.3f, %.3f] dbg [%.3f, %.3f]" % tuple(np.c_[lo, hi].ravel()), V[s])
    ev, et = (np.isfinite(D[k][1]["wrench"]).all(1) for k in ("val", s))
    for n in ("official", "finetuned"): print("  force probe R2 (Fx Fy Fz Tx Ty Tz)", n, probe(H[n, "val"][ev], D["val"][1]["wrench"][ev], H[n, s][et], D[s][1]["wrench"][et]))
ok = all(all(v.values()) for v in V.values()); print("ADOPT" if ok else "KEEP OFFICIAL")
json.dump(dict(adopt=ok, rules=V, metrics={f"{a}/{b}": r for (a, b), r in R.items()}), open(out + ".json", "w"), indent=1, default=float)
X = D["test_unseen"][0]; pk = P["official", "test_unseen"][:, 11]; o = np.argsort(pk); o = o[pk[o] > 10][np.linspace(0, (pk > 10).sum() - 1, 8).astype(int)]; Y = []
for n in ("official", "finetuned"):
    m = official()
    if n == "finetuned": m.load_state_dict(torch.load(ck, map_location="cuda", weights_only=True))
    m.eval()
    with torch.inference_mode(): x = torch.from_numpy(X[o]).cuda().float()[:, None]; Y.append(m.decoder(m.encode(x), torch.ones_like(x, dtype=torch.bool)).clamp(0, 255).cpu().numpy()[:, 0])
np.savez_compressed(out + "_samples.npz", X=X[o], official=Y[0], finetuned=Y[1])
