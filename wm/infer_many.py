"""Touch predictions for hundreds of held-out clips, to compare models (real actions, no video decoding).
Needs a model with touch (configs b and c).
usage: infer_many.py RUN_DIR OUT --wan DIR --text F [--samples 8] [--batch 16] [--range LO:HI]
Per split: UNIFORM clips drawn uniformly in time and FINGER clips around single-finger events, at most one clip per episode.
Clips and noise depend only on the clip number, so every model gets the same ones. Finished clips are skipped on a rerun.
Writes OUT/SPLIT_KKK.npz: w [sample, 48, 10, 6] force, d [sample, 48, 10] largest deformation, gt_w, gt_d, last_w, last_d (last observation)."""
import argparse, json, os, time
import numpy as np, torch
from common import *; from data import Clips; from model import build; from tactile import TouchCodec
UNIFORM, FINGER = 128, 64
a = argparse.ArgumentParser(); a.add_argument("run"); a.add_argument("out"); a.add_argument("--wan"); a.add_argument("--text"); a.add_argument("--splits", default="test_seen,test_unseen"); a.add_argument("--samples", type=int, default=8)
a.add_argument("--batch", type=int, default=16); a.add_argument("--range", default="0:100000", help="job numbers LO:HI, to split the work over GPUs"); a.add_argument("--cache", default="../cache"); a.add_argument("--stats", default="stats.pt"); a.add_argument("--sample-steps", type=int, default=30); a.add_argument("--mem-gb", type=float)
a = a.parse_args(); dev = "cuda"; os.makedirs(a.out, exist_ok=True); limit_memory(a.mem_gb)

def pick(split):
    c = Clips(a.cache, (split,)); r = np.random.default_rng([11, len(split)]); seen, out = set(), []
    for kind, n in (("finger", FINGER), ("uniform", UNIFORM)):
        k = tries = 0
        while k < n:
            i, row = getattr(c, kind)(r); e = int(np.searchsorted(c.by_start[i], row, "right") - 1); tries += 1
            if tries > 100 * n: raise SystemExit(f"{split}: not enough episodes")
            if (i, e) in seen: continue
            seen.add((i, e)); out.append((kind, i, e, row)); k += 1
    return [(split, k, *out[j]) for k, j in enumerate(r.permutation(len(out)))]          # shuffled, so a partial run is still balanced

class Jobs(torch.utils.data.Dataset):
    def __init__(self, jobs): self.jobs, self.c = jobs, Clips(a.cache, tuple(a.splits.split(",")))
    def __len__(self): return len(self.jobs)
    def __getitem__(self, n):
        split, k, kind, i, e, row = self.jobs[n]; return self.c.get(i, row) | dict(job=n)

lo, hi = map(int, a.range.split(":")); per = [pick(s) for s in a.splits.split(",")]; jobs = [j for t in zip(*per) for j in t]; json.dump(jobs, open(a.out + "/jobs.json", "w")); name = lambda j: f"{a.out}/{j[0]}_{j[1]:03d}.npz"
todo = [n for n, j in enumerate(jobs) if lo <= n < hi and not os.path.exists(name(j))]; print(len(jobs), "clips,", len(todo), "to do", flush=True)
cfg = json.load(open(a.run + "/config.json")); m = build(cfg, torch.load(a.stats, weights_only=True), a.wan); m.wan.to(torch.bfloat16); load_trainable(m, checkpoint(a.run)); m = m.to(dev).eval()
vae, text, codec = VAE(a.wan, dev), Text(a.text), TouchCodec(a.stats, cfg["touch_dim"]).to(dev); S = shift(torch.linspace(1, 0, a.sample_steps + 1), cfg["shift"]).tolist()
D = Jobs(jobs); peak = lambda y: y.amax((-1, -2)).flatten(1, 2).float().cpu().numpy()
for b in torch.utils.data.DataLoader(torch.utils.data.Subset(D, todo), batch_size=a.batch, num_workers=8):
    t0 = time.time(); ids = b.pop("job").tolist(); b = encode_batch(b, vae, codec, dev); tx = text(b["text"], dev); W, P = [], []
    for q in range(a.samples):
        G = [torch.Generator(dev).manual_seed(100000 * q + n) for n in ids]; X, Z = zip(*[(torch.randn(b["zv"].shape[1:], generator=g, device=dev), torch.randn(b["zt"].shape[1:], generator=g, device=dev)) for g in G]); x, z = torch.stack(X), torch.stack(Z)
        with torch.no_grad():
            for s, n in zip(S[:-1], S[1:]):
                x[:, :, 0] = b["zv"][:, :, 0]; z[:, :HIST] = b["zt"][:, :HIST]
                with torch.autocast("cuda", torch.bfloat16): v, t = m(x, z, torch.full((len(x),), s, device=dev), b["state"], b["action"], tx)
                x = x + (n - s) * v; z = z + (n - s) * t
            y, w = codec.decode(z[:, HIST:]); W.append(w.flatten(1, 2).float().cpu().numpy()); P.append(peak(y)); del y
    gw, gd = b["wrench"].flatten(1, 2).cpu().numpy(), peak(b["deform"]); h = HIST * SUB
    for j, n in enumerate(ids):
        split, k, kind, i, e, row = jobs[n]; f = name(jobs[n])
        np.savez_compressed(f + ".tmp.npz", w=np.stack([u[j] for u in W]), d=np.stack([u[j] for u in P]), gt_w=gw[j, h:], gt_d=gd[j, h:], last_w=gw[j, h - 1], last_d=gd[j, h - 1], kind=kind, season=i, episode=e, row=row, text=b["text"][j], root=D.c.S[i]["root"], force_ok=bool(b["force_ok"][j]))
        os.replace(f + ".tmp.npz", f)
    print(f"{ids[0]}..{ids[-1]}: {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
print("DONE", flush=True); os._exit(0)
