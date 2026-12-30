"""Cache per-season arrays and single-finger events. usage: build_cache.py DATA_ROOT CACHE_DIR [workers]
CACHE/NNN.npy  float32 [rows, 190] = state 65 | action 65 | wrench 60
CACHE/index.json  seasons, episodes (row start, length, video files and offsets), cleaned instructions
CACHE/events.npz  windows where one finger dominates (season, row, finger 0-9, own-finger contact)"""
import glob, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
ROOT, OUT = sys.argv[1], sys.argv[2]; S = json.load(open(ROOT + "/splits.json")); CAMS = ("head_left", "tactile_deform"); W = 16
GROUP = [[o + j for j in g] for o in (7, 36) for g in (range(0, 5), range(5, 9), range(9, 13), range(13, 17), range(17, 22))]
def rd(pat, cols): return pa.concat_tables([pq.ParquetFile(f).read(columns=cols, use_threads=False) for f in sorted(glob.glob(pat, recursive=True))])
def clean(t):
    """Drop the 'Success:' field: it states the outcome and would bias the model toward success."""
    return " ".join(p.strip() for p in t.split("|") if not re.match(r"\s*success", p, re.I))[:600]
def one(i):
    s = S[i]; d = f"{ROOT}/{s['task']}/{s['season']}/lerobot_v3.0"
    t = rd(d + "/data/**/*.parquet", ["observation.state", "action", "observation.tactile", "episode_index", "frame_index", "task_index"])
    arr = lambda c: np.asarray(t[c].combine_chunks().flatten(), np.float32).reshape(t.num_rows, -1)
    X = np.concatenate([arr("observation.state"), arr("action"), arr("observation.tactile")], 1); assert X.shape[1] == 190 and np.isfinite(X).all()
    ep, fi, ti = (np.asarray(t[c]) for c in ("episode_index", "frame_index", "task_index")); np.save(f"{OUT}/{i:03d}.npy", X)
    text = {r["task_index"]: clean(next(v for v in r.values() if isinstance(v, str))) for r in pq.read_table(d + "/meta/tasks.parquet").to_pandas().reset_index().to_dict("records")}
    keys = [f"videos/observation.images.{c}/{k}" for c in CAMS for k in ("chunk_index", "file_index", "from_timestamp")]
    M = {e["episode_index"]: e for e in rd(d + "/meta/episodes/**/*.parquet", ["episode_index", "length"] + keys).to_pylist()}
    cut = np.r_[0, np.where(np.diff(ep) != 0)[0] + 1, len(ep)]; E, ev = [], []
    for b, e in zip(cut[:-1], cut[1:]):
        m = M[ep[b]]; assert m["length"] == e - b and fi[b] == 0 and (np.diff(fi[b:e]) == 1).all()
        E.append(dict(start=int(b), length=int(e - b), text=text[int(ti[b])], video={c: [m[f"videos/observation.images.{c}/chunk_index"], m[f"videos/observation.images.{c}/file_index"], round(m[f"videos/observation.images.{c}/from_timestamp"] * 30)] for c in CAMS}))
        k = b + np.arange(0, e - b - W + 1, W)
        if not len(k): continue
        ix = k[:, None] + np.arange(W); q = np.degrees(X[ix, 65:130]); F = np.linalg.norm(X[ix, 130:].reshape(len(k), W, 10, 6)[..., :3], axis=-1) > 1
        m10 = np.stack([np.ptp(q[:, :, g], 1).max(1) for g in GROUP], 1)
        for h in (0, 5):
            m5 = m10[:, h:h + 5]; srt = np.sort(m5, 1)[:, ::-1]; w = m5.argmax(1); ok = (srt[:, 0] > 5) & (srt[:, 1] < srt[:, 0] / 3)
            for a in np.where(ok)[0]: ev.append((i, k[a], h + w[a], F[a, :, h + w[a]].any()))
    return dict(id=i, root=d, split=s["split"], task=s["task"], force_ok="force_label_issue" not in s, rows=len(X), episodes=E), np.array(ev, np.int64).reshape(-1, 4)
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 32) as ex: R = list(ex.map(one, range(len(S))))
    ev = np.concatenate([e for _, e in R]); json.dump([r for r, _ in R], open(OUT + "/index.json", "w")); np.savez(OUT + "/events.npz", season=ev[:, 0], row=ev[:, 1], finger=ev[:, 2], contact=ev[:, 3].astype(bool))
    print("seasons", len(R), "rows", sum(r["rows"] for r, _ in R), "episodes", sum(len(r["episodes"]) for r, _ in R), "events per finger L/R", np.bincount(ev[:, 2], minlength=10).tolist(), "texts", len({e["text"] for r, _ in R for e in r["episodes"]}))
