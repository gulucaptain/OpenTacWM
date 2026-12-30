"""Sample 240x240 fingertip deformation tiles from the SharpaDex videos, one shard per season.
train: frames weighted toward rarer fingers; val/test: uniform in time, so their metrics describe the real distribution.
usage: extract_tiles.py DATA_ROOT OUT_DIR WORKERS [LIMIT_SEASONS]"""
import collections, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import av, numpy as np, pyarrow as pa, pyarrow.parquet as pq
root, out, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]); S = json.load(open(root + "/splits.json"))
STRIDE = {"train": 180, "val": 30, "test_seen": 60, "test_unseen": 60}; FW = np.tile([1, 1, 2.5, 5, 6.], 2)
KEY = "videos/observation.images.tactile_deform/"
def rd(pat, cols):
    return pa.concat_tables([pq.ParquetFile(f).read(columns=cols, use_threads=False) for f in sorted(glob.glob(pat, recursive=True))])
def one(i):
    s = S[i]; dst = f"{out}/{s['split']}/{i:03d}"
    if os.path.exists(dst + ".npz"): return i, len(np.load(dst + ".npz")["finger"]), ""
    try:
        d = f"{root}/{s['task']}/{s['season']}/lerobot_v3.0"; rng = np.random.default_rng(20261223 + i)
        t = rd(d + "/data/**/*.parquet", ["observation.tactile", "episode_index", "frame_index"])
        Y = np.asarray(t["observation.tactile"].combine_chunks().flatten()).reshape(-1, 10, 6); ep, fi = np.asarray(t["episode_index"]), np.asarray(t["frame_index"]); F = np.linalg.norm(Y[..., :3], axis=2)
        E = {e["episode_index"]: e for e in rd(d + "/meta/episodes/**/*.parquet", ["episode_index"] + [KEY + k for k in ("chunk_index", "file_index", "from_timestamp")]).to_pylist()}
        n = max(1, len(ep) // STRIDE[s["split"]]); w = (0.2 + (F > 1) @ FW) if s["split"] == "train" else np.ones(len(ep))
        pick = np.sort(rng.choice(len(ep), n, False, w / w.sum())); byf = collections.defaultdict(list)
        for r in pick: e = E[ep[r]]; byf[e[KEY + "chunk_index"], e[KEY + "file_index"]].append((round(e[KEY + "from_timestamp"] * 30) + int(fi[r]), r))
        X, fg, W, R = [], [], [], []
        for (a, b), q in byf.items():
            with av.open(f"{d}/{KEY}chunk-{a:03d}/file-{b:03d}.mp4") as v:
                st = v.streams.video[0]; st.thread_count = 1; tb = float(st.time_base); t0 = st.start_time or 0
                for pos, r in sorted(q):
                    v.seek(t0 + int(round(pos / 30 / tb)), stream=st)
                    for f in v.decode(st):
                        k = round((f.pts - t0) * tb * 30)
                        if k >= pos: break
                    assert k == pos, f"frame {k} != {pos}"
                    g = f.to_ndarray(format="rgb24")[:, :, 1].reshape(2, 240, 5, 240).transpose(0, 2, 1, 3).reshape(10, 240, 240); pk = g.max((1, 2))
                    for j in range(10):
                        if pk[j] > 10 or rng.random() < .02: X.append(g[j].copy()); fg.append(j); W.append(Y[r, j]); R.append(r)
        W = np.array(W, np.float32).reshape(-1, 6)
        if "force_label_issue" in s: W[:] = np.nan
        os.makedirs(os.path.dirname(dst), exist_ok=True); np.save(dst + ".npy", np.array(X, np.uint8).reshape(-1, 240, 240)); np.savez(dst + ".npz", finger=np.array(fg), wrench=W, row=np.array(R), season=np.full(len(fg), i))
        return i, len(X), ""
    except Exception as x: return i, 0, f"{type(x).__name__}: {x}"[:200]
if __name__ == "__main__":
    t0 = time.time(); idx = list(range(len(S)))[: int(sys.argv[4]) if len(sys.argv) > 4 else None]; idx.sort(key=lambda i: -S[i]["frames"]); c = collections.Counter(); bad = []
    with ProcessPoolExecutor(workers) as ex:
        for i, n, e in ex.map(one, idx): c[S[i]["split"]] += n; bad += [(S[i]["task"], S[i]["season"], e)] if e else []
    print("tiles", dict(c), "failed", len(bad), bad[:5], f"{time.time()-t0:.0f}s")
