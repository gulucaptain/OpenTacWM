"""Verify the downloaded videos: SHA-256, frame counts and timestamps against the tables, sample decodes.
usage: verify.py DATA_ROOT sha256.json splits.json OUT.json"""
import collections, glob, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import av, pyarrow.parquet as pq
root, sha, splits, out = sys.argv[1:]; sha = json.load(open(sha)); splits = json.load(open(splits))
SIZE = {"head_left": (480, 480), "tactile_deform": (1200, 480)}
def one(s):
    d = f"{s['task']}/{s['season']}/lerobot_v3.0"; bad = []
    for n in ("data", "meta"):
        if not os.path.isdir(f"{root}/{d}/{n}"): bad.append(f"no table {n}")
    try:
        c = ["episode_index", "length"]; keys = {k: f"videos/observation.images.{k}/" for k in SIZE}
        for k in keys: c += [keys[k] + x for x in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
        E = pq.ParquetDataset(sorted(glob.glob(f"{root}/{d}/meta/episodes/**/*.parquet", recursive=True))).read(columns=c).to_pylist()
        if sum(e["length"] for e in E) != s["frames"]: bad.append("episode lengths != frames")
        for k, (w, h) in SIZE.items():
            need = collections.defaultdict(list)
            for e in E: need[e[keys[k] + "chunk_index"], e[keys[k] + "file_index"]].append(e)
            for (a, b), es in need.items():
                p = f"{d}/videos/observation.images.{k}/chunk-{a:03d}/file-{b:03d}.mp4"
                m = hashlib.sha256()
                with open(f"{root}/{p}", "rb") as f:
                    while x := f.read(1 << 22): m.update(x)
                if m.hexdigest() != sha[p]: bad.append("sha " + p)
                with av.open(f"{root}/{p}") as v:
                    st = v.streams.video[0]; st.thread_count = 1; n = sum(1 for q in v.demux(st) if q.pts is not None)
                    if (st.width, st.height) != (w, h) or st.average_rate != 30: bad.append(f"format {p} {st.width}x{st.height}@{st.average_rate}")
                    if n != sum(e["length"] for e in es): bad.append(f"frames {p}: {n} vs {sum(e['length'] for e in es)}")
                    if abs(max(e[keys[k] + "to_timestamp"] for e in es) * 30 - n) > 1: bad.append("timestamps " + p)
                    for frac in (0, .5, .95):
                        v.seek(int(n * frac / 30 / st.time_base), stream=st); next(v.decode(st))
    except Exception as x: bad.append(f"{type(x).__name__}: {x}"[:200])
    return s["task"], s["season"], bad
with ProcessPoolExecutor(12) as ex: res = list(ex.map(one, splits))
bad = [r for r in res if r[2]]; json.dump(bad, open(out, "w"), indent=1); n = len(glob.glob(root + "/**/*.mp4", recursive=True))
print(f"seasons {len(res)}, ok {len(res)-len(bad)}, mp4 files {n} (listed {len(sha)}), problems:", bad[:8])
