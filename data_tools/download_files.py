"""Download the SharpaDex files named in a list (tables.json: data + meta, videos.json: head-left camera + touch deformation).
Resumable; checks sizes; smallest season per task first. usage: download_files.py LIST.json DATA_ROOT [workers] [min free GB]"""
import collections, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
listing, dst = json.load(open(sys.argv[1])), sys.argv[2]; FREE = float(sys.argv[4]) if len(sys.argv) > 4 else 50; os.makedirs(dst, exist_ok=True)
URL = "https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0/resolve/main/"
seasons = collections.defaultdict(list)
for t, files in listing.items():
    for p, s in files: seasons[t, p.split("/")[1]].append((p, s))
rank = collections.defaultdict(list)
for k, v in seasons.items(): rank[k[0]].append((sum(s for _, s in v), k))
order = [k for r in range(max(map(len, rank.values()))) for t in rank for _, k in sorted(rank[t])[r:r + 1]]
jobs = [f for k in order for f in seasons[k]]; bad, done, t0 = [], [0, 0], time.time()
def fetch(j):
    p, s = j; o = os.path.join(dst, p)
    if not (os.path.exists(o) and os.path.getsize(o) == s):
        if shutil.disk_usage(dst).free < FREE * 1e9: bad.append((p, f"stopped: under {FREE:g} GB free")); return
        os.makedirs(os.path.dirname(o), exist_ok=True)
        r = subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "10", "--connect-timeout", "30", "-o", o + ".part", URL + p])
        if r.returncode or os.path.getsize(o + ".part") != s: bad.append((p, f"curl {r.returncode}")); return
        os.replace(o + ".part", o)
    done[0] += 1; done[1] += s
    if done[0] % 100 == 0: print(f"{done[0]}/{len(jobs)} files {done[1]/1e9:.1f} GB {time.time()-t0:.0f}s", flush=True)
with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 8) as ex: list(ex.map(fetch, jobs))
print(f"DONE {done[0]}/{len(jobs)} files {done[1]/1e9:.1f} GB, failed {len(bad)} {bad[:5]}", flush=True)
