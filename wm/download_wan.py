"""Download Wan-AI/Wan2.2-TI2V-5B-Diffusers with SHA-256 checks. usage: download_wan.py DEST"""
import hashlib, json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
R = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"; D = sys.argv[1]; F = [f for f in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{R}/tree/main?recursive=true", timeout=60)) if f["type"] == "file" and f["path"].split("/")[0] not in ("assets", "examples")]
def one(f):
    o = os.path.join(D, f["path"]); os.makedirs(os.path.dirname(o), exist_ok=True)
    if not (os.path.exists(o) and os.path.getsize(o) == f["size"]): subprocess.run(["curl", "-sfL", "--retry", "5", "-C", "-", "-o", o, f"https://huggingface.co/{R}/resolve/main/{f['path']}"], check=True)
    assert os.path.getsize(o) == f["size"], o
    if f.get("lfs"):
        h = hashlib.sha256()
        with open(o, "rb") as s:
            while b := s.read(1 << 24): h.update(b)
        assert h.hexdigest() == f["lfs"]["oid"], "sha " + o
    print("ok", f["path"], f["size"], flush=True); return f["size"]
t = time.time(); n = sum(ThreadPoolExecutor(8).map(one, F)); print(f"DONE {len(F)} files {n/1e9:.1f} GB {time.time()-t:.0f}s")
