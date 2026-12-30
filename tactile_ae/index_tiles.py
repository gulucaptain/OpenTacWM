"""Peak, finger and count of every training tile, computed in parallel."""
import glob, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
def one(f):
    g = np.load(f)["finger"]
    return (np.load(f[:-1] + "y", mmap_mode="r").max((1, 2)) if len(g) else np.zeros(0, np.uint8)), g.astype(np.int64)
if __name__ == "__main__":
    fs = sorted(glob.glob("tiles/train/*.npz"))
    with ProcessPoolExecutor(min(48, os.cpu_count())) as ex: R = list(ex.map(one, fs))
    np.savez("tiles/train_index.npz", peak=np.concatenate([p for p, _ in R]), finger=np.concatenate([g for _, g in R]), count=np.array([len(g) for _, g in R])); print("indexed", sum(len(g) for _, g in R))
