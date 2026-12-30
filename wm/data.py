"""Random clips from SharpaDex with single-finger oversampling."""
import json
import av, numpy as np, torch
from layout import *

def read_frames(path, pos, gray_tiles):
    """Decode sorted frame positions from one mp4. Repeated positions are allowed."""
    pos = np.asarray(pos); want = np.unique(pos); got = {}
    with av.open(path) as v:
        st = v.streams.video[0]; st.thread_count = 1; tb = float(st.time_base); t0 = st.start_time or 0
        v.seek(t0 + int(round(want[0] / 30 / tb)), stream=st); need = set(want.tolist())
        for f in v.decode(st):
            k = round((f.pts - t0) * tb * 30)
            if k in need:
                a = f.to_ndarray(format="rgb24"); got[k] = a[:, :, 1].reshape(2, 240, 5, 240).transpose(0, 2, 1, 3).reshape(10, 240, 240).copy() if gray_tiles else a
            if k >= want[-1]: break
    if len(got) != len(want): raise IOError(f"{path}: {len(want) - len(got)} frames missing")
    return np.stack([got[k] for k in pos.tolist()])

class Clips:
    """Clip access by (season id, first row). mode='touch' skips the camera, 'full' reads both."""
    def __init__(self, cache, splits):
        self.cache = cache; self.S = {s["id"]: s for s in json.load(open(cache + "/index.json")) if s["split"] in splits}
        E = [(i, e["start"], e["length"], n) for i, s in self.S.items() for n, e in enumerate(s["episodes"]) if e["length"] > SPAN]
        self.E = np.array(E, np.int64); self.starts = np.cumsum(self.E[:, 2] - SPAN); self.mm = {}
        z = np.load(cache + "/events.npz"); k = np.isin(z["season"], list(self.S)); self.ev = {n: z[n][k] for n in ("season", "row", "finger", "contact")}
        self.by_start = {i: np.array([e["start"] for e in s["episodes"]]) for i, s in self.S.items()}
    def rows(self, i):
        if i not in self.mm: self.mm[i] = np.load(f"{self.cache}/{i:03d}.npy", mmap_mode="r")
        return self.mm[i]
    def uniform(self, r):
        k = r.integers(self.starts[-1]); e = np.searchsorted(self.starts, k, "right"); i, b, n, _ = self.E[e]; return int(i), int(b + k - (self.starts[e - 1] if e else 0))
    def finger(self, r):
        """A clip whose predicted part contains a single-finger event; thumb/index/contact events are not favoured over rarer ones."""
        f = r.integers(10); k = np.where((self.ev["finger"] == f) & (self.ev["contact"] | (r.random() < .5)))[0]
        if not len(k): return self.uniform(r)
        k = r.choice(k); i, row = int(self.ev["season"][k]), int(self.ev["row"][k]); e = self.S[i]["episodes"][np.searchsorted(self.by_start[i], row, "right") - 1]
        if e["length"] <= SPAN: return self.uniform(r)
        return i, int(np.clip(row - r.integers(0, SPAN - 16), e["start"], e["start"] + e["length"] - SPAN - 1))
    def get(self, i, row, video=True):
        s = self.S[i]; e = s["episodes"][np.searchsorted(self.by_start[i], row, "right") - 1]; b = e["start"]; X = self.rows(i)
        assert b <= row and row + SPAN < b + e["length"]
        path = lambda c: f"{s['root']}/videos/observation.images.{c}/chunk-{e['video'][c][0]:03d}/file-{e['video'][c][1]:03d}.mp4"
        tr = np.maximum(row + TOUCH_ROWS, b); ar = np.maximum(row + ACTION_ROWS, b)            # before the episode start: repeat its first row
        d = dict(deform=torch.from_numpy(read_frames(path("tactile_deform"), tr.ravel() - b + e["video"]["tactile_deform"][2], True)).unflatten(0, tr.shape),
                 state=torch.from_numpy(X[row, :65].copy()), action=torch.from_numpy(X[ar.ravel(), 65:130].reshape(*ar.shape, 65).copy()),
                 wrench=torch.from_numpy(X[tr.ravel(), 130:].reshape(*tr.shape, 10, 6).copy()), force_ok=torch.tensor(s["force_ok"]), text=e["text"], season=i, row=row)
        if video: d["video"] = torch.from_numpy(read_frames(path("head_left"), row + VIDEO_ROWS - b + e["video"]["head_left"][2], False))
        return d

class TrainStream(torch.utils.data.IterableDataset):
    def __init__(self, cache, finger_ratio=.3, seed=0, rank=0, video=True, splits=("train",)): self.a = (cache, splits); self.p, self.seed, self.rank, self.video = finger_ratio, seed, rank, video
    def __iter__(self):
        w = torch.utils.data.get_worker_info(); r = np.random.default_rng([self.seed, self.rank, w.id if w else 0]); c = Clips(*self.a); bad = 0
        while True:
            i, row = c.finger(r) if r.random() < self.p else c.uniform(r)
            try: yield c.get(i, row, self.video); bad = 0
            except (IOError, av.error.FFmpegError) as x:
                bad += 1; print("skipped clip", i, row, x, flush=True)
                if bad > 20: raise
