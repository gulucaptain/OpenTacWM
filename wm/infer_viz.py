"""Generate held-out clips with a checkpoint for viewing. Clips are drawn with a fixed seed, half uniform and half around single-finger events.
usage: infer_viz.py RUN_DIR OUT N --wan DIR --text F [--split val] [--sample-steps 30] [--mem-gb G]
Writes OUT/clip_XX.mp4 (recording | real actions | hold | swapped actions), OUT/clip_XX.npz (touch and force) and OUT/metrics.json."""
import argparse, json, os, time
import av, numpy as np, torch
from common import *; from data import Clips; from model import build; from tactile import TouchCodec
a = argparse.ArgumentParser(); a.add_argument("run"); a.add_argument("out"); a.add_argument("n", type=int); a.add_argument("--wan"); a.add_argument("--text"); a.add_argument("--split", default="val"); a.add_argument("--cache", default="../cache"); a.add_argument("--stats", default="stats.pt"); a.add_argument("--sample-steps", type=int, default=30); a.add_argument("--batch", type=int, default=4); a.add_argument("--mem-gb", type=float); a.add_argument("--part", type=int, help="run only this batch index; same clips and seeds as a full run"); a = a.parse_args(); dev = "cuda"; os.makedirs(a.out, exist_ok=True)
limit_memory(a.mem_gb)
cfg = json.load(open(a.run + "/config.json")); m = build(cfg, torch.load(a.stats, weights_only=True), a.wan); m.wan.to(torch.bfloat16); load_trainable(m, checkpoint(a.run)); m = m.to(dev).eval()
vae, text, codec = VAE(a.wan, dev), Text(a.text), TouchCodec(a.stats, cfg["touch_dim"]).to(dev); touch = cfg["touch"] != "none"
C = Clips(a.cache, (a.split,)); r = np.random.default_rng(7); pick = [(C.finger if k % 2 else C.uniform)(r) for k in range(a.n)]
@torch.no_grad()
def rollout(b, action, seed):
    g = torch.Generator(dev).manual_seed(seed); x = torch.randn(b["zv"].shape, generator=g, device=dev); z = torch.randn(b["zt"].shape, generator=g, device=dev) if touch else None; S = shift(torch.linspace(1, 0, a.sample_steps + 1), cfg["shift"]).tolist(); tx = text(b["text"], dev)
    for s, n in zip(S[:-1], S[1:]):
        x[:, :, 0] = b["zv"][:, :, 0]
        if touch: z[:, :HIST] = b["zt"][:, :HIST]
        with torch.autocast("cuda", torch.bfloat16): v, t = m(x, z, torch.full((len(x),), s, device=dev), b["state"], action, tx)
        x = x + (n - s) * v; z = z + (n - s) * t if touch else None
    x[:, :, 0] = b["zv"][:, :, 0]; return vae.decode(x), codec.decode(z[:, HIST:]) if touch else None
def write(path, frames):
    with av.open(path, "w") as f:
        s = f.add_stream("libx264", rate=15); s.height, s.width = frames.shape[1:3]; s.pix_fmt = "yuv420p"; s.options = {"crf": "18"}
        for x in frames: f.mux(s.encode(av.VideoFrame.from_ndarray(x, format="rgb24")))
        f.mux(s.encode())
def psnr(p, q, mask=None):
    d = (p.float() - q.float()).pow(2).mean(-1); d = d.mean() if mask is None else d[mask].mean(); return float(-10 * torch.log10(d.clamp_min(1e-3) / 255 ** 2))
R = []
for lo in range(0, a.n, a.batch) if a.part is None else [a.part * a.batch]:
    t0 = time.time(); ids = list(range(lo, min(lo + a.batch, a.n))); raw = [C.get(*pick[k]) for k in ids]; other = [C.get(*pick[(k + 1) % a.n], video=False) for k in ids]
    b = encode_batch(torch.utils.data.default_collate(raw), vae, codec, dev); act = b["action"]; o = torch.stack([q["action"] for q in other]).to(dev); h = act[:, HIST - 1:HIST, -1:]
    A = dict(real=act, hold=act.clone(), swap=act.clone()); A["hold"][:, HIST:] = h; A["swap"][:, HIST:] = h + o[:, HIST:] - o[:, HIST - 1:HIST, -1:]
    P = {k: rollout(b, v, lo) for k, v in A.items()}; rec = vae.decode(b["zv"]); tr = codec.decode(b["zt"][:, HIST:])
    for j, k in enumerate(ids):
        V = b["video"][j]; mv = (V.float() - V[:1].float()).abs().amax(-1) > 25; mv[0] = False; Y, W = b["deform"][j, HIST:], b["wrench"][j, HIST:]
        last = (b["deform"][j, HIST - 1, -1:].expand(FUT, SUB, -1, -1, -1), b["wrench"][j, HIST - 1, -1:].expand(FUT, SUB, -1, -1)); c = Y.amax((-1, -2)) > 10; ch = c.flatten(0, 1).any(0) & ~c.flatten(0, 1).all(0)
        vid = {n: p[0][j] for n, p in P.items()} | dict(recon=rec[j], copy_last=V[:1].expand_as(V)); tac = ({n: (p[1][0][j], p[1][1][j]) for n, p in P.items()} if touch else {}) | dict(recon=(tr[0][j], tr[1][j]), copy_last=last)
        e = dict(clip=k, kind="finger" if k % 2 else "uniform", season=raw[j]["season"], row=raw[j]["row"], text=raw[j]["text"], force_ok=bool(raw[j]["force_ok"]), moving=float(mv[1:].float().mean()), changing=int(ch.sum()), video={}, touch={})
        for n, v in vid.items(): e["video"][n] = dict(psnr=psnr(v[1:], V[1:]), psnr_moving=psnr(v, V, mv) if mv.any() else None)
        for n, (y, w) in tac.items():
            y = y.float(); p = y.amax((-1, -2)) > 10; u = p | c; cc = ch.expand_as(c); f = lambda q: q[..., :3].norm(dim=-1)
            e["touch"][n] = dict(tp=int((p & c).sum()), fp=int((p & ~c).sum()), fn=int((~p & c).sum()), ctp=int((p & c & cc).sum()), cfp=int((p & ~c & cc).sum()), cfn=int((~p & c & cc).sum()), deform_sum=float((y - Y.float()).abs().mean((-1, -2))[u].sum()), force_sum=float((f(w) - f(W)).abs()[u].sum()), count=int(u.sum()))
        R.append(e); write(f"{a.out}/clip_{k:02d}.mp4", torch.cat([V] + [vid[n] for n in A], 2).cpu().numpy())
        S = lambda y: torch.nn.functional.avg_pool2d(y.float().flatten(0, 1), 3).round().byte().cpu().numpy(); D = dict(gt_y=S(Y), gt_w=W.flatten(0, 1).cpu().numpy(), hist_w=b["wrench"][j, :HIST].flatten(0, 1).cpu().numpy())
        for n, (y, w) in tac.items(): D[n + "_y"], D[n + "_w"] = S(y), w.flatten(0, 1).float().cpu().numpy()
        np.savez_compressed(f"{a.out}/clip_{k:02d}.npz", **D)
    json.dump(R, open(a.out + ("/metrics.json" if a.part is None else f"/metrics_{a.part}.json"), "w"), indent=1); print(ids, round(time.time() - t0, 1), "s", round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), "GB", flush=True)
g = lambda n, k: sum(e["touch"][n][k] for e in R); f1 = lambda t, p, n: round(2 * t / max(1, 2 * t + p + n), 3)
for n in R[0]["video"]: print("video", n, {k: round(float(np.mean([e["video"][n][k] for e in R if e["video"][n][k] is not None])), 2) for k in ("psnr", "psnr_moving")})
for n in R[0]["touch"]:
    ok = [e for e in R if e["force_ok"]]; print("touch", n, dict(contact_f1=f1(g(n, "tp"), g(n, "fp"), g(n, "fn")), contact_f1_changing=f1(g(n, "ctp"), g(n, "cfp"), g(n, "cfn")), deform_mae=round(g(n, "deform_sum") / max(1, g(n, "count")), 3), force_mae_N=round(sum(e["touch"][n]["force_sum"] for e in ok) / max(1, sum(e["touch"][n]["count"] for e in ok)), 3)))
print("DONE", flush=True); os._exit(0)
