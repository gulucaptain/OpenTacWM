"""Pieces shared by training and evaluation: VAE, text embeddings, batch encoding, flow-matching schedule."""
import json, os, torch
from layout import *
class VAE:
    """Wan2.2 VAE. dir=None gives a fake encoder (block averages) so the pipeline can be tested without weights."""
    def __init__(self, d, device):
        self.fake = d is None
        if not self.fake:
            from diffusers import AutoencoderKLWan
            self.m = AutoencoderKLWan.from_pretrained(d, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
            self.mu, self.sd = (torch.tensor(getattr(self.m.config, k), device=device).view(1, -1, 1, 1, 1) for k in ("latents_mean", "latents_std"))
    @torch.no_grad()
    def encode(self, u8):                                          # [B,T,H,W,3] uint8 -> [B,48,1+(T-1)/4,H/16,W/16]
        x = u8.permute(0, 4, 1, 2, 3).float() / 127.5 - 1
        if self.fake:
            y = torch.nn.functional.avg_pool3d(x, (1, 16, 16)); return torch.cat([y[:, :, :1], y[:, :, 1:].unflatten(2, (-1, SUB)).mean(3)], 2).repeat(1, 16, 1, 1, 1) * 2
        return torch.cat([(self.m.encode(a[None].bfloat16()).latent_dist.mode().float() - self.mu) / self.sd for a in x])
    @torch.no_grad()
    def decode(self, z):                                           # -> uint8 [B,T,H,W,3]
        assert not self.fake; return torch.cat([((self.m.decode((a[None] * self.sd + self.mu).bfloat16()).sample.float().clamp(-1, 1) + 1) * 127.5).round().byte() for a in z]).permute(0, 2, 3, 4, 1)
class Text:
    """Precomputed UMT5 embeddings (text_embed.py). path=None: empty prompt (zeros)."""
    def __init__(self, path): self.t = torch.load(path, map_location="cpu", weights_only=True) if path else None
    def __call__(self, texts, device, drop=0.):
        out = torch.zeros(len(texts), 512, 4096)
        if self.t is not None:
            for i, s in enumerate(texts):
                e = self.t["" if torch.rand(()) < drop else s]; out[i, :len(e)] = e.float()
        return out.to(device)
def encode_batch(b, vae, codec, dev):
    c = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
    c["zv"] = vae.encode(c["video"]); c["zt"] = codec.encode(c["deform"], c["wrench"]) if codec else None; return c
def shift(u, s=5.): return s * u / (1 + (s - 1) * u)
def load_trainable(m, path, key="model"):
    from shard import local, part
    s = torch.load(path, map_location="cpu", weights_only=True, mmap=True)[key]; own = dict(m.named_parameters())
    assert set(s) == {n for n, p in own.items() if p.requires_grad}, "checkpoint does not match this config"
    with torch.no_grad(): [local(own[n]).copy_(part(v, own[n])) for n, v in s.items()]
def checkpoint(run):
    """RUN/last.pt if it exists (training state or a link to weights), otherwise the newest RUN/weights_N.pt."""
    if os.path.exists(run + "/last.pt"): return run + "/last.pt"
    w = [f for f in os.listdir(run) if f.startswith("weights_") and f.endswith(".pt")]; assert w, f"no last.pt or weights_N.pt in {run}"
    return f"{run}/{max(w, key=lambda f: int(f[8:-3]))}"
def limit_memory(gb):
    """Cap this process on a shared GPU. None: no cap."""
    if gb: torch.cuda.set_per_process_memory_fraction(min(1., gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
def load_cfg(path): c = json.load(open(path)); return c
