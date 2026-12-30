"""Per-finger touch latent: residual autoencoder feature (0 = no deformation), reduced by PCA, plus a compressed 6-axis wrench."""
import os, sys
import torch
from torch import nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AE_DIR = ROOT + "/tactile_ae"
AE_WEIGHTS = os.environ.get("TACTILE_AE", AE_DIR + "/run1/best.pt")      # fine-tuned autoencoder, see tactile_ae/
def load_ae(path=AE_WEIGHTS):
    sys.path.insert(0, ROOT + "/third_party/sharpawave-deform-encoder")
    from sharpawave_deform_encoder import DeformAutoencoder
    m = DeformAutoencoder(); m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); return m.eval().requires_grad_(False)
class TouchCodec(nn.Module):
    """encode: uint8 tiles [..., 240, 240] + wrench [..., 6] -> [..., D+6]; decode is the inverse. Runs in float32."""
    def __init__(self, stats, dim=None):
        super().__init__(); s = torch.load(stats, map_location="cpu", weights_only=True); d = dim or s["dim"]; self.ae = load_ae(); self.dim = d
        for k, v in dict(h0=s["h0"], basis=s["basis"][:, :d], scale=s["scale"][:d], w_unit=s["w_unit"], w_std=s["w_std"]).items(): self.register_buffer(k, v.float())
    @torch.no_grad()
    def encode(self, tiles, wrench, bs=512):
        x = tiles.flatten(0, -3); on = x.amax((1, 2)) > 0; z = torch.zeros(len(x), self.dim, device=x.device); idx = on.nonzero()[:, 0]
        for j in idx.split(bs):
            with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda): h = self.ae.encode(x[j].float()[:, None])
            z[j] = (h.float().flatten(1) - self.h0) @ self.basis / self.scale
        w = torch.asinh(wrench / self.w_unit) / self.w_std
        return torch.cat([z.view(*tiles.shape[:-2], self.dim), w], -1).float()
    @torch.no_grad()
    def decode(self, z, bs=256):
        h = (z[..., :self.dim].float() * self.scale) @ self.basis.T + self.h0; f = h.flatten(0, -2)[:, :, None, None]
        y = torch.cat([self.ae.decoder(a, torch.ones(len(a), 1, 240, 240, dtype=torch.bool, device=a.device)).clamp(0, 255)[:, 0] for a in f.split(bs)])
        return y.view(*z.shape[:-1], 240, 240), torch.sinh(z[..., self.dim:].float() * self.w_std) * self.w_unit
