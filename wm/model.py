"""Wan2.2-TI2V-5B turned into an action-conditioned video + touch forward model.

touch = "none"    baseline A: video only
        "mixed"   baseline B: touch tokens that each see all ten fingers; no finger identity, no per-finger action
        "finger"  finger-aligned: one token per finger and step, tied to that finger's identity and joint commands
B and "finger" use the same number of touch tokens (10 per latent step), the same blocks and the same losses.
All variants get the full 65-D action (arms, hands, torso) through per-step AdaLN. Current frame and touch history are clean tokens (t = 0).
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from diffusers import WanTransformer3DModel
from layout import *

class LoRA(nn.Module):
    def __init__(self, base, rank): super().__init__(); self.base = base; self.a = nn.Linear(base.in_features, rank, bias=False); self.b = nn.Linear(rank, base.out_features, bias=False); nn.init.zeros_(self.b.weight); self.k = rank ** -.5
    def forward(self, x): return self.base(x) + self.b(self.a(x)) * self.k
    @property
    def weight(self): return self.base.weight
def add_lora(root, rank):
    for b in root.blocks:
        for m in (b.attn1, b.attn2):
            for n in ("to_q", "to_k", "to_v"): setattr(m, n, LoRA(getattr(m, n), rank))
            m.to_out[0] = LoRA(m.to_out[0], rank)
        b.ffn.net[0].proj = LoRA(b.ffn.net[0].proj, rank); b.ffn.net[2] = LoRA(b.ffn.net[2], rank)

def mlp(i, h, o, zero=False):
    m = nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))
    if zero: nn.init.zeros_(m[2].weight); nn.init.zeros_(m[2].bias)
    return m

class TouchWM(nn.Module):
    def __init__(self, wan: WanTransformer3DModel, stats, touch="mixed", dim_touch=70, hidden=1024):
        super().__init__(); assert touch in ("none", "mixed", "finger"); self.wan, self.touch, self.dt = wan, touch, dim_touch
        d = self.dim = wan.config.num_attention_heads * wan.config.attention_head_dim; self.hd = wan.config.attention_head_dim; self.grad_ckpt = False; self.ckpt_skip = 0      # the first ckpt_skip blocks keep their activations: more memory, less recomputation, same result
        for n in ("state_mean", "state_std", "action_mean", "action_std"): self.register_buffer(n, stats[n].float())
        self.action_in = mlp(ACT * 65 * 2, hidden, 2 * d); self.action_mod = nn.Linear(2 * d, 6 * d); self.action_out = nn.Linear(2 * d, d)
        for m in (self.action_mod, self.action_out): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)      # start from the pretrained video model
        if touch != "none":
            self.slot = nn.Parameter(torch.randn(10, d) * .02); self.kind = nn.Parameter(torch.zeros(2, d)); self.touch_shift = nn.Parameter(torch.zeros(2, d)); s = SUB * dim_touch
            if touch == "finger":
                self.touch_in, self.touch_head = nn.Linear(s, d), nn.Linear(d, s); self.finger_action = mlp(ACT * 5 * 2, hidden, d)
                j = torch.tensor(JOINTS); self.register_buffer("joints", j.clamp_min(0), persistent=False); self.register_buffer("joint_on", (j >= 0).float(), persistent=False); head = self.touch_head
            else:
                # widths stay above the 10*s noisy inputs: a bottleneck here would drop noise the model must predict and handicap this baseline
                self.touch_in, self.touch_out = nn.Linear(10 * s, 10 * 512), nn.Linear(512, d); self.touch_pre = nn.Linear(d, 512); self.touch_head = nn.Linear(5120, 10 * s); head = self.touch_head; assert 5120 >= 10 * s
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
    def new_parameters(self): return [p for n, p in self.named_parameters() if not n.startswith("wan.")]
    def rope(self, pos):
        """Same frequencies as Wan's table, evaluated at any (also negative) positions. pos: [L, 3]"""
        h = 2 * (self.hd // 6); c, s = [], []
        for p, d in zip(pos.double().T, (self.hd - 2 * h, h, h)):
            a = torch.outer(p, 1e4 ** (-torch.arange(0, d, 2, device=pos.device, dtype=torch.float64)[: d // 2] / d)).repeat_interleave(2, 1); c.append(a.cos()); s.append(a.sin())
        return torch.cat(c, 1).float()[None, :, None], torch.cat(s, 1).float()[None, :, None]
    def forward(self, zv, zt, sigma, state, action, text):
        """zv [B,48,1+FUT,h,w] with a clean first step; zt [B,HIST+FUT,SUB,10,D] with clean history, or None; sigma [B]. Returns velocities."""
        B, _, T, h, w = zv.shape; w_ = self.wan; dev = zv.device; gh, gw = h // 2, w // 2; S = HIST + FUT
        st = (state - self.state_mean) / self.state_std; ac = (action - self.action_mean) / self.action_std; rel = (action - state[:, None, None]) / self.action_std
        x = w_.patch_embedding(zv).flatten(2).transpose(1, 2); step = torch.arange(S, device=dev)                      # step index 0..S-1; k = step-(HIST-1)
        vs = (HIST - 1 + torch.arange(T, device=dev)).repeat_interleave(gh * gw); g = torch.meshgrid(torch.arange(T, device=dev), torch.arange(gh, device=dev), torch.arange(gw, device=dev), indexing="ij"); pos = torch.stack([a.flatten() for a in g], 1); at = vs
        if self.touch != "none":
            if self.touch == "finger":
                q = self.touch_in(zt.permute(0, 1, 3, 2, 4).flatten(3)); f = torch.cat([ac, rel], 2)[..., self.joints] * self.joint_on; q = q + self.finger_action(f.permute(0, 1, 3, 2, 4).flatten(3))
            else: q = self.touch_out(self.touch_in(zt.flatten(2)).unflatten(-1, (10, 512)))
            q = q + self.slot + self.kind[(step >= HIST).long()][:, None]; x = torch.cat([x, q.flatten(1, 2).to(x.dtype)], 1); ts = step.repeat_interleave(10); fi = torch.arange(10, device=dev).repeat(S)
            pos = torch.cat([pos, torch.stack([ts - (HIST - 1), 64 + fi // 5, fi % 5], 1)]); at = torch.cat([vs, ts])
        t = (step >= HIST).float()[None] * sigma[:, None] * 1000                                                           # [B,S]: observed steps are clean
        temb, tproj, ctx, _ = w_.condition_embedder(t.flatten(), text, None, timestep_seq_len=S); a = self.action_in(torch.cat([ac.flatten(2), rel.flatten(2)], -1))
        temb = temb.float() + self.action_out(a).float(); tproj = (tproj.float() + self.action_mod(a).float()).unflatten(2, (6, -1)); rot = self.rope(pos); m = tproj[:, at]      # one shared tensor: indexing inside the loop would keep 30 copies (13 GB)
        for i, b in enumerate(w_.blocks):
            x = checkpoint(b, x, ctx, m, rot, use_reentrant=False) if self.grad_ckpt and i >= self.ckpt_skip and torch.is_grad_enabled() else b(x, ctx, m, rot)
        nv = T * gh * gw; sh, sc = (w_.scale_shift_table.float()[None] + temb[:, at][:, :, None]).chunk(2, 2); sh, sc = sh.squeeze(2), sc.squeeze(2)
        v = (w_.norm_out(x[:, :nv].float()) * (1 + sc[:, :nv]) + sh[:, :nv]).type_as(x); v = w_.proj_out(v).view(B, T, gh, gw, 2, 2, -1).permute(0, 6, 1, 2, 4, 3, 5).flatten(5, 6).flatten(3, 4)
        if self.touch == "none": return v.float(), None
        o = (w_.norm_out(x[:, nv:].float()) * (1 + sc[:, nv:] + self.touch_shift[0]) + sh[:, nv:] + self.touch_shift[1]).type_as(x).unflatten(1, (S, 10))
        o = self.touch_head(o).unflatten(-1, (SUB, self.dt)).permute(0, 1, 3, 2, 4) if self.touch == "finger" else self.touch_head(self.touch_pre(o).flatten(2)).unflatten(-1, (SUB, 10, self.dt))
        return v.float(), o.float()

def build(cfg, stats, wan_dir=None, tiny=False):
    """tiny=True: a small random network with the same wiring, for tests without the 20 GB weights."""
    if tiny: wan = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=128, in_channels=48, out_channels=48, text_dim=4096, freq_dim=256, ffn_dim=1024, num_layers=4)
    else: wan = WanTransformer3DModel.from_pretrained(wan_dir, subfolder="transformer", torch_dtype=torch.bfloat16 if cfg["lora"] else torch.float32)
    if cfg["lora"] and not tiny: wan.requires_grad_(False); add_lora(wan, cfg["lora"])
    m = TouchWM(wan, stats, cfg["touch"], cfg["touch_dim"] + 6)
    for p in m.parameters():
        if p.requires_grad: p.data = p.data.float()
    return m
