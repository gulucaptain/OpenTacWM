"""Wiring tests on a tiny random network. Run before any real training."""
import torch, itertools
from model import *
torch.manual_seed(0); dev = "cuda"; stats = dict(state_mean=torch.zeros(65), state_std=torch.ones(65), action_mean=torch.zeros(65), action_std=torch.ones(65))
def inputs(B=2, h=8): return dict(zv=torch.randn(B, 48, 13, h, h, device=dev), zt=torch.randn(B, 16, 4, 10, 70, device=dev), sigma=torch.tensor([.3, .9], device=dev), state=torch.randn(B, 65, device=dev), action=torch.randn(B, 16, 12, 65, device=dev), text=torch.randn(B, 512, 4096, device=dev))
def wake(m):                                                       # zero-initialised heads hide wiring errors, so randomise them
    for p in m.parameters():
        if p.abs().sum() == 0: torch.nn.init.normal_(p, std=.02)
I = inputs()
# 1. same RoPE as Wan, 2. identical to the stock Wan forward when new parts are at their zero init
m = build(dict(touch="none", lora=0, touch_dim=64), stats, tiny=True).to(dev); p = torch.stack([a.flatten() for a in torch.meshgrid(*(torch.arange(n, device=dev) for n in (13, 4, 4)), indexing="ij")], 1)
for a, b in zip(m.rope(p), m.wan.rope(I["zv"])): assert (a - b.float()).abs().max() < 1e-5
ts = torch.where(p[:, 0][None] > 0, I["sigma"][:, None] * 1000, 0.); ref = m.wan(I["zv"], ts, I["text"], return_dict=False)[0]; out = m(**I)[0]; assert (ref - out).abs().max() < 1e-3 * ref.abs().max(); print("matches stock Wan:", float((ref - out).abs().max()))
for touch in ("none", "mixed", "finger"):
    m = build(dict(touch=touch, lora=0, touch_dim=64), stats, tiny=True).to(dev); wake(m); print(touch, "new params %.1fM" % (sum(p.numel() for p in m.new_parameters()) / 1e6))
    v, t = m(**I); assert v.shape == I["zv"].shape and (t is None or t.shape == I["zt"].shape)
    ((v ** 2).mean() + (0 if t is None else (t ** 2).mean())).backward(); miss = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]; print("  params without gradient:", miss)
    with torch.no_grad():
        J = dict(I, action=I["action"].clone()); J["action"][..., 58:] += 1; assert (m(**J)[0] - v).abs().max() > 1e-4, "torso ignored"
        m.grad_ckpt = True; assert torch.allclose(m(**I)[0], v, atol=1e-4)
    if touch == "finger":                                          # direct path: only the commanded finger's input token changes
        with torch.no_grad():
            a = torch.randn(1, 16, 12, 65, device=dev); b = a.clone(); b[..., 12:16] += 1                                     # left index joints
            f = lambda z: m.finger_action(torch.cat([z, z], 2)[..., m.joints].mul(m.joint_on).permute(0, 1, 3, 2, 4).flatten(3)); d = (f(a) - f(b)).abs().sum((0, 1, 3)); assert (d > 1e-6).nonzero().flatten().tolist() == [1]; print("  finger path isolated to left index")
# 3. LoRA starts as identity
w = build(dict(touch="none", lora=0, touch_dim=64), stats, tiny=True).to(dev); r = w(**I)[0]; add_lora(w.wan, 8); w.to(dev); assert torch.allclose(w(**I)[0], r, atol=1e-5); print("LoRA identity ok; ALL PASSED")
