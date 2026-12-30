"""AdamW with bfloat16 moments: 4 bytes of state per parameter instead of 8 (saves ~20 GB on a 5B model).
Parameters and gradients stay float32. Safe only for moderate betas: bfloat16 drops relative updates below ~0.4%, so beta2 must be <= 0.98."""
import torch
from shard import local, full, part
class AdamWLean(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(.9, .95), eps=1e-8, weight_decay=.01): assert betas[1] <= .98; super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]; g["t"] = g.get("t", 0) + 1; c1, c2 = 1 - b1 ** g["t"], 1 - b2 ** g["t"]
            for p in g["params"]:
                if p.grad is None: continue
                s = self.state[p]; p, d = local(p), local(p.grad)
                if not s: s["m"], s["v"] = torch.zeros_like(p, dtype=torch.bfloat16), torch.zeros_like(p, dtype=torch.bfloat16)          # v holds the RMS (sqrt), which keeps tiny gradients in range
                m = s["m"].float().lerp_(d, 1 - b1); v = s["v"].float().square_().mul_(b2).addcmul_(d, d, value=1 - b2)
                s["m"].copy_(m); s["v"].copy_(v.sqrt()); p.mul_(1 - g["lr"] * g["weight_decay"]).addcdiv_(m, (v / c2).sqrt_().add_(g["eps"]), value=-g["lr"] / c1)
    def load_state_dict(self, sd):
        """The stock loader casts state to the parameter dtype (float32), doubling its memory; keep bfloat16."""
        ps = [p for g in self.param_groups for p in g["params"]]; ids = [i for g in sd["param_groups"] for i in g["params"]]; assert len(ps) == len(ids)
        for g, h in zip(self.param_groups, sd["param_groups"]): g.update({k: v for k, v in h.items() if k != "params"})
        for p, i in zip(ps, ids):
            if i in sd["state"]: self.state[p] = {k: part(v, p).to(local(p).device, torch.bfloat16, copy=True) for k, v in sd["state"][i].items()}
    def full_state_dict(self, keep):
        """Same layout as state_dict() of a 1-GPU run. Collective; only ranks with keep=True hold the result."""
        i, st, gs = 0, {}, []
        for g in self.param_groups:
            gs.append({k: v for k, v in g.items() if k != "params"} | dict(params=list(range(i, i + len(g["params"])))))
            for p in g["params"]:
                if self.state[p]:
                    x = {k: full(v, p) for k, v in self.state[p].items()}
                    if keep: st[i] = {k: v.cpu() for k, v in x.items()}
                i += 1
        return dict(state=st, param_groups=gs)
