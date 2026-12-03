"""Muon optimizer (Keller Jordan style) + AdamW hybrid for small studies.

Muon orthogonalizes the momentum of 2D parameters via Newton-Schulz; 1D params
(norms) and anything not 2D fall back to AdamW.
"""
from __future__ import annotations

import torch


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    x = x / (x.norm() + eps)
    transposed = False
    if x.size(0) > x.size(1):
        x = x.T
        transposed = True
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 weight_decay: float = 0.0, nesterov: bool = True, ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                                      nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    continue
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(group["momentum"]).add_(g)
                g = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                g = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - lr * group["weight_decay"])
                p.add_(g, alpha=-lr * scale)


class AdamW(torch.optim.AdamW):
    pass


class Hybrid:
    """Muon for 2D weights, AdamW for the rest, with a common interface."""

    def __init__(self, named_params, muon_lr: float = 0.01, adam_lr: float = 2e-5,
                 momentum: float = 0.95, weight_decay: float = 0.0,
                 betas=(0.9, 0.95)):
        muon_p, adam_p = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            (muon_p if p.ndim == 2 else adam_p).append(p)
        self.muon = Muon(muon_p, lr=muon_lr, momentum=momentum, weight_decay=weight_decay)
        self.adam = torch.optim.AdamW(adam_p, lr=adam_lr, betas=betas, weight_decay=weight_decay)
        self.param_groups = self.muon.param_groups + self.adam.param_groups

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.muon.step()
        self.adam.step()

    def set_lr(self, scale: float):
        for g in self.muon.param_groups:
            g["lr"] = g.get("_base_lr", g["lr"]) * scale


class Lion(torch.optim.Optimizer):
    """Lion: sign-based update with a single momentum buffer."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, (b1, b2), wd = g["lr"], g["betas"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                upd = m.mul(b1).add_(p.grad, alpha=1 - b1).sign_()
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(upd, alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
