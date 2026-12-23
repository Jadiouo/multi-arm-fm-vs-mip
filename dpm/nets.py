"""One shared backbone for every policy: MLP on [x_flat, obs, time-embedding]."""
from __future__ import annotations
import math
import torch
import torch.nn as nn


def sinusoidal_embedding(t: torch.Tensor, dim: int = 64, scale: float = 1000.0) -> torch.Tensor:
    """t: [B] continuous in [0,1] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    ang = (t * scale)[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], -1)


class CondMLP(nn.Module):
    """f(x, obs, tau) -> R^{out}. Same width/depth for BC, MIP, DDPM, FM."""

    def __init__(self, x_dim: int, obs_dim: int, hidden: int = 256, depth: int = 4, t_dim: int = 64):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        layers, d = [], x_dim + obs_dim + t_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, x_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, obs, tau):
        te = self.t_mlp(sinusoidal_embedding(tau, self.t_dim))
        return self.net(torch.cat([x, obs, te], -1))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
