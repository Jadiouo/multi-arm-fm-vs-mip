"""HT-Policy: heavy-tailed, heteroscedastic regression policy (exploratory control, narm Tier B / S5).

Reference: Zhou, You, Wan, Dong, Gao, Mao, "Residual Modeling Closes the Regression and Generative Policy Gap in Robot
Learning", arXiv 2610.12231 v2 (Eq. 1, A.4.2, A.4.4; code README of github.com/the-labone/RegressionPolicy/ht_loss).
Reading notes: docs/narm/lit_zhou_ht.md (the notes are the spec; the paper's source files were not read).

Model (same shared CondMLP backbone as BC-MLP, input x = 0, tau = 0):
  mean   f(o) in R^d, d = x_dim = H_p * D           -- the last Linear of the backbone, identical call path to BC-MLP
  scale  sigma(o) > 0, ONE scalar per sample, shared by the whole chunk (A.4.2)
         sigma = softplus(raw(o) + bias) + 1e-3      (README: min_scale 1e-3)
Loss (Eq. 1, README "mean" reduction), nu = nu_c * d with nu_c = 4 fixed (not learned):
  S = |f(o) - a|^2 (per sample),  L = 0.5 (nu + d) log1p(S / (nu sigma^2)) + d log sigma,  batch loss = mean(L) / d.
Inference: the predicted mean, one forward pass, no sampling (A.4.4). noise= raises ValueError (as BC-MLP).

Scale head wiring: the paper's scale head sits on the shared trunk. Here it does too, WITHOUT changing CondMLP: HTNet
re-runs CondMLP's own layers (t_mlp, net[:-1]) to get the last hidden activation h, then mean = net[-1](h) and
raw = Linear(hidden, 1)(h). The mean path computes exactly the same function as CondMLP.forward (HTNet.forward calls it).
Deviations from the paper / from BC-MLP, all deliberate:
  * the scale head is a single Linear on the backbone's last hidden layer (the paper's head architecture for from-scratch
    MLPs is not given); its gradient flows into the trunk (shared trunk), so HT trains the trunk with two objectives;
  * bias init: the head's weight is zero and its bias b is set so that sigma(0) = RMS of the NORMALISED training actions
    (softplus(b) + 1e-3 = rms), imitating the paper's residual-RMS calibration for GR00T (A.4.2). With mean ~ 0 at init
    the residual RMS is the action RMS. Sigma lives in the normalised-action space (minmax or zscore, as BC-MLP's MSE);
  * n_params exceeds BC-MLP's by hidden + 1 (the scale head); init of the backbone is bit-identical to BC-MLP's (same seed);
  * scale head, trunk, mean head: all in the optimizer (AdamW, wd 1e-6) and the EMA of _TorchPolicy, learning rate shared.
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .nets import CondMLP, sinusoidal_embedding
from .policies import POLICIES, _TorchPolicy, _tau

MIN_SCALE = 1e-3


def ht_nll(f, a, sigma, nu_c: float = 4.0):
    """Per-sample HT loss (Eq. 1 without constants). f, a: [B, d]; sigma: [B] (>0). nu = nu_c * d. Returns [B]."""
    d = a.shape[-1]
    nu = nu_c * d
    S = ((f - a) ** 2).sum(-1)
    return 0.5 * (nu + d) * torch.log1p(S / (nu * sigma ** 2)) + d * torch.log(sigma)


class HTNet(nn.Module):
    """CondMLP backbone + scalar scale head on its last hidden layer. forward() == backbone forward (mean only)."""

    def __init__(self, backbone: CondMLP, hidden: int, sigma0: float):
        super().__init__()
        self.backbone = backbone
        self.scale_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.scale_head.weight)
        b = max(sigma0 - MIN_SCALE, 1e-4)
        nn.init.constant_(self.scale_head.bias, math.log(math.expm1(b)))      # softplus^{-1}(b)

    def forward(self, x, obs, tau):
        return self.backbone(x, obs, tau)

    def mean_and_sigma(self, x, obs, tau):
        bb = self.backbone
        te = bb.t_mlp(sinusoidal_embedding(tau, bb.t_dim))
        h = bb.net[:-1](torch.cat([x, obs, te], -1))
        mean = bb.net[-1](h)
        sigma = F.softplus(self.scale_head(h).squeeze(-1)) + MIN_SCALE
        return mean, sigma


class HTPolicy(_TorchPolicy):
    """See module docstring. nu_c: ν = nu_c·d (paper default 4, fixed)."""
    name = "HT-Policy"

    def __init__(self, nu_c=4.0, **kw):
        super().__init__(**kw)
        self.nu_c = nu_c

    def _build_net(self, dataset, A):
        backbone = CondMLP(self.x_dim, dataset.obs_dim, self.hidden, self.depth)      # same RNG draw as BC-MLP
        sigma0 = float(A.pow(2).mean().sqrt())
        self.sigma0 = sigma0
        return HTNet(backbone, self.hidden, sigma0).to(self.device)

    def loss(self, net, a, o):
        z = torch.zeros_like(a)
        mean, sigma = net.mean_and_sigma(z, o, _tau(len(a), 0, a))
        return ht_nll(mean, a, sigma, self.nu_c).mean() / a.shape[-1]

    def _sample_norm(self, net, o, n, noise=None):
        if noise is not None:
            raise ValueError("HT-Policy has no sampling noise")
        z = torch.zeros(len(o), self.x_dim, device=o.device)
        return net(z, o, _tau(len(o), 0, z))

    @torch.no_grad()
    def predict_sigma(self, obs):
        """sigma(o) [B] in NORMALISED action units (diagnostic; not used at inference)."""
        o = torch.tensor(self.on.encode(np.asarray(obs, np.float32)), dtype=torch.float32, device=self.device)
        z = torch.zeros(len(o), self.x_dim, device=o.device)
        return self.ema.mean_and_sigma(z, o, _tau(len(o), 0, z))[1].cpu().numpy()


POLICIES["HT-Policy"] = HTPolicy
