"""Policy interface + BC-MLP, MIP, DDPM(DDIM sampling), Flow matching.

Interface (all methods):
    fit(dataset)                         -- trains on a ChunkDataset
    sample(obs, n_samples=1, noise=None) -> chunk    -- obs [B, obs_dim] (raw units);
        returns raw-unit actions [B, H_p, D] if n_samples == 1 else [B, n, H_p, D]
        noise (V1, default None): initial noise [B, H_p*D] for FlowMatching / Diffusion (requires n_samples == 1);
        BC-MLP and MIP have no sampling noise and raise ValueError if it is given.

Internally: actions are normalised to [-1,1] and flattened to [B, H_p*D]; obs standardised.
All four use the identical CondMLP backbone, so parameter counts are equal.

MIP (Minimum Iterative Policy) follows the official `mip_loss` / `mip_sampler` of
github.com/simchowitzlabpublic/much-ado-about-noising (MIT), file mip/losses.py and mip/samplers.py
(arXiv 2512.01809).
"""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn

from .data import ChunkDataset
from .nets import CondMLP, n_params
from .normalize import ActionNormalizer, ObsNormalizer


class Policy:
    name = "base"

    def fit(self, dataset: ChunkDataset) -> dict:
        raise NotImplementedError

    def sample(self, obs: np.ndarray, n_samples: int = 1, noise=None) -> np.ndarray:
        raise NotImplementedError

    def n_params(self) -> int:
        raise NotImplementedError


class _TorchPolicy(Policy):
    def __init__(self, hidden=256, depth=4, steps=8000, batch=256, lr=1e-3,
                 ema=0.995, seed=0, device="cpu", act_norm="minmax", **kw):
        self.hidden, self.depth, self.steps, self.batch, self.lr = hidden, depth, steps, batch, lr
        self.ema_decay, self.seed, self.device = ema, seed, device
        self.act_norm = act_norm           # N1: 'minmax' (default) or 'zscore' (clip +-3)
        self.zmax = 3.0 if act_norm == "zscore" else 1.0
        self.cfg = kw
        self.net = None

    # ---- hooks -------------------------------------------------------------
    def loss(self, net, a, o) -> torch.Tensor:  # a [B,x_dim] in [-1,1]; o [B,obs_dim]
        raise NotImplementedError

    def _sample_norm(self, net, o, n, noise=None) -> torch.Tensor:  # -> [B*n, x_dim]
        raise NotImplementedError

    def _build_net(self, dataset, A) -> nn.Module:
        """Hook (default = the shared CondMLP). A = normalised training actions [N, x_dim] (for subclasses that
        calibrate extra parameters from the data). Must return a module on self.device."""
        return CondMLP(self.x_dim, dataset.obs_dim, self.hidden, self.depth).to(self.device)

    # ---- shared ------------------------------------------------------------
    def fit(self, dataset: ChunkDataset) -> dict:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.H_p, self.D = dataset.H_p, dataset.D
        self.x_dim = self.H_p * self.D
        self.an = ActionNormalizer.fit(dataset.act, self.act_norm)
        self.on = ObsNormalizer.fit(dataset.obs)
        A = torch.tensor(self.an.encode(dataset.act).reshape(len(dataset), -1), dtype=torch.float32, device=self.device)
        O = torch.tensor(self.on.encode(dataset.obs), dtype=torch.float32, device=self.device)
        self.net = self._build_net(dataset, A)
        ema = copy.deepcopy(self.net).requires_grad_(False)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
        losses = []
        for it in range(self.steps):
            idx = torch.from_numpy(rng.integers(0, len(A), self.batch)).to(self.device)
            l = self.loss(self.net, A[idx], O[idx])
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), self.net.parameters()):
                    pe.mul_(self.ema_decay).add_(p.detach(), alpha=1 - self.ema_decay)
            if it % 200 == 0 or it == self.steps - 1:
                losses.append(float(l.detach()))
        self.ema = ema.eval()
        return {"final_loss": losses[-1], "loss_curve": losses}

    @torch.no_grad()
    def sample(self, obs: np.ndarray, n_samples: int = 1, noise=None) -> np.ndarray:
        obs = np.asarray(obs, np.float32)
        B = len(obs)
        o = torch.tensor(self.on.encode(obs), dtype=torch.float32, device=self.device).repeat_interleave(n_samples, 0)
        if noise is None:
            z = self._sample_norm(self.ema, o, n_samples)
        else:
            if n_samples != 1:
                raise ValueError("fixed initial noise needs n_samples == 1")
            z = self._sample_norm(self.ema, o, n_samples, noise=torch.as_tensor(np.asarray(noise, np.float32), device=self.device))
        z = z.clamp(-self.zmax, self.zmax).cpu().numpy()
        out = self.an.decode(z.reshape(B, n_samples, self.H_p, self.D))
        return out[:, 0] if n_samples == 1 else out

    def n_params(self) -> int:
        return n_params(self.net)


def _tau(B, v, ref):
    return torch.full((B,), float(v), device=ref.device)


class BCMLP(_TorchPolicy):
    """MSE regression obs -> chunk. Same backbone; x input is zeros, tau=0."""
    name = "BC-MLP"

    def loss(self, net, a, o):
        z = torch.zeros_like(a)
        return ((net(z, o, _tau(len(a), 0, a)) - a) ** 2).mean()

    def _sample_norm(self, net, o, n, noise=None):
        if noise is not None:
            raise ValueError("BC-MLP has no sampling noise")
        z = torch.zeros(len(o), self.x_dim, device=o.device)
        return net(z, o, _tau(len(o), 0, z))


class MIP(_TorchPolicy):
    """Minimum Iterative Policy, official simplified form (mip/losses.py::mip_loss).

    train: a_t = a + (1-t*) eps, eps~N(0,I), t* = 0.9
      L = E[ |f(0,o,0) - a|^2 / t*^2  +  |f(a_t,o,t*) - a|^2 / (1-t*)^2 ]
    infer (mip/samplers.py::mip_sampler):  a1 = f(0,o,0);  a = f(a1,o,t*)   (no noise injected)
    """
    name = "MIP"

    def __init__(self, t_star=0.9, **kw):
        super().__init__(**kw)
        self.t_star = t_star

    def loss(self, net, a, o):
        t = self.t_star
        B = len(a)
        a_t = a + (1 - t) * torch.randn_like(a)
        p0 = net(torch.zeros_like(a), o, _tau(B, 0, a))
        p1 = net(a_t, o, _tau(B, t, a))
        l0 = ((p0 - a) / t).pow(2).sum(-1)
        l1 = ((p1 - a) / (1 - t)).pow(2).sum(-1)
        return (l0 + l1).mean() / a.shape[-1]

    def _sample_norm(self, net, o, n, noise=None):
        if noise is not None:
            raise ValueError("MIP has no sampling noise")
        z = torch.zeros(len(o), self.x_dim, device=o.device)
        a1 = net(z, o, _tau(len(o), 0, z))
        return net(a1, o, _tau(len(o), self.t_star, z))


def cosine_schedule(T: int, s: float = 0.008, max_beta: float = 0.999):
    """squaredcos_cap_v2 (Nichol & Dhariwal; diffusers' default for Chi et al. Diffusion Policy)."""
    f = lambda t: np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    t = np.arange(T + 1) / T
    betas = torch.tensor(np.minimum(1 - f(t[1:]) / f(t[:-1]), max_beta), dtype=torch.float32)
    alphas = 1.0 - betas
    return betas, alphas, torch.cumprod(alphas, 0)


def ddpm_schedule(T: int, beta_start=1e-4, beta_end=0.02, kind: str = "cosine"):
    """kind='cosine' (default, squaredcos_cap_v2) or 'linear' (legacy v0, below)."""
    if kind == "cosine":
        return cosine_schedule(T)
    return _linear_schedule(T, beta_start, beta_end)


def _linear_schedule(T: int, beta_start=1e-4, beta_end=0.02):
    """Linear beta schedule of Ho et al. (defined for T=1000), rescaled by 1000/T so that
    abar_T ~ 0 for any T (otherwise x_T is not ~N(0,I) and sampling from N(0,I) is biased)."""
    f = 1000.0 / T
    betas = torch.linspace(beta_start * f, beta_end * f, T).clamp(max=0.999)
    alphas = 1.0 - betas
    return betas, alphas, torch.cumprod(alphas, 0)


def q_sample(x0, k, noise, alpha_bar):
    """Closed-form forward noising: x_k = sqrt(abar_k) x0 + sqrt(1-abar_k) eps."""
    ab = alpha_bar[k][:, None]
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


def to_x0_eps(out, x, ab, param: str):
    """Network output -> (x0_hat, eps_hat) for the three DDPM parameterisations.
    eps: out=eps;  x0: out=x0;  v: out = sqrt(ab) eps - sqrt(1-ab) x0 (Salimans & Ho)."""
    sa, sb = ab.sqrt(), (1 - ab).sqrt()
    if param == "eps":
        return (x - sb * out) / sa, out
    if param == "x0":
        return out, (x - sa * out) / sb
    if param == "v":
        x0 = sa * x - sb * out
        return x0, sb * x + sa * out
    raise ValueError(param)


class DDPMPolicy(_TorchPolicy):
    """DDPM training (T steps, parameterisation param in {eps, v, x0}, plain MSE on the predicted
    quantity), deterministic DDIM sampling (eta=0)."""
    name = "Diffusion"

    def __init__(self, T=100, ddim_steps=20, schedule="cosine", param="eps", **kw):
        super().__init__(**kw)
        self.T, self.ddim_steps, self.param = T, ddim_steps, param
        self.trace = None  # set to [] to record intermediate DDIM states (for visualisation)
        _, _, self.abar = ddpm_schedule(T, kind=schedule)
        self.abar = self.abar.to(self.device)

    def loss(self, net, a, o):
        B = len(a)
        k = torch.randint(0, self.T, (B,), device=a.device)
        eps = torch.randn_like(a)
        xk = q_sample(a, k, eps, self.abar)
        ab = self.abar[k][:, None]
        tgt = {"eps": eps, "x0": a, "v": ab.sqrt() * eps - (1 - ab).sqrt() * a}[self.param]
        return ((net(xk, o, k.float() / self.T) - tgt) ** 2).mean()

    def _sample_norm(self, net, o, n, noise=None):
        B = len(o)
        x = torch.randn(B, self.x_dim, device=o.device) if noise is None else noise.clone()
        ks = torch.linspace(self.T - 1, 0, self.ddim_steps).round().long().unique(sorted=True).flip(0).tolist()
        if self.trace is not None:
            self.trace.append(x.clone())
        for i, k in enumerate(ks):
            ab = self.abar[k]
            ab_prev = self.abar[ks[i + 1]] if i + 1 < len(ks) else torch.tensor(1.0, device=o.device)
            out = net(x, o, torch.full((B,), float(k) / self.T, device=o.device))
            x0, _ = to_x0_eps(out, x, ab, self.param)
            x0 = x0.clamp(-self.zmax, self.zmax)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
            if self.trace is not None:
                self.trace.append(x.clone())
        return x


class FlowMatching(_TorchPolicy):
    """Rectified flow: x_tau=(1-tau) x0 + tau a, x0~N(0,I), target v = a - x0; Euler sampling."""
    name = "FlowMatching"

    def __init__(self, euler_steps=20, **kw):
        super().__init__(**kw)
        self.euler_steps = euler_steps

    def loss(self, net, a, o):
        tau = torch.rand(len(a), device=a.device)
        x0 = torch.randn_like(a)
        xt = (1 - tau)[:, None] * x0 + tau[:, None] * a
        return ((net(xt, o, tau) - (a - x0)) ** 2).mean()

    def _sample_norm(self, net, o, n, noise=None):
        B = len(o)
        x = torch.randn(B, self.x_dim, device=o.device) if noise is None else noise.clone()
        N = self.euler_steps
        for i in range(N):
            x = x + net(x, o, torch.full((B,), i / N, device=o.device)) / N
        return x


POLICIES = {"BC-MLP": BCMLP, "MIP": MIP, "Diffusion": DDPMPolicy, "FlowMatching": FlowMatching}

# HT-Policy (Zhou et al. arXiv 2610.12231; exploratory control) registers itself in POLICIES. Module import at the end of the
# file on purpose (policies_ht imports names from this module): works in either import order.
from . import policies_ht  # noqa: E402,F401
