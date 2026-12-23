"""Action -> [-1,1] (min/max) and observation standardisation. Both invertible."""
from __future__ import annotations
import numpy as np


class ActionNormalizer:
    """kind='minmax' (default): per-dim min/max -> [-1,1].
    kind='zscore' (N1, default off): z = clip((a - mu) / sigma, -3, 3) with per-dim mu/sigma over all chunk steps;
    decode is z*sigma + mu (the clip is not invertible, so decode(encode(a)) == a only inside +-3 sigma).
    `zmax` is the bound of the normalised range (1 for minmax, 3 for zscore); policies clamp their samples to it."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, kind: str = "minmax", zmax: float = 1.0):
        self.lo = np.asarray(lo, dtype=np.float32)
        self.hi = np.asarray(hi, dtype=np.float32)
        self.kind, self.zmax = kind, float(zmax)
        self.scale = np.maximum(self.hi - self.lo, 1e-6) / 2.0
        self.mid = (self.hi + self.lo) / 2.0

    @classmethod
    def fit(cls, act: np.ndarray, kind: str = "minmax") -> "ActionNormalizer":
        a = act.reshape(-1, act.shape[-1])
        if kind == "minmax":
            return cls(a.min(0), a.max(0))
        if kind == "zscore":
            n = cls(a.min(0), a.max(0), kind="zscore", zmax=3.0)
            n.mid = a.mean(0).astype(np.float32)
            n.scale = np.maximum(a.std(0), 1e-6).astype(np.float32)
            return n
        raise ValueError(kind)

    def encode(self, a):
        z = (a - self.mid) / self.scale
        return np.clip(z, -self.zmax, self.zmax) if self.kind == "zscore" else z

    def decode(self, z):
        return z * self.scale + self.mid


class ObsNormalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)

    @classmethod
    def fit(cls, obs: np.ndarray) -> "ObsNormalizer":
        return cls(obs.mean(0), obs.std(0))

    def encode(self, o):
        return (o - self.mean) / self.std

    def decode(self, z):
        return z * self.std + self.mean
