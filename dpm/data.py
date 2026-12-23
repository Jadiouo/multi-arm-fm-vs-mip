"""Chunked dataset: (obs_t, action chunk a_{t:t+H_p}) pairs built from episodes."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Episode:
    obs: np.ndarray   # [T, obs_dim]
    act: np.ndarray   # [T, D]
    mode: int = 0     # ground-truth mode label (+1 left / -1 right), 0 unknown


@dataclass
class ChunkDataset:
    obs: np.ndarray   # [N, obs_dim]
    act: np.ndarray   # [N, H_p, D]

    def __len__(self):
        return len(self.obs)

    @property
    def obs_dim(self):
        return self.obs.shape[-1]

    @property
    def H_p(self):
        return self.act.shape[1]

    @property
    def D(self):
        return self.act.shape[2]


def make_chunk_dataset(episodes: list[Episode], H_p: int = 16) -> ChunkDataset:
    """Every step t gives one sample; the chunk is padded with the last action past the end."""
    O, A = [], []
    for ep in episodes:
        T = len(ep.act)
        pad = np.concatenate([ep.act, np.repeat(ep.act[-1:], H_p, 0)], 0)
        for t in range(T):
            O.append(ep.obs[t])
            A.append(pad[t:t + H_p])
    return ChunkDataset(np.asarray(O, np.float32), np.asarray(A, np.float32))


def episode_sides(episodes: list[Episode]) -> np.ndarray:
    """Side (+1/-1, sign of Episode.mode) of the episode each chunk sample belongs to; same order as make_chunk_dataset."""
    return np.concatenate([np.full(len(ep.act), np.sign(ep.mode), np.float32) for ep in episodes])
