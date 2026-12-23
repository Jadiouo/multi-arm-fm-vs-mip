"""Bimodal navigation toy (D=2): single-integrator point robot, circular obstacle between start and goal.

Start ~ (0, small y jitter), goal ~ (6, small y jitter) directly behind the obstacle at (3,0), r=0.8.
Demos go around the left (+y) or right (-y) with probability 1/2, independent of the start state,
so the observation carries no information about the mode at the start.
obs = [pos(2), goal - pos(2)];  action = velocity, |v| <= 1;  dt = 0.1.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .data import Episode

DT = 0.1
OBST = np.array([3.0, 0.0])
R = 0.8
GOAL_TOL = 0.3
MAX_STEPS = 120


def make_obs(pos, goal):
    return np.concatenate([pos, goal - pos], -1).astype(np.float32)


# Start/goal lateral (y) jitter half-widths (start_y, goal_y). "base" = S0 toy. "narrow" = S0.5 symmetric
# variant: both the start y AND the goal y are narrowed, because obs = [pos, goal-pos] and the lateral
# observable is goal_y - start_y; narrowing only start_y would leave a +-0.2 lateral cue from the goal.
VARIANTS = {"base": (0.15, 0.2), "narrow": (0.01, 0.01)}


def sample_starts(n, rng, variant="base"):
    sy, gy = VARIANTS[variant]
    pos = np.stack([rng.uniform(-0.2, 0.2, n), rng.uniform(-sy, sy, n)], -1)
    goal = np.stack([6.0 + rng.uniform(-0.2, 0.2, n), rng.uniform(-gy, gy, n)], -1)
    return pos, goal


def clip_speed(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1.0)


def scripted_demo(pos0, goal, side: int, rng, noise=0.03, margin=0.5, max_steps=MAX_STEPS) -> Episode:
    """side=+1 left (above obstacle), -1 right. Waypoint at (cx, cy + side*(R+margin)) then goal."""
    wp = np.array([OBST[0], OBST[1] + side * (R + margin)])
    pos, phase = pos0.copy(), 0
    O, A = [], []
    for _ in range(max_steps):
        tgt = wp if phase == 0 else goal
        if phase == 0 and np.linalg.norm(wp - pos) < 0.25:
            phase, tgt = 1, goal
        v = clip_speed((tgt - pos) * 3.0)  # P-control, saturates at speed 1
        v = clip_speed(v + noise * rng.standard_normal(2))
        O.append(make_obs(pos, goal))
        A.append(v.astype(np.float32))
        pos = pos + DT * v
        if np.linalg.norm(goal - pos) < GOAL_TOL:
            break
    return Episode(np.asarray(O), np.asarray(A), mode=int(side))


def make_demos(n, seed, p_left=0.5, variant="base") -> list[Episode]:
    rng = np.random.default_rng(seed)
    pos, goal = sample_starts(n, rng, variant)
    sides = np.where(rng.random(n) < p_left, 1, -1)
    return [scripted_demo(pos[i], goal[i], int(sides[i]), rng) for i in range(n)]


def mode_of_trajectory(xy: np.ndarray, cx: float = OBST[0], cy: float = OBST[1]) -> int:
    """+1 if y > cy when the path first crosses x = cx, -1 if below, 0 if it never crosses."""
    x, y = xy[:, 0], xy[:, 1]
    idx = np.where((x[:-1] < cx) & (x[1:] >= cx))[0]
    if len(idx) == 0:
        return 0
    i = idx[0]
    w = (cx - x[i]) / max(x[i + 1] - x[i], 1e-9)
    yc = y[i] + w * (y[i + 1] - y[i])
    return 1 if yc > cy else -1


def mode_switched(xy: np.ndarray, cx=OBST[0], cy=OBST[1], r=R, deadband=0.1) -> bool:
    """True if the lateral side (sign of y-cy, deadband ignored) flips inside |x-cx| < 2r."""
    m = np.abs(xy[:, 0] - cx) < 2 * r
    d = xy[m, 1] - cy
    d = d[np.abs(d) > deadband]
    s = np.sign(d)
    return bool(len(s) > 1 and np.any(s[1:] != s[:-1]))


def jerk(vel: np.ndarray, dt: float = DT) -> float:
    """Mean |d^3 pos/dt^3| from executed velocities (second difference of velocity)."""
    if len(vel) < 3:
        return 0.0
    j = (vel[2:] - 2 * vel[1:-1] + vel[:-2]) / dt ** 2
    return float(np.linalg.norm(j, axis=-1).mean())


def rollout(policy, n_episodes: int, seed: int, H_a: int = 8, max_steps: int = MAX_STEPS, variant="base"):
    """Vectorised receding-horizon closed loop. Returns list of per-episode metric dicts + trajectories."""
    rng = np.random.default_rng(seed)
    if hasattr(policy, "set_seed"):
        policy.set_seed(seed)
    import torch
    torch.manual_seed(seed)
    pos, goal = sample_starts(n_episodes, rng, variant)
    E = n_episodes
    alive = np.ones(E, bool)       # still running
    collided = np.zeros(E, bool)
    success = np.zeros(E, bool)
    traj = [[pos[i].copy()] for i in range(E)]
    vels = [[] for _ in range(E)]
    t = 0
    while t < max_steps and alive.any():
        chunk = policy.sample(make_obs(pos, goal), 1)  # [E, H_p, 2]
        for h in range(H_a):
            if t >= max_steps or not alive.any():
                break
            v = clip_speed(chunk[:, h])
            newpos = np.where(alive[:, None], pos + DT * v, pos)
            for i in np.where(alive)[0]:
                vels[i].append(v[i])
                traj[i].append(newpos[i].copy())
            pos = newpos
            hit = alive & (np.linalg.norm(pos - OBST, axis=-1) < R)
            reach = alive & ~hit & (np.linalg.norm(goal - pos, axis=-1) < GOAL_TOL)
            collided |= hit
            success |= reach
            alive &= ~(hit | reach)
            t += 1
    out = []
    for i in range(E):
        xy = np.asarray(traj[i])
        v = np.asarray(vels[i]) if vels[i] else np.zeros((0, 2))
        out.append(dict(xy=xy, success=bool(success[i]), collision=bool(collided[i]),
                        mode=mode_of_trajectory(xy), switched=mode_switched(xy), jerk=jerk(v)))
    return out


def summarize(eps: list[dict], demo_left_frac: float) -> dict:
    n = len(eps)
    modes = np.array([e["mode"] for e in eps])
    defined = modes != 0
    left = float((modes[defined] == 1).mean()) if defined.any() else float("nan")
    tv = abs(left - demo_left_frac) if defined.any() else float("nan")  # TV of 2-point distributions
    return dict(success=np.mean([e["success"] for e in eps]),
                collision=np.mean([e["collision"] for e in eps]),
                mode_tv=tv, left_frac=left, frac_mode_defined=float(defined.mean()),
                switch=np.mean([e["switched"] for e in eps]),
                jerk=np.mean([e["jerk"] for e in eps]))


PROBE_OBS = np.array([[0.0, 0.0, 6.0, 0.0]], np.float32)  # exactly symmetric start (pos=(0,0), goal=(6,0))


PROBE_THRESH = 0.3  # frozen S0.5: middle <=> |chunk-end lateral displacement| <= 0.3 (obstacle radius 0.8)


def probe_lateral(policy, n: int = 1000) -> np.ndarray:
    """Net lateral (y) displacement over the H_p-step chunk, for n open-loop samples at the exactly
    symmetric start obs (pos=(0,0), goal=(6,0)). Speed-clipped like the executed actions."""
    ch = policy.sample(PROBE_OBS, n)[0]              # [n, H_p, 2]
    return clip_speed(ch)[:, :, 1].sum(1) * DT


def probe_fracs(lat: np.ndarray, thresh: float = PROBE_THRESH) -> dict:
    return dict(probe_left=float((lat > thresh).mean()), probe_right=float((lat < -thresh).mean()),
                probe_mid=float((np.abs(lat) <= thresh).mean()))


def bootstrap_ci(x, stat=np.mean, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of stat(x) over resampled samples."""
    x = np.asarray(x); rng = np.random.default_rng(seed)
    b = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    return float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))


def axis_start_probe(policy, n: int = 300, thresh: float = PROBE_THRESH) -> dict:
    """Open-loop multimodality probe at the symmetric start (see probe_lateral / probe_fracs)."""
    return probe_fracs(probe_lateral(policy, n), thresh)
