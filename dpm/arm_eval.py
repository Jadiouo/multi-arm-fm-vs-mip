"""S1-a arm evaluation: closed-loop receding-horizon rollout and the open-loop mode probe.
Definitions are frozen in docs/ANALYSIS_PLAN.md section 4.2 (and 10.4 for the calibration knobs)."""
from __future__ import annotations
import time
import numpy as np

from . import arm
from .arm import ArmEnv

H_P, H_A = 16, 8
PROBE_GOAL = (0.9, 0.0)
PROBE_LIMIT = 60          # probe step cap, independent of the calibrated episode length T
PROBE_N = 1000


def set_config(bar_half: float = 0.08, T: int = 60) -> dict:
    """Calibration knobs (ANALYSIS_PLAN 10.4): bar half-length and episode length (T_REF = T - 10)."""
    arm.BAR_HALF = float(bar_half)
    arm.T_STEPS = int(T)
    arm.T_REF = int(T) - 10
    return dict(bar_half=float(bar_half), T=int(T))


def segment_hits_bar(p0: np.ndarray, p1: np.ndarray, k: int = 8) -> bool:
    """ee path segment p0->p1 touches the bar (k interpolation points + endpoint)."""
    t = np.linspace(0, 1, k + 1)[1:, None]
    pts = p0[None] + t * (p1 - p0)[None]
    return bool((arm.bar_dist(pts) < 0).any())


def rollout(policy, n_links: int, goals: np.ndarray, T: int | None = None, q0s=None, detail: bool = False,
            episode_log: bool = False, exec_h: int | None = None, temporal_ens: float | None = None,
            fixed_noise_seed: int | None = None) -> dict:
    """Receding horizon closed loop (H_p=16 sampled, first H_a=8 executed). Per episode, ends at first of
    success (ee within GOAL_TOL of goal after any step), collision (ee path touches bar), timeout (T steps).

    episode_log (RC1, default off; the returned scalars are identical either way): out["ep_log"] = dict of per-episode
    arrays, observation only, nothing feeds back into the rollout:
      start_xy [E,2]   ee at reset;  goal [E,2];  success [E] bool
      cross_y [E]      y (linear interpolation) where ee x first reaches BAR_X, NaN if it never does
      fail_type [E]    0 success, 1 collision, 2 timeout, 3 timeout with a joint at its limit at some step
                       (|q_i| >= JLIM - 0.01; the env has no separate termination for joint limits, so this
                       is the only joint-limit signal arm_eval can distinguish)
      jlim_hit [E]     bool, any joint at its limit at any step (also set for collision / success episodes)
      chunk_y [E,K]    ee y at the start of each of the K = ceil(T / H_A) policy calls, NaN once the episode ended
      n_switch [E]     number of side changes, see `count_side_switches`
      oracle_side [E]  only if the policy is a `SideOracle` wrapper: the side (+1/-1) given to each episode

    M-section switches (all default None = off; with all off the code path is the original one):
      exec_h N (V2)          steps executed between re-plans, 1..H_P. Default H_A = 8. chunk_y then has ceil(T/N) columns.
      temporal_ens k (V3)    ACT-style temporal ensembling: re-plan EVERY step; the action at step t is the weighted mean of
                             all still-valid predictions (made at steps t-H_P+1..t, prediction made at step j contributes its
                             entry t-j) with w_i = exp(-k i), i = 0 the OLDEST prediction, normalised to sum 1. Ensembling is
                             on raw (denormalised) actions, before the env's clip. Cost: T policy calls instead of T/H_A.
                             Mutually exclusive with exec_h. chunk_y has T columns (one per step), so n_switch counts side
                             changes at per-step resolution.
      fixed_noise_seed s (V1) one initial-noise vector per episode, N(0,I) of size H_P*D, drawn once from
                             default_rng(s) and reused for EVERY chunk of that episode (FM / DDPM only, passed to
                             policy.sample(noise=...); BC/MIP raise ValueError)."""
    T = arm.T_STEPS if T is None else T
    if temporal_ens is not None and exec_h is not None:
        raise ValueError("exec_h and temporal_ens are mutually exclusive")
    H_exec = H_A if exec_h is None else int(exec_h)
    if not 1 <= H_exec <= H_P:
        raise ValueError(f"exec_h must be in 1..{H_P}")
    if temporal_ens is not None:
        H_exec = 1
    E = len(goals)
    noise = None
    if fixed_noise_seed is not None:
        noise = np.random.default_rng(fixed_noise_seed).standard_normal((E, policy.x_dim)).astype(np.float32)
    kw = {} if noise is None else dict(noise=noise)
    buf = []
    envs = [ArmEnv(n_links) for _ in range(E)]
    obs = np.stack([e.reset(g, None if q0s is None else q0s[i]) for i, (e, g) in enumerate(zip(envs, goals))])
    alive = np.ones(E, bool)
    success = np.zeros(E, bool)
    collided = np.zeros(E, bool)
    if episode_log:
        start_xy = np.stack([e.ee() for e in envs])
        cross_y = np.full(E, np.nan)
        jlim_hit = np.zeros(E, bool)
        K = -(-T // H_exec)
        chunk_y = np.full((E, K), np.nan)
    t = 0
    t_pol = t_mj = 0.0
    t_all = time.perf_counter()
    while t < T and alive.any():
        if episode_log:
            for i in np.where(alive)[0]:
                chunk_y[i, t // H_exec] = envs[i].ee()[1]
        t0 = time.perf_counter()
        chunk = policy.sample(obs, 1, **kw)                # [E, H_p, n]: ONE batched call for all E episodes
        if temporal_ens is not None:
            buf = (buf + [chunk])[-H_P:]                   # oldest first; buf[i] was predicted (len-1-i) steps ago
            m = len(buf)
            w = np.exp(-temporal_ens * np.arange(m))
            w = w / w.sum()
            chunk = sum(w[i] * buf[i][:, m - 1 - i] for i in range(m))[:, None, :]      # [E, 1, D]
        t_pol += time.perf_counter() - t0
        for h in range(H_exec):
            if t >= T or not alive.any():
                break
            for i in np.where(alive)[0]:
                p0 = envs[i].ee()
                t0 = time.perf_counter()
                obs[i] = envs[i].step(chunk[i, h])
                t_mj += time.perf_counter() - t0
                p1 = envs[i].ee()
                if episode_log:
                    if np.isnan(cross_y[i]) and p1[0] >= arm.BAR_X:
                        w = (arm.BAR_X - p0[0]) / max(p1[0] - p0[0], 1e-12)
                        cross_y[i] = p0[1] + w * (p1[1] - p0[1])
                    if np.abs(envs[i].q).max() >= arm.JLIM - 0.01:
                        jlim_hit[i] = True
                if segment_hits_bar(p0, p1):
                    collided[i] = True; alive[i] = False
                elif np.linalg.norm(p1 - goals[i]) < arm.GOAL_TOL:
                    success[i] = True; alive[i] = False
            t += 1
    out = dict(success=float(success.mean()), collision=float(collided.mean()),
               timeout=float((~success & ~collided).mean()),
               t_eval_policy=t_pol, t_eval_mujoco=t_mj, t_eval_total=time.perf_counter() - t_all)
    if detail:                                             # D2 only (default off): per-episode success flags
        out["success_each"] = [int(x) for x in success]
    if episode_log:
        ft = np.where(success, 0, np.where(collided, 1, np.where(jlim_hit, 3, 2)))
        out["ep_log"] = dict(start_xy=start_xy, goal=np.asarray(goals, float), success=success, cross_y=cross_y,
                             fail_type=ft.astype(np.int8), jlim_hit=jlim_hit, chunk_y=chunk_y,
                             n_switch=count_side_switches(chunk_y))
        if hasattr(policy, "sides"):
            out["ep_log"]["oracle_side"] = np.asarray(policy.sides, np.int8)
    return out


def count_side_switches(chunk_y: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RC1 "side switches" per episode. chunk_y [E,K] = ee y at the start of each chunk (NaN after the episode ended).
    Side of a chunk = sign(ee_y) at its start. Chunks with |y| < eps (e.g. every t=0 chunk, the start is at y=0) or NaN
    have no side and are skipped; the count is the number of sign changes between consecutive chunks that have a side
    (a chunk with no side does not reset the previous side). Proxy for 'the policy changed which way round the bar it
    heads for'; it uses the realised ee position, not the plan inside the chunk (inference)."""
    y = np.asarray(chunk_y, float)
    out = np.zeros(len(y), np.int64)
    for i, row in enumerate(y):
        s = np.sign(row[np.isfinite(row) & (np.abs(row) >= eps)])
        out[i] = int((s[1:] != s[:-1]).sum())
    return out


def probe_cross_y(env: ArmEnv, chunk: np.ndarray, goal=PROBE_GOAL, limit: int = PROBE_LIMIT) -> float:
    """Open loop from the symmetric start: execute the H_p actions of one chunk, then hold the last action
    (zero-order hold); no observation is read back. Return y where ee x first reaches BAR_X (linear
    interpolation), or NaN if it does not within `limit` steps."""
    env.reset(goal)
    prev = env.ee()
    for t in range(limit):
        env.step(chunk[min(t, len(chunk) - 1)])
        e = env.ee()
        if e[0] >= arm.BAR_X:
            w = (arm.BAR_X - prev[0]) / max(e[0] - prev[0], 1e-12)
            return float(prev[1] + w * (e[1] - prev[1]))
        prev = e
    return float("nan")


def classify_y(y: np.ndarray, bar_half: float | None = None) -> dict:
    """middle: |y| < bar_half; top: y >= bar_half; bottom: y <= -bar_half; never: NaN. Fractions over all samples."""
    h = arm.BAR_HALF if bar_half is None else bar_half
    y = np.asarray(y, float)
    never = np.isnan(y)
    with np.errstate(invalid="ignore"):
        mid = ~never & (np.abs(y) < h)
        top = ~never & (y >= h)
        bot = ~never & (y <= -h)
    return dict(probe_top=float(top.mean()), probe_mid=float(mid.mean()),
                probe_bottom=float(bot.mean()), probe_never=float(never.mean()))


def probe(policy, n_links: int, n: int = PROBE_N, timing: dict | None = None) -> np.ndarray:
    """y at x=BAR_X for n open-loop chunk samples at the symmetric start (goal=(0.9,0))."""
    env = ArmEnv(n_links)
    obs = env.reset(PROBE_GOAL)
    t0 = time.perf_counter()
    ch = policy.sample(obs[None], n)[0]                    # [n, H_p, D]
    t_pol = time.perf_counter() - t0
    t0 = time.perf_counter()
    flat = ch.reshape(n, -1)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)   # deterministic methods: simulate once
    ys = np.array([probe_cross_y(env, u.reshape(ch.shape[1:])) for u in uniq])
    if timing is not None:
        timing.update(t_probe_policy=t_pol, t_probe_mujoco=time.perf_counter() - t0)
    return ys[np.asarray(inv).reshape(-1)]


# ---------------------------------------------------------------- diagnostic / Y-line helpers (all default-off in the runner)
class ConstGoal:
    """D1 (ANALYSIS_PLAN 12): wraps a policy so that the goal columns (last 2) of every obs are the constant PROBE_GOAL."""
    def __init__(self, policy, goal=PROBE_GOAL):
        self.p, self.g = policy, np.asarray(goal, np.float32)

    def sample(self, obs, n_samples=1, **kw):
        o = np.array(obs, np.float32, copy=True)
        o[..., -2:] = self.g
        return self.p.sample(o, n_samples, **kw)

    def __getattr__(self, k):
        return getattr(self.p, k)


class SideOracle:
    """V4 (M1): the policy was trained on obs + [side] (side = +-1 of the demonstration, appended as the LAST column).
    This wrapper appends the side given to each episode, so a closed-loop rollout over E episodes needs len(obs) == E.
    Success is NOT conditioned on the side: reaching the goal counts whichever side was given.
    The open-loop probe uses `probe_side` instead (a single-obs call has no per-episode side)."""
    def __init__(self, policy, sides):
        self.p, self.sides = policy, np.asarray(sides, np.float32)

    def sample(self, obs, n_samples=1, **kw):
        obs = np.asarray(obs, np.float32)
        if len(obs) != len(self.sides):
            raise ValueError("SideOracle needs one side per observation row")
        return self.p.sample(np.concatenate([obs, self.sides[:, None]], 1), n_samples, **kw)

    def __getattr__(self, k):
        return getattr(self.p, k)


def balanced_sides(num: int, seed: int) -> np.ndarray:
    """V4 eval: +-1 per episode, random order, exactly balanced (+1 gets the extra one if num is odd); fixed by `seed`."""
    s = np.where(np.arange(num) % 2 == 0, 1, -1)
    return np.random.default_rng(seed).permutation(s).astype(np.float32)


def probe_side(policy, n_links: int, n: int = PROBE_N, timing: dict | None = None):
    """V4 open-loop probe: same as `probe` (symmetric start, goal PROBE_GOAL) but the policy gets the side as an extra obs
    column: ceil(n/2) samples with side +1, then floor(n/2) with side -1 (deterministic split). `policy` is the RAW policy
    (not the SideOracle wrapper). Returns (y [n], side [n]); y semantics as in `probe`. Follow rate: `side_follow`."""
    env = ArmEnv(n_links)
    obs = env.reset(PROBE_GOAL)
    plus, minus = (n + 1) // 2, n // 2
    t0 = time.perf_counter()
    chs = [policy.sample(np.append(obs, s)[None].astype(np.float32), k)[0] for s, k in ((1.0, plus), (-1.0, minus)) if k > 0]
    t_pol = time.perf_counter() - t0
    ch = np.concatenate(chs, 0)
    side = np.concatenate([np.ones(plus), -np.ones(minus)])
    t0 = time.perf_counter()
    flat = ch.reshape(n, -1)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    ys = np.array([probe_cross_y(env, u.reshape(ch.shape[1:])) for u in uniq])
    if timing is not None:
        timing.update(t_probe_policy=t_pol, t_probe_mujoco=time.perf_counter() - t0)
    return ys[np.asarray(inv).reshape(-1)], side


def side_follow(y: np.ndarray, side: np.ndarray, bar_half: float | None = None) -> float:
    """Fraction of probe samples that went to the given side beyond the bar (side*y >= bar_half); NaN y counts as not following."""
    h = arm.BAR_HALF if bar_half is None else bar_half
    y = np.asarray(y, float)
    with np.errstate(invalid="ignore"):
        return float((~np.isnan(y) & (np.asarray(side) * y >= h)).mean())


def probe_goals(policy, n_links: int, goals: np.ndarray, n: int = 1) -> np.ndarray:
    """D2: open-loop probe (same procedure as `probe`, symmetric start) but conditioned on each goal. Returns y [G, n]."""
    env = ArmEnv(n_links)
    obs = np.stack([env.reset(g) for g in goals])
    ch = policy.sample(obs, n)                              # [G, H_p, D] if n == 1 else [G, n, H_p, D]
    ch = ch.reshape(len(goals), n, *ch.shape[-2:])
    ys = np.full((len(goals), n), np.nan)
    for i, g in enumerate(goals):
        env.reset(g)
        for j in range(n):
            ys[i, j] = probe_cross_y(env, ch[i, j], goal=g)
    return ys


def _rbf_mmd2(X: np.ndarray, Y: np.ndarray) -> float:
    """Unbiased MMD^2, RBF kernel with bandwidth = median pairwise distance of the pooled sample (median heuristic)."""
    Z = np.concatenate([X, Y])
    if len(Z) > 600:
        Z = Z[np.random.default_rng(0).choice(len(Z), 600, replace=False)]
    d2z = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    med2 = float(np.median(d2z[np.triu_indices(len(Z), 1)]))
    def k(A, B):
        return np.exp(-((A[:, None] - B[None]) ** 2).sum(-1) / (2 * max(med2, 1e-12)))
    kxx, kyy, kxy = k(X, X), k(Y, Y), k(X, Y)
    n, m = len(X), len(Y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def chunk_mmd(policy, held, n_obs: int = 64, n_samples: int = 16, seed: int = 0) -> float:
    """Y-line open-loop metric (ANALYSIS_PLAN 6): MMD between policy-sampled chunks and demo chunks at held-out obs.
    `held` = ChunkDataset of expert demos on held-out (eval-seed) tasks. n_obs obs are drawn from it; the policy
    gives n_samples chunks per obs; the reference is the demo chunk at each obs. Joint features [standardised obs,
    chunk / demo-action std] so that the comparison is of the conditional law (plan does not fix the feature map)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(held), n_obs, replace=False)
    o, a = held.obs[idx], held.act[idx]                          # [n_obs, obs_dim], [n_obs, H_p, D]
    ch = policy.sample(o, n_samples)                             # [n_obs, n_samples, H_p, D]
    mu, sd = held.obs.mean(0), held.obs.std(0) + 1e-3
    asd = float(held.act.std()) + 1e-6
    on = (o - mu) / sd
    feat_pol = np.concatenate([np.repeat(on[:, None], n_samples, 1), ch.reshape(n_obs, n_samples, -1) / asd], -1).reshape(n_obs * n_samples, -1)
    feat_dem = np.concatenate([on, a.reshape(n_obs, -1) / asd], -1)
    return _rbf_mmd2(feat_pol, feat_dem)
