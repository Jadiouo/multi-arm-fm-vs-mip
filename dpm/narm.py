"""Second testbed: N identical planar arms (spec: .scratch/PLAN_narm_v2.md, section numbers below refer to it).

N copies of the first-platform world (dpm/arm.py, unchanged): arm i has its own goal / start jitter / side, joint obs
= concat_i [q_i, ee_i, goal_i] (dim N(k+4) = D + 4N), joint action = concat_i a_i (D = N k). Arms never interact.

What this module adds on top of dpm/arm.py and dpm/arm_eval.py (neither is modified):
  * seed derivation (2.2): arm 0 uses exactly the first-platform seed path, arm i >= 1 uses base + 1,000,000 i;
  * coupling (2.3): C0 independent sides, C1 all arms get the same side (arm 0's, still exactly balanced);
  * demos for N arms (shared MjModel, bitwise equal to arm.generate_demos when N = 1);
  * latched-termination rollout (2.2, option A): the first event of an arm (collision beats goal in the same step, as in
    arm_eval.rollout) fixes its result, but EVERY arm is stepped to T so the eval obs distribution matches the demos;
  * metrics (4): s_arm, s_joint, s_pair, kappa, R, Q, truncation to [0, 1];
  * per-joint sigma <-> end-effector RMS (rho0) calibration (7.2).
Nothing here reads or writes files; scripts/run_s2.py and scripts/narm_p0.py do the I/O.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
import mujoco

from . import arm, arm_eval
from .arm import ArmEnv
from .data import Episode, make_chunk_dataset

ARM_SEED_STRIDE = 1_000_000
JITTER_STREAM = 777            # arm.jitter_q0 draws from default_rng(seed + 777)
DEMO_OFFSET = 100000           # same as scripts/run_s1.py
COUPLINGS = ("C0", "C1")
MAX_ARMS = 8
PAIR_MIN_ELIG = 30             # kappa is NA below this many eligible episodes (4)
R_MIN_EXPECTED_JOINT = 5       # R undefined when prod(p_i) * E < 5 (4)


# ---------------------------------------------------------------- seeds
def arm_seed(base: int, i: int) -> int:
    """Arm 0 -> the first-platform seed itself; arm i >= 1 -> base + 1,000,000 i (2.2)."""
    return int(base) + ARM_SEED_STRIDE * int(i)


def check_seed_ranges(train_base: int, eval_base: int, seed_idx, n_arms: int = 1) -> None:
    """Raise ValueError unless the seed layout is safe. Extends run_s1.main's assertions (bases >= 101000, train / eval /
    demo sets disjoint, demo seeds >= 200000) with the arm derivation:
      * every base seed (train / eval / demo) plus the jitter stream offset stays below the arm stride, so seeds of
        different arms can never collide;
      * the jitter stream of any task seed (seed + 777, see arm.jitter_q0) never equals another seed in use, for any arm."""
    sidx = list(seed_idx)
    if not 1 <= n_arms <= MAX_ARMS:
        raise ValueError(f"n_arms must be in 1..{MAX_ARMS}")
    if not sidx or min(sidx) < 0:
        raise ValueError("seed indices must be >= 0 and non-empty")
    if train_base < 101000 or eval_base < 101000:
        raise ValueError("train_base and eval_base must be >= 101000 (project seed floor)")
    tr = {train_base + s for s in sidx}
    ev = {eval_base + s for s in sidx}
    dm = {t + DEMO_OFFSET for t in tr}
    if tr & ev or ev & dm or tr & dm:
        raise ValueError("train / eval / demo seed ranges overlap")
    if min(dm) < 200000:
        raise ValueError("demo seeds must be >= 200000")
    if max(tr | ev | dm) + JITTER_STREAM >= ARM_SEED_STRIDE:
        raise ValueError(f"base seeds (+{JITTER_STREAM}) must stay below the arm stride {ARM_SEED_STRIDE}")
    used = {arm_seed(b, i) for b in (tr | ev | dm) for i in range(n_arms)}
    if len(used) != len(tr | ev | dm) * n_arms:
        raise ValueError("arm-derived seeds collide")
    streams = {arm_seed(b, i) + JITTER_STREAM for b in (ev | dm) for i in range(n_arms)}
    if streams & used:
        raise ValueError("a jitter stream (seed + 777) coincides with another seed in use")


# ---------------------------------------------------------------- tasks / coupling
def sample_arm_tasks(num: int, seed: int, n_arms: int, coupling: str):
    """goals [num,N,2], sides [num,N] (+-1), margins [num,N]. Arm i draws from arm.sample_tasks(num, arm_seed(seed, i)), so
    arm 0 is exactly the first-platform task set for `seed`. C0: sides as drawn (each arm exactly balanced, arms independent).
    C1: every arm gets arm 0's sides (so all arms agree, and the common side is exactly balanced)."""
    if coupling not in COUPLINGS:
        raise ValueError(coupling)
    gs, ss, ms = [], [], []
    for i in range(n_arms):
        g, s, m, _ = arm.sample_tasks(num, arm_seed(seed, i))
        gs.append(g); ss.append(s); ms.append(m)
    goals, sides, margins = np.stack(gs, 1), np.stack(ss, 1), np.stack(ms, 1)
    if coupling == "C1":
        sides = np.repeat(sides[:, :1], n_arms, 1)
    return goals, sides, margins


def sample_arm_q0(k: int, num: int, seed: int, n_arms: int, sigma: float, mode: str = "full"):
    """[num,N,k] start postures (arm i: arm.jitter_q0 with its derived seed), or None when sigma <= 0 (nominal start)."""
    if sigma <= 0:
        return None
    return np.stack([arm.jitter_q0(k, num, arm_seed(seed, i), sigma, mode) for i in range(n_arms)], 1)


def obs_dim(n_arms: int, k: int) -> int:
    return n_arms * (k + 4)


def clone_env(base: ArmEnv) -> ArmEnv:
    """A new ArmEnv sharing base's MjModel (own MjData). Avoids one model compile per episode (2.2)."""
    e = ArmEnv.__new__(ArmEnv)
    e.n, e.model, e.site, e.obs_dim = base.n, base.model, base.site, base.obs_dim
    e.data = mujoco.MjData(base.model)
    e.goal = np.array([0.84, 0.0])
    return e


# ---------------------------------------------------------------- demos
@dataclass
class NArmDemoSet:
    episodes: list
    meta: dict
    n_arms: int
    k: int
    coupling: str
    goals: np.ndarray = field(repr=False)        # [E,N,2]
    sides: np.ndarray = field(repr=False)        # [E,N] commanded side
    q0: np.ndarray | None = field(repr=False)    # [E,N,k] or None (nominal start)
    q_traj: np.ndarray = field(repr=False)       # [E,N,T+1,k]
    ee_traj: np.ndarray = field(repr=False)      # [E,N,T+1,2]
    ok: np.ndarray = field(repr=False)           # [E,N] bool, expert success (same definition as arm.generate_demos)
    side_obs: np.ndarray = field(repr=False)     # [E,N] int, arm.side_of(ee path) in {+1,-1,0}

    def __len__(self):
        return len(self.episodes)

    def chunks(self, H_p: int = 16):
        return make_chunk_dataset(self.episodes, H_p)

    def arm_demo_set(self, i: int) -> arm.ArmDemoSet:
        """Arm i as a first-platform ArmDemoSet (for arm.unimodality_stats)."""
        eps = [Episode(e.obs[:, i * (self.k + 4):(i + 1) * (self.k + 4)], e.act[:, i * self.k:(i + 1) * self.k],
                       mode=int(self.sides[j, i])) for j, e in enumerate(self.episodes)]
        return arm.ArmDemoSet(eps, dict(n=self.k), self.q_traj[:, i], self.ee_traj[:, i], self.goals[:, i])


def generate_demos(n_arms: int, k: int, num: int, seed: int, coupling: str = "C0", q0_sigma: float = 0.0,
                   q0_mode: str = "full") -> NArmDemoSet:
    """Closed-loop IK demos for N arms of k links (sweep A only). Every arm runs arm.run_demo with the same arguments the first
    platform uses (shared env, same task / q0 draws), so for N = 1 the result is bitwise arm.generate_demos(k, num, seed, 'A',
    q0_sigma, q0_mode)."""
    t0 = time.perf_counter()
    env = ArmEnv(k)
    goals, sides, margins = sample_arm_tasks(num, seed, n_arms, coupling)
    q0 = sample_arm_q0(k, num, seed, n_arms, q0_sigma, q0_mode)
    s_ones = arm.posture_signs(k, 0)
    eps = []
    Qs = np.zeros((num, n_arms, arm.T_STEPS + 1, k))
    Xs = np.zeros((num, n_arms, arm.T_STEPS + 1, 2))
    ok = np.zeros((num, n_arms), bool)
    side_obs = np.zeros((num, n_arms), np.int8)
    for e in range(num):
        Os, As = [], []
        for i in range(n_arms):
            O, A, Q, X = arm.run_demo(env, goals[e, i], int(sides[e, i]), margins[e, i], s_ones,
                                      q0=None if q0 is None else q0[e, i])
            ce = float(arm.bar_dist(arm.fk(Q)).min())               # = clearance(Q)[0]; link clearance is not needed here
            err = float(np.linalg.norm(X[-1] - goals[e, i]))
            so = arm.side_of(X)
            ok[e, i] = bool(err < arm.GOAL_TOL and ce > 0 and so == sides[e, i])
            side_obs[e, i] = so
            Os.append(O); As.append(A); Qs[e, i] = Q; Xs[e, i] = X
        eps.append(Episode(np.concatenate(Os, 1), np.concatenate(As, 1), mode=int(sides[e, 0])))
    dt = time.perf_counter() - t0
    meta = dict(n_arms=n_arms, n=k, num=num, seed=seed, coupling=coupling, T=arm.T_STEPS, success_rate=float(ok.mean()),
                gen_seconds=dt, sec_per_demo=dt / max(num, 1), frac_side_plus=float((sides[:, 0] > 0).mean()))
    return NArmDemoSet(eps, meta, n_arms, k, coupling, goals, sides, q0, Qs, Xs, ok, side_obs)


# ---------------------------------------------------------------- rollout (latched termination)
def rollout_narm(policy, n_arms: int, k: int, goals: np.ndarray, T: int | None = None, q0s=None,
                 record_traj: bool = False) -> dict:
    """Receding horizon closed loop (H_p = 16 sampled, first H_a = 8 executed), N arms per episode.

    Latched termination (2.2 option A): per arm the FIRST event decides: collision (ee path segment touches the bar; checked first,
    as in arm_eval.rollout) -> failure, else ee within GOAL_TOL of the goal -> success. Later states never change the record.
    All arms of all episodes are stepped to T regardless, and the policy replans every H_a steps from the current obs of all arms.
    With N = 1 the recorded results equal arm_eval.rollout(...) (which stops stepping an episode at its first event; nothing it
    records afterwards would differ).

    goals [E,N,2]; q0s [E,N,k] or None. Returns scalars success / collision / timeout (means over all E*N arm-episodes, = the
    first-platform keys when N = 1), timing, and out["arms"] with per-arm arrays:
      event [E,N] (0 none, 1 success, 2 collision) t_event [E,N] (-1 none; step index 0..T-1 of the event step)
      success / collided [E,N] bool; cross_y [E,N] (y where ee x first reaches BAR_X while no collision, NaN if never)
      side [E,N] int8 (+1/-1 by sign of cross_y; 0 = undefined: never crossed or collided); fail_type [E,N] (arm_eval's 0..3)
      jlim_hit [E,N]; start_xy [E,N,2]; goal [E,N,2]
      post_event_drift [E,N]: max over later steps of |ee - ee at the event step| (0 if no event or event at the last step)
      n_latched [E]: arms with an event at the end (all of them are still being stepped)."""
    T = arm.T_STEPS if T is None else T
    H_exec = arm_eval.H_A
    E = len(goals)
    N = n_arms
    goals = np.asarray(goals, float)
    base = ArmEnv(k)
    envs = [[base if (e == 0 and i == 0) else clone_env(base) for i in range(N)] for e in range(E)]
    D = k + 4
    obs = np.zeros((E, N * D), np.float32)
    for e in range(E):
        for i in range(N):
            obs[e, i * D:(i + 1) * D] = envs[e][i].reset(goals[e, i], None if q0s is None else q0s[e, i])
    event = np.zeros((E, N), np.int8)
    t_event = np.full((E, N), -1, np.int64)
    cross_y = np.full((E, N), np.nan)
    jlim = np.zeros((E, N), bool)
    drift = np.zeros((E, N))
    ee_at_event = np.zeros((E, N, 2))
    start_xy = np.stack([[envs[e][i].ee() for i in range(N)] for e in range(E)])
    traj = None
    if record_traj:
        traj = np.zeros((E, N, T + 1, 2))
        traj[:, :, 0] = start_xy
    t = 0
    t_pol = t_mj = 0.0
    t_all = time.perf_counter()
    while t < T:
        t0 = time.perf_counter()
        chunk = policy.sample(obs, 1)                              # [E, H_p, N*k]: one batched call for all E episodes
        t_pol += time.perf_counter() - t0
        if chunk.shape != (E, arm_eval.H_P, N * k):
            raise ValueError(f"policy returned {chunk.shape}, expected {(E, arm_eval.H_P, N * k)}")
        for h in range(H_exec):
            if t >= T:
                break
            for e in range(E):
                for i in range(N):
                    env = envs[e][i]
                    p0 = env.ee()
                    t0 = time.perf_counter()
                    obs[e, i * D:(i + 1) * D] = env.step(chunk[e, h, i * k:(i + 1) * k])
                    t_mj += time.perf_counter() - t0
                    p1 = env.ee()
                    if record_traj:
                        traj[e, i, t + 1] = p1
                    if event[e, i] != 0:                           # latched: result is fixed, only the drift is observed
                        drift[e, i] = max(drift[e, i], float(np.linalg.norm(p1 - ee_at_event[e, i])))
                        continue
                    if np.isnan(cross_y[e, i]) and p1[0] >= arm.BAR_X:
                        w = (arm.BAR_X - p0[0]) / max(p1[0] - p0[0], 1e-12)
                        cross_y[e, i] = p0[1] + w * (p1[1] - p0[1])
                    if np.abs(env.q).max() >= arm.JLIM - 0.01:
                        jlim[e, i] = True
                    if arm_eval.segment_hits_bar(p0, p1):
                        event[e, i], t_event[e, i], ee_at_event[e, i] = 2, t, p1
                    elif np.linalg.norm(p1 - goals[e, i]) < arm.GOAL_TOL:
                        event[e, i], t_event[e, i], ee_at_event[e, i] = 1, t, p1
            t += 1
    success, collided = event == 1, event == 2
    side = np.where(np.isfinite(cross_y) & ~collided, np.where(cross_y > 0, 1, -1), 0).astype(np.int8)
    ft = np.where(success, 0, np.where(collided, 1, np.where(jlim, 3, 2))).astype(np.int8)
    out = dict(success=float(success.mean()), collision=float(collided.mean()), timeout=float((~success & ~collided).mean()),
               t_eval_policy=t_pol, t_eval_mujoco=t_mj, t_eval_total=time.perf_counter() - t_all)
    out["arms"] = dict(event=event, t_event=t_event, success=success, collided=collided, cross_y=cross_y, side=side,
                       fail_type=ft, jlim_hit=jlim, start_xy=start_xy, goal=goals.copy(), post_event_drift=drift,
                       n_latched=(event > 0).sum(1).astype(np.int8))
    if record_traj:
        out["traj"] = traj
    return out


# ---------------------------------------------------------------- probe (open loop, first-platform semantics per arm)
def probe_narm(policy, n_arms: int, k: int, n: int = arm_eval.PROBE_N, timing: dict | None = None) -> np.ndarray:
    """arm_eval.probe for N arms: n samples of the first chunk at the symmetric start (all arms: goal PROBE_GOAL, nominal posture),
    each arm's slice of the chunk simulated open loop on its own (hold last action, limit PROBE_LIMIT). Returns y [N, n]
    (y at x = BAR_X, NaN if never); for N = 1 it equals arm_eval.probe."""
    env = ArmEnv(k)
    o1 = env.reset(arm_eval.PROBE_GOAL)
    obs = np.tile(o1, n_arms)
    t0 = time.perf_counter()
    ch = policy.sample(obs[None], n)[0]                            # [n, H_p, N*k]
    t_pol = time.perf_counter() - t0
    t0 = time.perf_counter()
    ys = []
    for i in range(n_arms):
        sub = np.ascontiguousarray(ch[:, :, i * k:(i + 1) * k])
        flat = sub.reshape(n, -1)
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)   # deterministic methods: simulate once
        yu = np.array([arm_eval.probe_cross_y(env, u.reshape(sub.shape[1:])) for u in uniq])
        ys.append(yu[np.asarray(inv).reshape(-1)])
    if timing is not None:
        timing.update(t_probe_policy=t_pol, t_probe_mujoco=time.perf_counter() - t0)
    return np.stack(ys)


def probe_all_same_side(y: np.ndarray, bar_half: float | None = None) -> float:
    """y [N,n]: fraction of samples where every arm went round the bar on the same side (all y >= h or all y <= -h)."""
    h = arm.BAR_HALF if bar_half is None else bar_half
    with np.errstate(invalid="ignore"):
        up = (y >= h).all(0)
        dn = (y <= -h).all(0)
    return float((up | dn).mean())


# ---------------------------------------------------------------- 16-step probe (plan 5.5; new columns, probe_narm untouched)
PROBE16_STEPS = arm_eval.H_P              # the whole first chunk, executed once, no hold / extension
PROBE16_EXPERT_SEED = 424242              # only feeds arm.sample_tasks for the expert pre-check (sides / margins), no env seed
PROBE16_MIN_EXPERT_ACC = 0.95
PROBE16_MID_HALF = 0.065                  # fixed middle band |y16| < 0.065 (half of the expert's min |y16| 0.130 at bar_half 0.16, T 60); independent of bar_half


def probe16_end_y(env: ArmEnv, chunk: np.ndarray, goal=arm_eval.PROBE_GOAL) -> float:
    """Open loop from the symmetric start: execute the first PROBE16_STEPS actions of the chunk and return the end effector's y at
    that step (no extension, no 'never': every sample has a y). Same start / goal as arm_eval.probe_cross_y."""
    env.reset(goal)
    for t in range(PROBE16_STEPS):
        env.step(chunk[t])
    return float(env.ee()[1])


def probe16_narm(policy, n_arms: int, k: int, n: int = arm_eval.PROBE_N, timing: dict | None = None) -> np.ndarray:
    """Like probe_narm but the 16-step version: y16 [N, n] = per-arm end-effector y after the 16 actions of n sampled first chunks
    (symmetric start, goal PROBE_GOAL). Sampling is the same call as probe_narm's, so under the same torch seed it classifies
    the very same chunks."""
    env = ArmEnv(k)
    obs = np.tile(env.reset(arm_eval.PROBE_GOAL), n_arms)
    t0 = time.perf_counter()
    ch = policy.sample(obs[None], n)[0]                            # [n, H_p, N*k]
    t_pol = time.perf_counter() - t0
    t0 = time.perf_counter()
    ys = []
    for i in range(n_arms):
        sub = np.ascontiguousarray(ch[:, :, i * k:(i + 1) * k])
        uniq, inv = np.unique(sub.reshape(n, -1), axis=0, return_inverse=True)   # deterministic methods: simulate once
        yu = np.array([probe16_end_y(env, u.reshape(sub.shape[1:])) for u in uniq])
        ys.append(yu[np.asarray(inv).reshape(-1)])
    if timing is not None:
        timing.update(t_probe16_policy=t_pol, t_probe16_mujoco=time.perf_counter() - t0)
    return np.stack(ys)


def probe16_class(y: np.ndarray) -> np.ndarray:
    """+1 top (y >= h), -1 bottom (y <= -h), 0 middle (|y| < h) with h = PROBE16_MID_HALF (fixed, not the obstacle's bar_half)."""
    h = PROBE16_MID_HALF
    y = np.asarray(y, float)
    return np.where(y >= h, 1, np.where(y <= -h, -1, 0)).astype(np.int8)


def probe16_expert(k: int, n: int = arm_eval.PROBE_N, sides: np.ndarray | None = None, margins: np.ndarray | None = None) -> dict:
    """Pre-check of the probe (5.5): the expert's first chunk (16 actions of arm.run_demo from the nominal start, goal PROBE_GOAL,
    the commanded side and a waypoint margin) goes through probe16_end_y. 'Correct' = its class (probe16_class, PROBE16_MID_HALF) equals the commanded side; middle is wrong. sides / margins default to arm.sample_tasks(n, PROBE16_EXPERT_SEED)
    (sides exactly balanced); pass them to check particular tasks (e.g. a C1 side assignment).
    Returns acc (fraction correct), acc_top / acc_bottom, pass (acc >= 0.95), n, y16 [n], side [n]."""
    if sides is None or margins is None:
        _, sides, margins, _ = arm.sample_tasks(n, PROBE16_EXPERT_SEED)
    sides = np.asarray(sides)
    env = ArmEnv(k)
    s_ones = arm.posture_signs(k, 0)
    ys = np.array([probe16_end_y(env, arm.run_demo(env, np.asarray(arm_eval.PROBE_GOAL, float), int(sd), float(m), s_ones)[1])
                   for sd, m in zip(sides, margins)])
    ok = probe16_class(ys) == sides
    acc = float(ok.mean())
    return dict(acc=acc, acc_top=float(ok[sides > 0].mean()) if (sides > 0).any() else None,
                acc_bottom=float(ok[sides < 0].mean()) if (sides < 0).any() else None,
                passed=bool(acc >= PROBE16_MIN_EXPERT_ACC), n=int(len(sides)), y16=ys, side=sides)


def probe16_fields(y16: np.ndarray, expert: dict) -> dict:
    """Row fields (all prefixed probe16_). y16 [N, n] from probe16_narm; expert from probe16_expert. The expert pre-check fields are
    always reported; the probe's own fields (per-arm top / middle / bottom shares, pooled middle share, all-arms-same-side share)
    are None when the pre-check fails (plan: 'not reported'). BC / MIP are deterministic, so their per-arm shares are 0 or 1.
    probe16_y keeps the raw end y [N][n] for audit only."""
    cl = probe16_class(y16)
    out = dict(probe16_expert_acc=expert["acc"], probe16_expert_acc_top=expert["acc_top"], probe16_expert_acc_bottom=expert["acc_bottom"],
               probe16_expert_pass=bool(expert["passed"]), probe16_expert_n=int(expert["n"]), probe16_mid_half=PROBE16_MID_HALF, probe16_n=int(y16.shape[1]),
               probe16_y=[[round(float(v), 4) for v in row] for row in y16])
    if expert["passed"]:
        out.update(probe16_mid_arm=[float((c == 0).mean()) for c in cl], probe16_top_arm=[float((c == 1).mean()) for c in cl],
                   probe16_bottom_arm=[float((c == -1).mean()) for c in cl], probe16_mid=float((cl == 0).mean()),
                   probe16_all_same_side=probe_all_same_side(y16, PROBE16_MID_HALF))
    else:
        out.update(probe16_mid_arm=None, probe16_top_arm=None, probe16_bottom_arm=None, probe16_mid=None, probe16_all_same_side=None)
    return out


# ---------------------------------------------------------------- metrics (section 4)
def arm_metrics(success: np.ndarray, side: np.ndarray, coupling: str) -> dict:
    """Metrics of one cell from per-arm results. success [E,N] bool (s_i), side [E,N] in {+1,-1,0} (0 = undefined: the arm never
    crossed x = BAR_X or collided). Definitions (4):
      p_arm        per-arm success rate;  s_arm = mean over all E*N arm-episodes
      s_joint      every arm succeeded (and, for C1, all sides defined and equal), fraction of episodes
      s_pair       over the N-1 adjacent pairs (i,i+1) of every episode: both arms succeeded (and for C1 their sides are defined and
                   equal); mean over (N-1)*E pair trials; None for N = 1. C0 has no side condition. N = 2: s_pair == s_joint.
      kappa/n_elig among episodes where every arm crossed without colliding (side defined for all), the fraction with all sides
                   equal; None when n_elig < 30. Computed for both couplings; only meaningful next to s_arm (fixed-side policy: 1).
      R            s_joint / prod(p_i), C0 only, None unless prod(p_i) * E >= 5 (detects dependence between arms, not heterogeneity)."""
    S = np.asarray(success, bool)
    sd = np.asarray(side)
    E, N = S.shape
    p = S.mean(0)
    defined = (sd != 0).all(1)
    same_all = defined & (sd == sd[:, :1]).all(1)
    joint = S.all(1) & (same_all if coupling == "C1" else True)
    out = dict(n_arms=N, E=E, p_arm=[float(x) for x in p], s_arm=float(S.mean()), s_joint=float(joint.mean()))
    if N > 1:
        pair = S[:, :-1] & S[:, 1:]
        if coupling == "C1":
            pair = pair & (sd[:, :-1] == sd[:, 1:]) & (sd[:, :-1] != 0)
        out["s_pair"] = float(pair.mean())
    else:
        out["s_pair"] = None
    n_elig = int(defined.sum())
    out["n_elig"] = n_elig
    out["kappa"] = float(same_all[defined].mean()) if n_elig >= PAIR_MIN_ELIG else None
    prod = float(np.prod(p))
    out["R"] = float(joint.mean() / prod) if (coupling == "C0" and prod * E >= R_MIN_EXPECTED_JOINT) else None
    return out


def _ratio(a, b):
    if a is None or b is None:
        return None
    return float(a / b) if b > 0 else float("nan")


def normalise(m: dict, expert: dict) -> dict:
    """Divide by the expert on the same eval tasks (4): s~_arm, s~_pair, s~_joint (untruncated; see truncate01), and
    Q = (max(s_joint, 0.5/E) / expert s_joint)^(1/N)."""
    N, E = m["n_arms"], m["E"]
    q = None
    if expert["s_joint"] > 0:
        q = float((max(m["s_joint"], 0.5 / E) / expert["s_joint"]) ** (1.0 / N))
    return dict(norm_s_arm=_ratio(m["s_arm"], expert["s_arm"]), norm_s_pair=_ratio(m["s_pair"], expert["s_pair"]),
                norm_s_joint=_ratio(m["s_joint"], expert["s_joint"]), Q=q)


def truncate01(x):
    """Truncation rule (4): the stored s~ is untruncated; before AUC it is clipped to [0, 1]. Returns (clipped, was_truncated,
    excess) so the report can list truncated cells and the largest excess. None / NaN pass through unchanged."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return x, False, 0.0
    c = min(max(float(x), 0.0), 1.0)
    return c, c != float(x), abs(float(x) - c)


# ---------------------------------------------------------------- start-spread calibration (7.2)
def end_rms(k: int, sigma: float, num: int = 100000, seed: int = 1, mode: str = "full") -> float:
    """RMS of the start end-effector displacement fk(q0) - START for per-joint sigma (arm.jitter_q0)."""
    q0 = arm.jitter_q0(k, num, seed, sigma, mode)
    d = arm.fk(q0) - arm.START
    return float(np.sqrt((d ** 2).sum(-1).mean()))


_SIGMA_CACHE: dict = {}


def sigma_for_rho(k: int, rho: float) -> float:
    """Per-joint sigma (rad) giving end-effector RMS displacement rho for k links: brentq on end_rms (num = 100000, seed = 1,
    xtol = 1e-8), rounded to 5 decimals (7.2). rho <= 0 -> 0."""
    if rho <= 0:
        return 0.0
    key = (k, round(float(rho), 10))
    if key not in _SIGMA_CACHE:
        from scipy.optimize import brentq
        _SIGMA_CACHE[key] = round(float(brentq(lambda s: end_rms(k, s) - rho, 1e-4, 0.5, xtol=1e-8)), 5)
    return _SIGMA_CACHE[key]


def start_spread_stats(k: int, q0: np.ndarray) -> dict:
    """Measured spread of start postures q0 [M,k]: ee RMS displacement, RMS joint perturbation norm, and the share of the
    perturbation energy in the null space of the ee-position Jacobian at the nominal posture (0 for k = 2, (k-2)/k in expectation)."""
    q_nom = arm.start_posture(k)
    eps = q0 - q_nom[None]
    d = arm.fk(q0) - arm.START
    J = arm.jac(q_nom)
    Nsp = np.eye(k) - J.T @ np.linalg.inv(J @ J.T) @ J
    en = float(((eps @ Nsp.T) ** 2).sum())
    et = float((eps ** 2).sum())
    return dict(ee_rms=float(np.sqrt((d ** 2).sum(-1).mean())), joint_norm_rms=float(np.sqrt((eps ** 2).sum(-1).mean())),
                null_frac=en / et if et > 0 else float("nan"))


# ---------------------------------------------------------------- arm-order permutation (S2 / NC2, plan 8.3)
def parse_arm_perm(spec, n_arms: int) -> list:
    """Resolve an --arm_perm spec to a permutation of range(n_arms): position j of the POLICY frame holds original arm perm[j].
    'none' / '' / None = identity; 'reverse' = n-1..0; 'a,b,c' = explicit (must be a permutation of range(n_arms)).
    N = 1 is always the identity ('reverse' degenerates to [0])."""
    if spec in (None, "", "none"):
        return list(range(n_arms))
    if spec == "reverse":
        return list(range(n_arms - 1, -1, -1))
    try:
        p = [int(x) for x in str(spec).split(",")]
    except ValueError:
        raise ValueError(f"bad --arm_perm {spec!r}: use none, reverse or a comma list like 1,0,2")
    if sorted(p) != list(range(n_arms)):
        raise ValueError(f"--arm_perm {spec!r} is not a permutation of 0..{n_arms - 1}")
    return p


def check_arm_perm(spec, n_arms_list) -> None:
    for n in n_arms_list:
        parse_arm_perm(spec, n)


def permute_blocks(x: np.ndarray, perm, width: int) -> np.ndarray:
    """Reorder the blocks of the last axis (N blocks of `width`): output block j = input block perm[j]."""
    x = np.asarray(x)
    return np.concatenate([x[..., p * width:(p + 1) * width] for p in perm], axis=-1)


def invert_perm(perm) -> list:
    inv = [0] * len(perm)
    for j, p in enumerate(perm):
        inv[p] = j
    return inv


def permute_chunk_dataset(ds, perm, k: int):
    """The same demos with the arms listed in `perm` order (obs blocks of k + 4, action blocks of k)."""
    from .data import ChunkDataset
    return ChunkDataset(np.ascontiguousarray(permute_blocks(ds.obs, perm, k + 4)),
                        np.ascontiguousarray(permute_blocks(ds.act, perm, k)))


class PermutedPolicy:
    """A policy trained in the permuted arm order, seen from the original order: obs blocks are permuted into the policy frame,
    the sampled chunks are permuted back, so the environment (rollout / probe / MMD) sees the original order. Everything else is
    delegated to the wrapped policy."""
    def __init__(self, policy, perm, k: int):
        self.policy, self.perm, self.inv, self.k = policy, list(perm), invert_perm(perm), k

    def sample(self, obs, n=1, **kw):
        out = self.policy.sample(permute_blocks(obs, self.perm, self.k + 4), n, **kw)
        return permute_blocks(out, self.inv, self.k)

    def __getattr__(self, name):                                   # only reached for attributes not defined here
        return getattr(self.policy, name)
