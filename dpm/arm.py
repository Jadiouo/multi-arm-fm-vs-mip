"""S1-a: planar n-link arm (MuJoCo) with a thin-bar "narrow slit" obstacle; IK demo generator.

Geometry (total arm length 1, equal links L=1/n, base at origin, joints about z):
  start ee S=(0.7,0); thin bar (the slit obstacle) at x=0.8, y in [-0.08,0.08], half-thickness 0.01;
  goal ~ U([0.87,0.93] x [-0.05,0.05]) behind the bar. The ee must go around the bar's upper (+1) or lower (-1)
  end; both are equally good (symmetric), side is drawn 50/50 independent of the observation.
Obstacle acts on the end-effector only (links may overlap the bar: with n=2 no link-clear solution exists; link
clearance is reported in meta as information, not enforced).
Control: joint-velocity actuators; action in [-1,1]^n, qdot = action * VMAX.  dt = 0.05 s, T = 60 steps.
obs = [q(n), ee(2), goal(2)].
Demos: closed-loop differential IK (damped least squares) tracking a smooth ee reference
  (quadratic Bezier S -> W(side) -> G, min-jerk timing) + null-space pull to a fixed "equal bend" posture
  (sweep A: a unique posture, so redundancy adds no modes); sweep B: per-demo posture class (prototype).
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
import mujoco

from .data import Episode, ChunkDataset, make_chunk_dataset

DT = 0.05
SUBSTEPS = 10
T_STEPS = 60
VMAX = 3.0            # rad/s, action 1.0
JLIM = 2.8            # |q_i| <= JLIM for all joints
START = np.array([0.7, 0.0])
BAR_X, BAR_HALF, BAR_THICK = 0.80, 0.08, 0.01
GOAL_LO, GOAL_HI = np.array([0.87, -0.05]), np.array([0.93, 0.05])
GOAL_TOL = 0.02
WP_MARGIN = (0.05, 0.07)   # waypoint offset beyond the bar end (jittered per demo)
T_REF = 50                 # reference reaches the goal at this step, then holds
SEED_BASE = 200000


# ---------------------------------------------------------------- kinematics / MJCF
def fk(q: np.ndarray) -> np.ndarray:
    """Analytic ee position of unit-length equal-link planar arm. q [...,n] relative angles."""
    n = q.shape[-1]
    phi = np.cumsum(q, -1)
    return np.stack([np.cos(phi).sum(-1), np.sin(phi).sum(-1)], -1) / n


def jac(q: np.ndarray) -> np.ndarray:
    n = len(q)
    phi = np.cumsum(q)
    s, c = np.sin(phi), np.cos(phi)
    return np.stack([-np.cumsum(s[::-1])[::-1], np.cumsum(c[::-1])[::-1]], 0) / n


def arm_mjcf(n: int) -> str:
    L = 1.0 / n
    bodies = ""
    for i in range(n):
        pos = "0 0 0" if i == 0 else f"{L} 0 0"
        bodies += (f'<body name="l{i}" pos="{pos}"><joint name="j{i}" type="hinge" axis="0 0 1" '
                   f'range="{-JLIM} {JLIM}" limited="true" armature="0.02"/>'
                   f'<geom type="capsule" fromto="0 0 0 {L} 0 0" size="0.006" contype="0" conaffinity="0" rgba="0.3 0.3 0.8 1"/>')
    bodies += f'<site name="ee" pos="{L} 0 0" size="0.01"/>' + "</body>" * n
    acts = "".join(f'<velocity name="v{i}" joint="j{i}" kv="20" ctrlrange="-{VMAX} {VMAX}" ctrllimited="true"/>' for i in range(n))
    return f"""<mujoco model="arm{n}">
  <compiler angle="radian"/>
  <option timestep="{DT / SUBSTEPS}" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <geom name="bar" type="box" pos="{BAR_X} 0 0" size="{BAR_THICK} {BAR_HALF} 0.01" contype="0" conaffinity="0" rgba="0.8 0.2 0.2 1"/>
    {bodies}
  </worldbody>
  <actuator>{acts}</actuator>
</mujoco>"""


def start_posture(n: int) -> np.ndarray:
    """Equal-bend arc whose ee is exactly at START (symmetric about the x-axis)."""
    lo, hi = 1e-6, np.pi
    for _ in range(80):
        b = 0.5 * (lo + hi)
        chord = np.sin(n * b / 2) / (n * np.sin(b / 2))
        lo, hi = (b, hi) if chord > START[0] else (lo, b)
    q = np.full(n, b)
    q[0] = -(n - 1) * b / 2
    return q


def posture_cost_grad(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """grad of 0.5*sum_{i>=1}(r_i - mean r)^2 with r_i = s_i q_i (equal bend; s=+1 for sweep A)."""
    g = np.zeros_like(q)
    if len(q) < 3:
        return g
    r = s[1:] * q[1:]
    g[1:] = s[1:] * (r - r.mean())
    return g


# ---------------------------------------------------------------- geometry metrics
def bar_dist(p: np.ndarray) -> np.ndarray:
    """distance of points p [...,2] to the bar segment minus half thickness (negative = inside)."""
    cy = np.clip(p[..., 1], -BAR_HALF, BAR_HALF)
    return np.hypot(p[..., 0] - BAR_X, p[..., 1] - cy) - BAR_THICK


def arm_points(q: np.ndarray, per_link: int = 6) -> np.ndarray:
    n = len(q)
    phi = np.cumsum(q)
    d = np.stack([np.cos(phi), np.sin(phi)], -1) / n
    joints = np.concatenate([np.zeros((1, 2)), np.cumsum(d, 0)], 0)
    t = np.linspace(0, 1, per_link, endpoint=False)[None, :, None]
    pts = joints[:-1, None, :] + t * d[:, None, :]
    return np.concatenate([pts.reshape(-1, 2), joints[-1:]], 0)


def clearance(qs: np.ndarray) -> tuple[float, float]:
    """(min over trajectory of ee-to-bar distance, min over all link points and time)."""
    ce = float(bar_dist(fk(qs)).min())
    cl = min(float(bar_dist(arm_points(q)).min()) for q in qs)
    return ce, min(cl, ce)


# ---------------------------------------------------------------- environment
class ArmEnv:
    def __init__(self, n: int):
        self.n = n
        self.model = mujoco.MjModel.from_xml_string(arm_mjcf(n))
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site("ee").id
        self.goal = np.array([0.84, 0.0])
        self.obs_dim = n + 4

    def reset(self, goal, q0=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = start_posture(self.n) if q0 is None else q0
        mujoco.mj_forward(self.model, self.data)
        self.goal = np.asarray(goal, float)
        return self.obs()

    @property
    def q(self):
        return self.data.qpos.copy()

    def ee(self):
        return self.data.site_xpos[self.site, :2].copy()

    def jac_mj(self):
        jp = np.zeros((3, self.n))
        mujoco.mj_jacSite(self.model, self.data, jp, None, self.site)
        return jp[:2]

    def obs(self):
        return np.concatenate([self.data.qpos, self.ee(), self.goal]).astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.data.ctrl[:] = a * VMAX
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        return self.obs()


# ---------------------------------------------------------------- task sampling (independent of n)
def sample_tasks(num: int, seed: int):
    """goal, side(+1/-1, exactly balanced), waypoint margin, posture draw; identical for every n given (num, seed)."""
    rng = np.random.default_rng(seed)
    goals = rng.uniform(GOAL_LO, GOAL_HI, size=(num, 2))
    sides = rng.permutation(np.where(np.arange(num) % 2 == 0, 1, -1))
    margin = rng.uniform(*WP_MARGIN, size=num)
    code = rng.random(num)           # sweep B posture-class draw
    return goals, sides, margin, code


def ee_reference(goal, side, margin):
    """quadratic Bezier S -> W -> G (passes W at tau=.5) with min-jerk timing; [T+1,2]."""
    W = np.array([BAR_X, side * (BAR_HALF + margin)])
    P = 2 * W - 0.5 * (START + goal)
    t = np.clip(np.arange(T_STEPS + 1) / T_REF, 0, 1)
    tau = (10 * t**3 - 15 * t**4 + 6 * t**5)[:, None]
    return (1 - tau) ** 2 * START + 2 * (1 - tau) * tau * P + tau**2 * goal


def posture_signs(n: int, k: int) -> np.ndarray:
    """sweep-B posture class k: joints 2..k+1 bend the opposite way (k=0: all +, identical to sweep A)."""
    s = np.ones(n)
    s[1:1 + k] = -1.0
    return s


def solve_start(n: int, s: np.ndarray) -> np.ndarray:
    """numeric start posture reaching START with bend-sign pattern s (sweep B)."""
    q = start_posture(n) * np.where(np.arange(n) == 0, 1.0, s)
    for _ in range(800):
        e = START - fk(q)
        J = jac(q)
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(2))
        q = q + Jp @ e + (np.eye(n) - Jp @ J) @ (-0.3 * posture_cost_grad(q, s))
        q = np.clip(q, -JLIM, JLIM)
    return q


def run_demo(env: ArmEnv, goal, side, margin, s=None, kn=5.0, lam=1e-2, q0=None):
    n = env.n
    s = np.ones(n) if s is None else s
    if q0 is None and np.any(s < 0):
        q0 = solve_start(n, s)
    obs = env.reset(goal, q0)
    ref = ee_reference(goal, side, margin)
    O, A, Q, X = [], [], [env.q], [env.ee()]
    for t in range(T_STEPS):
        q, x = env.q, env.ee()
        J = env.jac_mj()
        Jp = J.T @ np.linalg.inv(J @ J.T + lam**2 * np.eye(2))
        v = (ref[t + 1] - x) / DT
        qd = Jp @ v + (np.eye(n) - Jp @ J) @ (-kn * posture_cost_grad(q, s))
        m = np.abs(qd).max()
        if m > VMAX:
            qd = qd * (VMAX / m)
        qd = np.clip(qd, (-JLIM + 0.02 - q) / DT, (JLIM - 0.02 - q) / DT)   # soft joint-limit guard
        a = np.clip(qd / VMAX, -1, 1)
        O.append(obs)
        A.append(a.astype(np.float32))
        obs = env.step(a)
        Q.append(env.q)
        X.append(env.ee())
    return np.asarray(O, np.float32), np.asarray(A, np.float32), np.asarray(Q), np.asarray(X)


def jerk_ee(X):
    j = (X[3:] - 3 * X[2:-1] + 3 * X[1:-2] - X[:-3]) / DT**3
    return float(np.linalg.norm(j, axis=-1).mean())


def jerk_joint(A):
    qd = A * VMAX
    j = (qd[2:] - 2 * qd[1:-1] + qd[:-2]) / DT**2
    return float(np.linalg.norm(j, axis=-1).mean())


def side_of(X) -> int:
    """+1/-1 by sign of ee y where the path first crosses x = BAR_X (0 if never)."""
    idx = np.where((X[:-1, 0] < BAR_X) & (X[1:, 0] >= BAR_X))[0]
    if len(idx) == 0:
        return 0
    i = idx[0]
    w = (BAR_X - X[i, 0]) / max(X[i + 1, 0] - X[i, 0], 1e-9)
    return 1 if X[i, 1] + w * (X[i + 1, 1] - X[i, 1]) > 0 else -1


@dataclass
class ArmDemoSet:
    episodes: list[Episode]
    meta: dict
    q_traj: np.ndarray = field(default=None, repr=False)   # [N,T+1,n]
    ee_traj: np.ndarray = field(default=None, repr=False)  # [N,T+1,2]
    goals: np.ndarray = field(default=None, repr=False)    # [N,2]

    def __len__(self):
        return len(self.episodes)

    def chunks(self, H_p: int = 16) -> ChunkDataset:
        """dpm.data-compatible (obs_t, action chunk) dataset."""
        return make_chunk_dataset(self.episodes, H_p)


def jitter_q0(n: int, num: int, seed: int, sigma: float, mode: str = "full") -> np.ndarray:
    """D3 (ANALYSIS_PLAN 12): q0 = start_posture(n) + eps, eps ~ N(0, sigma^2 I) truncated to +-2 sigma, [num, n].
    Own RNG stream (seed + 777), so it never touches sample_tasks.

    mode 'full' (default): the above, unchanged.
    mode 'null' (RC3): draw the SAME eps, project it onto the null space of the ee-position Jacobian at the nominal
    posture (eps_null = (I - J^+ J) eps, J = jac(start_posture)), then re-solve with a few damped-least-squares IK
    steps (damping 1e-6) so that fk(q0) returns to START (error < 1e-4, in practice ~1e-9). q0 therefore differs from the
    nominal posture while the start ee stays at (0.7, 0). For n = 2 the null space is 0-dimensional, so eps_null = 0
    and q0 equals the nominal posture exactly (null mode degenerates to no jitter); D = 3 has a 1-dim null space."""
    if mode not in ("full", "null"):
        raise ValueError(mode)
    rng = np.random.default_rng(seed + 777)
    eps = np.clip(rng.normal(0.0, sigma, size=(num, n)), -2 * sigma, 2 * sigma)
    q_nom = start_posture(n)
    if mode == "full":
        return q_nom[None] + eps
    if n <= 2:
        return np.repeat(q_nom[None], num, 0)
    J = jac(q_nom)
    N = np.eye(n) - J.T @ np.linalg.inv(J @ J.T) @ J        # null-space projector at the nominal posture
    q = q_nom[None] + eps @ N.T
    for i in range(num):
        for _ in range(50):
            e = START - fk(q[i])
            if np.linalg.norm(e) < 1e-9:
                break
            Ji = jac(q[i])
            q[i] = q[i] + Ji.T @ np.linalg.solve(Ji @ Ji.T + 1e-6 * np.eye(2), e)
    return q


def generate_demos(n: int, num: int, seed: int = SEED_BASE, sweep: str = "A", q0_sigma: float = 0.0,
                   q0_mode: str = "full") -> ArmDemoSet:
    """Closed-loop IK demos for the n-link arm. sweep 'A': fixed 2 modes (side only). 'B' (prototype, see
    docs/S1_design.md): mode = side*(posture class+1), K(n)=min(n,4) classes. Quality stats go into .meta."""
    if sweep not in ("A", "B"):
        raise ValueError(sweep)
    t0 = time.perf_counter()
    env = ArmEnv(n)
    goals, sides, margin, code = sample_tasks(num, seed)
    K = 1 if sweep == "A" else min(n, 4)
    q0s = jitter_q0(n, num, seed, q0_sigma, q0_mode) if q0_sigma > 0 else None     # default off: q0 = nominal start
    eps, Qs, Xs = [], [], []
    st = {k: [] for k in ("success", "clr_ee", "clr_all", "jerk_ee", "jerk_joint", "max_dq", "limit_viol", "final_err", "posture")}
    for i in range(num):
        k = int(code[i] * K)
        O, A, Q, X = run_demo(env, goals[i], int(sides[i]), margin[i], posture_signs(n, k),
                                q0=None if q0s is None else q0s[i])
        ce, ca = clearance(Q)
        err = float(np.linalg.norm(X[-1] - goals[i]))
        ok = bool(err < GOAL_TOL and ce > 0 and side_of(X) == sides[i])
        eps.append(Episode(O, A, mode=int(sides[i]) * (k + 1)))
        Qs.append(Q); Xs.append(X)
        for key, val in zip(st, (ok, ce, ca, jerk_ee(X), jerk_joint(A), float(np.abs(np.diff(Q, axis=0)).max()),
                                 float(max(np.abs(Q).max() - JLIM, 0.0)), err, k)):
            st[key].append(val)
    dt_gen = time.perf_counter() - t0
    st = {k: np.asarray(v) for k, v in st.items()}
    meta = dict(n=n, num=num, seed=seed, sweep=sweep, D=n, dt=DT, T=T_STEPS, vmax=VMAX, jlim=JLIM,
                success_rate=float(st["success"].mean()), min_obstacle_dist_ee=float(st["clr_ee"].min()),
                min_obstacle_dist_links=float(st["clr_all"].min()), mean_min_dist_links=float(st["clr_all"].mean()),
                jerk_ee_mean=float(st["jerk_ee"].mean()), jerk_joint_mean=float(st["jerk_joint"].mean()),
                max_joint_step=float(st["max_dq"].max()), joint_limit_violation=float(st["limit_viol"].max()),
                final_err_mean=float(st["final_err"].mean()), gen_seconds=dt_gen, sec_per_demo=dt_gen / num,
                frac_mode_plus=float(np.mean([e.mode > 0 for e in eps])), per_demo=st)
    return ArmDemoSet(eps, meta, np.asarray(Qs), np.asarray(Xs), goals)


# ---------------------------------------------------------------- unimodality check
def bimodality_coeff(x: np.ndarray) -> float:
    """Sarle's bimodality coefficient (uniform=0.555, gaussian=0.333; > 0.555 suggests bimodal)."""
    m = len(x)
    if len(x) <= 3:
        return float("nan")
    z = (x - x.mean()) / (x.std() + 1e-12)
    sk, ku = (z**3).mean(), (z**4).mean() - 3
    return float((sk**2 + 1) / (ku + 3 * (m - 1) ** 2 / ((m - 2) * (m - 3))))


def unimodality_stats(ds: ArmDemoSet, npc: int = 3) -> dict:
    """Within each mode, joint-space trajectories flatten to z in R^{(T+1)n}. Per mode report
      r2_goal    : within-mode variance explained by a quadratic regression on the goal (one smooth manifold),
      bc_max     : max over top-npc PCs of the regression residuals of Sarle's bimodality coefficient,
      sep        : between-mode centroid distance / mean within-mode distance to the centroid (>> 1),
      resid_ratio: RMS residual / between-mode centroid distance.
    Unimodal <=> r2_goal high (>0.9), bc_max <~ 0.555 (uniform-like residuals ok) and sep >> 1."""
    modes = np.array([e.mode for e in ds.episodes])
    Z = ds.q_traj.reshape(len(ds), -1)
    out, cents = {}, {}
    for m in np.unique(modes):
        idx = modes == m
        z, g = Z[idx], ds.goals[idx]
        X = np.column_stack([np.ones(len(g)), g, g**2, g[:, :1] * g[:, 1:]])
        beta, *_ = np.linalg.lstsq(X, z, rcond=None)
        res = z - X @ beta
        r2 = 1 - (res**2).sum() / max(((z - z.mean(0)) ** 2).sum(), 1e-12)
        _, _, vt = np.linalg.svd(res - res.mean(0), full_matrices=False)
        sc = (res - res.mean(0)) @ vt[:npc].T
        bc = float(np.nanmax([bimodality_coeff(sc[:, k]) for k in range(sc.shape[1])] or [np.nan]))
        cents[m] = z.mean(0)
        out[int(m)] = dict(n=int(idx.sum()), r2_goal=float(r2), bc_max=float(bc),
                           within_rms=float(np.sqrt((res**2).sum(1).mean())),
                           within_dist=float(np.linalg.norm(z - z.mean(0), axis=1).mean()))
    ms = sorted(cents)
    if len(ms) >= 2:
        between = float(np.linalg.norm(cents[ms[0]] - cents[ms[-1]]))
        for m in ms:
            out[int(m)]["sep"] = between / max(out[int(m)]["within_dist"], 1e-12)
            out[int(m)]["resid_ratio"] = out[int(m)]["within_rms"] / max(between, 1e-12)
    return out
