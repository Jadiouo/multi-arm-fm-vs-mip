"""Tests for the N-arm testbed (dpm/narm.py, scripts/run_s2.py). Spec: .scratch/PLAN_narm_v2.md 2.2 (tests 1-7), 2.3, 2.4, 4, 7.2.
Lettering follows the M1 task: (a) N=1 bitwise equal to the first platform, (b) N=2 = two N=1, (c) coupling / independence,
(d) latched termination, (e) metrics by hand, (f) seed assertions, (g) sigma <-> end-effector RMS; then the runner (S4 sharing)."""
import importlib.util, json, math, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

from dpm import arm, arm_eval, narm
from dpm.arm import ArmEnv

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _cfg():
    arm_eval.set_config(0.16, 60)                     # the calibrated platform (bar_half 0.16, T 60)
    yield
    arm_eval.set_config(0.08, 60)


# ---------------------------------------------------------------- helpers
class Replay:
    """Open-loop scripted policy: actions [E,T,N*k]; call c returns steps 8c..8c+15 (the rollout executes the first 8)."""
    def __init__(self, actions):
        self.a = np.asarray(actions, np.float32)
        self.calls = 0

    def sample(self, obs, n=1, **kw):
        idx = np.minimum(np.arange(self.calls * 8, self.calls * 8 + 16), self.a.shape[1] - 1)
        self.calls += 1
        assert len(obs) == len(self.a)
        return self.a[:, idx]


class PerArm:
    """Block-diagonal policy: arm i's chunk depends only on arm i's own observation block (k+4 columns)."""
    def __init__(self, base, n_arms, k):
        self.p, self.N, self.k = base, n_arms, k

    def sample(self, obs, n=1, **kw):
        D = self.k + 4
        return np.concatenate([self.p.sample(obs[:, i * D:(i + 1) * D], 1) for i in range(self.N)], -1)


class CrossArm:
    """Arm 0's chunk is the base policy's applied to arm 1's observation block (cross-arm dependence); other arms block-diagonal."""
    def __init__(self, base, n_arms, k):
        self.p, self.N, self.k = base, n_arms, k

    def sample(self, obs, n=1, **kw):
        D = self.k + 4
        blocks = [self.p.sample(obs[:, i * D:(i + 1) * D], 1) for i in range(self.N)]
        blocks[0] = self.p.sample(obs[:, D:2 * D], 1)
        return np.concatenate(blocks, -1)


def expert_actions(k, goal, side, margin, q0=None, T=60):
    env = ArmEnv(k)
    O, A, Q, X = arm.run_demo(env, np.asarray(goal, float), side, margin, arm.posture_signs(k, 0), q0=q0)
    return A, X


def retreat_actions(k, goal, side, margin):
    """Expert actions up to the first step the ee is within GOAL_TOL of the goal (ts), then feedback actions that drive the ee back
    to (0.72, 0) (through the bar) for the remaining steps. Returns (actions [T,k], ts)."""
    A, X = expert_actions(k, goal, side, margin)
    ts = int(np.argmax(np.linalg.norm(X[1:] - np.asarray(goal), axis=1) < arm.GOAL_TOL))
    env = ArmEnv(k)
    env.reset(np.asarray(goal, float))
    out = A.copy()
    for t in range(arm.T_STEPS):
        if t <= ts:
            a = A[t]
        else:
            J = env.jac_mj()
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(2))
            a = np.clip(Jp @ (np.array([0.72, 0.0]) - env.ee()) / arm.DT / arm.VMAX, -1, 1).astype(np.float32)
        out[t] = a
        env.step(a)
    return out, ts


def scripted_set(k):
    """4 episodes of one arm: expert success, expert through the bar (collision, then still reaches the goal), zeros (timeout),
    success followed by a retreat through the bar. Returns (goals [4,2], actions [4,T,k], ts of the retreat episode)."""
    g = np.array([[0.90, 0.0], [0.90, 0.02], [0.90, 0.0], [0.90, -0.01]])
    a0, _ = expert_actions(k, g[0], 1, 0.06)
    a1, _ = expert_actions(k, g[1], -1, -arm.BAR_HALF)           # reference passes through the bar's centre
    a2 = np.zeros_like(a0)
    a3, ts = retreat_actions(k, g[3], -1, 0.06)
    return g, np.stack([a0, a1, a2, a3]), ts


def tiny_bc(k, N=1, steps=200, n_demos=30, seed=3):
    from dpm.policies import POLICIES
    ds = narm.generate_demos(N, k, n_demos, 245001, "C0").chunks(arm_eval.H_P)
    pol = POLICIES["BC-MLP"](steps=steps, seed=seed, hidden=64)
    pol.fit(ds)
    return pol


ARM_KEYS = ("event", "t_event", "success", "collided", "cross_y", "side", "fail_type", "jlim_hit", "start_xy", "goal",
            "post_event_drift", "n_latched")


def _eq(a, b):
    return np.array_equal(a, b, equal_nan=True)


# ================================================================ (a) N = 1 equals the first platform, bit for bit
@pytest.mark.parametrize("k,sigma,mode", [(3, 0.0, "full"), (8, 0.02, "full"), (5, 0.03, "null")])
def test_a_n1_demos_q0_and_expert_success_bitwise(k, sigma, mode):
    seed = 245007
    ref = arm.generate_demos(k, 12, seed, "A", q0_sigma=sigma, q0_mode=mode)
    new = narm.generate_demos(1, k, 12, seed, "C0", q0_sigma=sigma, q0_mode=mode)
    assert _eq(ref.goals, new.goals[:, 0]) and _eq(ref.q_traj, new.q_traj[:, 0]) and _eq(ref.ee_traj, new.ee_traj[:, 0])
    for a, b in zip(ref.episodes, new.episodes):
        assert _eq(a.obs, b.obs) and _eq(a.act, b.act) and a.mode == b.mode
        assert a.obs.dtype == b.obs.dtype == np.float32
    assert ref.meta["success_rate"] == new.meta["success_rate"] == float(new.ok.mean())
    cr, cn = ref.chunks(arm_eval.H_P), new.chunks(arm_eval.H_P)
    assert _eq(cr.obs, cn.obs) and _eq(cr.act, cn.act)
    if sigma > 0:                                                      # the q0 the runner would use for evaluation
        assert _eq(arm.jitter_q0(k, 12, seed, sigma, mode), new.q0[:, 0])
    else:
        assert new.q0 is None
    # C1 with one arm is C0 with one arm
    c1 = narm.generate_demos(1, k, 12, seed, "C1", q0_sigma=sigma, q0_mode=mode)
    assert _eq(c1.q_traj, new.q_traj) and _eq(c1.sides, new.sides)


def test_a_n1_expert_side_matches_first_platform():
    ref = arm.generate_demos(4, 20, 245011, "A")
    new = narm.generate_demos(1, 4, 20, 245011, "C0")
    assert [arm.side_of(X) for X in ref.ee_traj] == list(new.side_obs[:, 0])


@pytest.mark.parametrize("method", ["BC-MLP", "FlowMatching"])
def test_a_n1_rollout_equals_arm_eval_rollout_trained_policy(method):
    import torch
    from dpm.policies import POLICIES
    k, E = 3, 10
    sigma = 0.03
    ds = narm.generate_demos(1, k, 40, 245001, "C0", q0_sigma=sigma).chunks(arm_eval.H_P)
    pol = POLICIES[method](steps=300, seed=1, hidden=64)
    pol.fit(ds)
    ed = narm.generate_demos(1, k, E, 175500, "C0", q0_sigma=sigma)
    goals, q0s = ed.goals, ed.q0
    torch.manual_seed(7)
    ref = arm_eval.rollout(pol, k, goals[:, 0], q0s=q0s[:, 0], detail=True, episode_log=True)
    torch.manual_seed(7)
    new = narm.rollout_narm(pol, 1, k, goals, q0s=q0s)
    for key in ("success", "collision", "timeout"):
        assert ref[key] == new[key]
    a, el = new["arms"], ref["ep_log"]
    assert list(a["success"][:, 0].astype(int)) == ref["success_each"]
    assert _eq(a["cross_y"][:, 0], el["cross_y"]) and _eq(a["fail_type"][:, 0], el["fail_type"])
    assert _eq(a["jlim_hit"][:, 0], el["jlim_hit"]) and _eq(a["start_xy"][:, 0], el["start_xy"])


def test_a_n1_rollout_equals_arm_eval_rollout_scripted_all_event_types():
    k = 3
    g, A, ts = scripted_set(k)
    pol = Replay(A)
    ref = arm_eval.rollout(Replay(A), k, g, detail=True, episode_log=True)
    new = narm.rollout_narm(pol, 1, k, g[:, None])
    assert list(new["arms"]["event"][:, 0]) == [1, 2, 0, 1]            # success / collision / timeout / success
    assert [ref["success"], ref["collision"], ref["timeout"]] == [new["success"], new["collision"], new["timeout"]]
    assert list(new["arms"]["success"][:, 0].astype(int)) == ref["success_each"]
    assert _eq(new["arms"]["cross_y"][:, 0], ref["ep_log"]["cross_y"]) and _eq(new["arms"]["fail_type"][:, 0], ref["ep_log"]["fail_type"])


def test_a_n1_probe_equals_arm_eval_probe():
    from dpm.policies import POLICIES
    k = 3
    ds = narm.generate_demos(1, k, 30, 245001, "C0").chunks(arm_eval.H_P)
    for m in ("BC-MLP", "FlowMatching"):
        import torch
        pol = POLICIES[m](steps=50, seed=1, hidden=32)
        pol.fit(ds)
        torch.manual_seed(5)
        ref = arm_eval.probe(pol, k, 20)
        torch.manual_seed(5)
        new = narm.probe_narm(pol, 1, k, 20)
        assert new.shape == (1, 20) and _eq(ref, new[0])


# ================================================================ (h) 16-step probe (plan 5.5): extra columns, nothing else changes
def test_h_probe16_expert_precheck_c0_and_c1_pass_at_first_platform_bar():
    arm_eval.set_config(0.08, 60)                                      # the first platform's bar; at 0.16 the pre-check fails (next test)
    for k in (3, 8):
        r = narm.probe16_expert(k, 200)
        assert r["acc"] >= 0.95 and r["passed"] and r["n"] == 200 and r["acc_top"] >= 0.95 and r["acc_bottom"] >= 0.95
    for coupling in ("C0", "C1"):                                      # the task sets of an N = 2 cell (sides as the coupling assigns them)
        goals, sides, margins = narm.sample_arm_tasks(200, 131000, 2, coupling)
        assert (sides[:, 0] == sides[:, 1]).all() == (coupling == "C1")
        for i in range(2):
            r = narm.probe16_expert(4, 200, sides[:, i], margins[:, i])
            assert r["acc"] >= 0.95 and r["passed"], (coupling, i, r["acc"])


def test_h_probe16_expert_precheck_passes_at_calibrated_bar_with_fixed_mid_band():
    assert narm.PROBE16_MID_HALF == 0.065                              # fixture: bar_half 0.16, T 60
    mins = {}
    for k in (2, 8, 32):
        r = narm.probe16_expert(k, 200)
        mins[k] = float(np.abs(r["y16"]).min())
        assert r["acc"] >= 0.95 and r["passed"], (k, r["acc"])
        assert mins[k] - narm.PROBE16_MID_HALF > 0.03, (k, mins[k])    # not hugging the band edge
    for coupling in ("C0", "C1"):
        goals, sides, margins = narm.sample_arm_tasks(200, 131000, 2, coupling)
        for i in range(2):
            r = narm.probe16_expert(2, 200, sides[:, i], margins[:, i])
            assert r["acc"] >= 0.95 and np.abs(r["y16"]).min() - narm.PROBE16_MID_HALF > 0.03, (coupling, i, r["acc"])
    print("expert min|y16| per k:", mins)


def test_h_probe16_not_reported_when_precheck_fails():
    r = dict(acc=0.5, acc_top=0.5, acc_bottom=0.5, passed=False, n=40)
    f = narm.probe16_fields(np.array([[0.3, -0.3, 0.0]]), r)
    assert f["probe16_mid_half"] == narm.PROBE16_MID_HALF
    assert f["probe16_expert_pass"] is False and f["probe16_expert_acc"] == r["acc"]
    for key in ("probe16_mid_arm", "probe16_top_arm", "probe16_bottom_arm", "probe16_mid", "probe16_all_same_side"):
        assert f[key] is None, key
    assert f["probe16_y"] == [[0.3, -0.3, 0.0]]                        # raw y kept for audit


def test_h_probe16_fields_hand_example_and_class_boundaries():
    arm_eval.set_config(0.08, 60)
    h = narm.PROBE16_MID_HALF
    assert list(narm.probe16_class(np.array([h, -h, h - 1e-9, -h + 1e-9, 0.0, 0.5]))) == [1, -1, 0, 0, 0, 1]   # same as classify_y
    y = np.array([[0.2, -0.2, 0.0, 0.2], [0.2, 0.2, 0.0, -0.2]])
    ex = dict(acc=1.0, acc_top=1.0, acc_bottom=1.0, passed=True, n=1000)
    f = narm.probe16_fields(y, ex)
    assert f["probe16_mid_arm"] == [0.25, 0.25] and f["probe16_top_arm"] == [0.5, 0.5] and f["probe16_bottom_arm"] == [0.25, 0.25]
    assert f["probe16_mid"] == 0.25 and f["probe16_all_same_side"] == 0.25 and f["probe16_expert_pass"] is True
    c = arm_eval.classify_y(y[0])                                      # per-arm shares agree with the first platform's classifier
    assert (c["probe_top"], c["probe_mid"], c["probe_bottom"]) == (0.5, 0.25, 0.25)


def test_h_probe16_narm_n1_is_the_end_y_after_16_actions_of_the_same_chunks():
    import torch
    k = 3
    pol = tiny_bc(k, 1, steps=30)
    torch.manual_seed(5)
    y = narm.probe16_narm(pol, 1, k, 10)
    torch.manual_seed(5)
    ch = pol.sample(ArmEnv(k).reset(arm_eval.PROBE_GOAL)[None], 10)[0]
    env = ArmEnv(k)
    ref = []
    for c in ch:
        env.reset(arm_eval.PROBE_GOAL)
        for t in range(16):
            env.step(c[t])
        ref.append(env.ee()[1])
    assert y.shape == (1, 10) and np.allclose(y[0], ref, atol=0, rtol=0) and np.isfinite(y).all()


def test_h_probe16_deterministic_policy_gives_only_0_or_1_per_arm_and_n_entries():
    from dpm.policies import POLICIES
    arm_eval.set_config(0.08, 60)
    k, N = 3, 3
    ds = narm.generate_demos(N, k, 30, 245001, "C0").chunks(arm_eval.H_P)
    pol = POLICIES["MIP"](steps=40, seed=2, hidden=32)
    pol.fit(ds)
    y = narm.probe16_narm(pol, N, k, 12)
    assert y.shape == (N, 12) and all(len(set(row)) == 1 for row in y)       # MIP is deterministic: one value per arm
    f = narm.probe16_fields(y, narm.probe16_expert(k, 20))
    assert f["probe16_expert_pass"] and f["probe16_n"] == 12
    for key in ("probe16_mid_arm", "probe16_top_arm", "probe16_bottom_arm"):
        assert len(f[key]) == N and all(v in (0.0, 1.0) for v in f[key]), key
    assert all(abs(a + b + c - 1.0) < 1e-12 for a, b, c in zip(f["probe16_mid_arm"], f["probe16_top_arm"], f["probe16_bottom_arm"]))
    assert f["probe16_all_same_side"] in (0.0, 1.0) and 0.0 <= f["probe16_mid"] <= 1.0


def _compare_rows(r1, r2, skip_extra=()):
    skip = {"git_sha", "git_dirty", "argv", "torch_version"}
    n = []
    for key, v in r1.items():
        if key in skip or key.startswith("secs") or key.startswith("t_"):
            continue
        assert key in r2, key
        w = r2[key]
        assert v == w or (isinstance(v, float) and math.isnan(v) and math.isnan(w)), (key, v, w)
        n.append(key)
    return n


@pytest.mark.parametrize("jit", [0.0, 0.02])
def test_a_n1_runner_rows_equal_run_s1_rows(jit):
    """Whole cell: demos -> short training -> latched eval -> probe -> MMD, N = 1, two methods with the run_s1 settings; every key
    of the run_s1 row is present in the run_s2 row with the same value (only timings / provenance excluded)."""
    s1, s2 = _load("run_s1"), _load("run_s2")
    base = ["--tag", "t", "--n_demos", "4", "--seeds", "1", "--train_base", "107000", "--eval_base", "107500", "--steps", "25",
            "--eval_eps", "6", "--probe_n", "8", "--bar_half", "0.16", "--mmd", "--act_norm", "zscore", "--width", "48"]
    sys_argv = sys.argv
    try:
        sys.argv = ["run_s1", *base, "--links", "3"] + (["--q0_jitter", str(jit), "--q0_jitter_train"] if jit else [])
        o1 = vars(s1.parse())
    finally:
        sys.argv = sys_argv
    o2 = vars(s2.parse([*base, "--configs", "1x3"] + (["--sigma_train", str(jit), "--sigma_eval", str(jit)] if jit else [])))
    rows1 = [r for r, _ in s1.compute_group((o1, 3, 4, 0, ["MIP", "FlowMatching"]))]
    rows2 = [r for r, _ in s2.compute_group((o2, 1, 3, 4, 0, ["MIP", "FlowMatching"]))]
    assert len(rows1) == len(rows2) == 2
    for a, b in zip(rows1, rows2):
        cmp = _compare_rows(a, b)
        for key in ("success", "collision", "timeout", "norm_success", "expert_success", "demo_success", "probe_y", "probe_mid_ci",
                    "probe_top", "mmd", "loss_curve", "final_loss", "n_params", "n_chunks", "q0_jitter", "seed", "eval_seed", "demo_seed"):
            assert key in cmp, key
        assert b["n_arms"] == 1 and b["coupling"] == "C0" and b["D"] == 3
        # the comparison above is run_s1 keys -> run_s2 (one-directional): the 16-step probe columns exist only in run_s2 and
        # may not change any run_s1 key; probe16 does not exist in run_s1 rows, so there is nothing to exclude.
        assert not any(key.startswith("probe16_") for key in a)
        assert {"probe16_mid_arm", "probe16_expert_acc", "probe16_expert_pass", "probe16_all_same_side", "probe16_y"} <= set(b)
        assert len(b["probe16_y"]) == 1 and len(b["probe16_y"][0]) == 8


# ================================================================ (b) N = 2 with fixed policy outputs = two N = 1 rollouts
def _arms_equal(a, i, b, j=0):
    for key in ARM_KEYS:
        if key == "n_latched":                                         # per episode, not per arm
            continue
        assert _eq(a[key][:, i], b[key][:, j]), key


def test_b_n2_block_diagonal_trained_policy_equals_two_n1():
    k, E, seed = 3, 12, 175500
    base = tiny_bc(k)
    goals, sides, margins = narm.sample_arm_tasks(E, seed, 2, "C0")
    q0s = narm.sample_arm_q0(k, E, seed, 2, 0.04)
    # arm 1's tasks are the N = 1 tasks of seed + 1,000,000
    g1, _, _ = narm.sample_arm_tasks(E, seed + 1_000_000, 1, "C0")
    assert _eq(goals[:, 1], g1[:, 0])
    r2 = narm.rollout_narm(PerArm(base, 2, k), 2, k, goals, q0s=q0s, record_traj=True)
    ra = narm.rollout_narm(base, 1, k, goals[:, :1], q0s=q0s[:, :1], record_traj=True)
    rb = narm.rollout_narm(base, 1, k, goals[:, 1:], q0s=q0s[:, 1:], record_traj=True)
    _arms_equal(r2["arms"], 0, ra["arms"])
    _arms_equal(r2["arms"], 1, rb["arms"])
    assert _eq(r2["traj"][:, 0], ra["traj"][:, 0]) and _eq(r2["traj"][:, 1], rb["traj"][:, 0])
    assert len(np.unique(r2["arms"]["t_event"])) > 3 and not _eq(r2["traj"][:, 0], r2["traj"][:, 1])     # not a vacuous comparison
    # (BC regresses to the mean of the two sides and collides; event-type diversity is covered by the scripted test below)


def test_b_n2_scripted_success_and_collision_equals_two_n1():
    k = 3
    g, A, ts = scripted_set(k)
    # episodes: (success, collision), (collision, timeout), (timeout, retreat), (retreat, success)
    order = [(0, 1), (1, 2), (2, 3), (3, 0)]
    goals = np.stack([np.stack([g[i], g[j]]) for i, j in order])
    acts = np.concatenate([np.stack([A[i] for i, _ in order]), np.stack([A[j] for _, j in order])], -1)
    r2 = narm.rollout_narm(Replay(acts), 2, k, goals, record_traj=True)
    ra = narm.rollout_narm(Replay(acts[..., :k]), 1, k, goals[:, :1], record_traj=True)
    rb = narm.rollout_narm(Replay(acts[..., k:]), 1, k, goals[:, 1:], record_traj=True)
    _arms_equal(r2["arms"], 0, ra["arms"]); _arms_equal(r2["arms"], 1, rb["arms"])
    assert _eq(r2["traj"][:, 0], ra["traj"][:, 0]) and _eq(r2["traj"][:, 1], rb["traj"][:, 0])
    assert r2["arms"]["event"].tolist() == [[1, 2], [2, 0], [0, 1], [1, 1]]


def test_b_detector_has_power_cross_arm_dependence_changes_arm0():
    """Plan test 4: if arm 0's action depends on arm 1's observation, changing arm 1's start changes arm 0's result; for a
    block-diagonal policy it does not. Without this the equality in (b) would not prove independence."""
    k, E = 3, 8
    base = tiny_bc(k)
    goals, _, _ = narm.sample_arm_tasks(E, 175500, 2, "C0")
    qa = narm.sample_arm_q0(k, E, 175500, 2, 0.04)
    qb = qa.copy()
    qb[:, 1] = narm.sample_arm_q0(k, E, 175999, 2, 0.04)[:, 1]            # only arm 1's start differs
    diag = [narm.rollout_narm(PerArm(base, 2, k), 2, k, goals, q0s=q, record_traj=True)["traj"][:, 0] for q in (qa, qb)]
    cross = [narm.rollout_narm(CrossArm(base, 2, k), 2, k, goals, q0s=q, record_traj=True)["traj"][:, 0] for q in (qa, qb)]
    assert _eq(diag[0], diag[1])
    assert not np.allclose(cross[0], cross[1])


# ================================================================ (c) coupling, independence, seed derivation
def test_c_seed_derivation_arm0_is_first_platform_arm_i_offset():
    num, seed = 40, 245003
    goals, sides, margins = narm.sample_arm_tasks(num, seed, 4, "C0")
    for i in range(4):
        g, s, m, _ = arm.sample_tasks(num, seed + 1_000_000 * i)
        assert _eq(goals[:, i], g) and _eq(sides[:, i], s) and _eq(margins[:, i], m)
    q0 = narm.sample_arm_q0(5, num, seed, 4, 0.02)
    for i in range(4):
        assert _eq(q0[:, i], arm.jitter_q0(5, num, seed + 1_000_000 * i, 0.02))
    assert narm.arm_seed(seed, 0) == seed and narm.arm_seed(seed, 3) == seed + 3_000_000
    assert narm.sample_arm_q0(5, num, seed, 4, 0.0) is None


@pytest.mark.parametrize("N", [2, 4, 8])
def test_c_c1_sides_identical_and_balanced_c0_balanced_each(N):
    num = 3200
    _, s1, _ = narm.sample_arm_tasks(num, 245011, N, "C1")
    assert (s1 == s1[:, :1]).all()                                     # all arms: the same side, every episode
    assert s1[:, 0].sum() == 0                                         # ... and the common side is exactly balanced
    _, s0, _ = narm.sample_arm_tasks(num, 245011, N, "C0")
    assert (s0.sum(0) == 0).all()                                      # each arm exactly 50/50
    assert _eq(s0[:, 0], s1[:, 0])                                     # arm 0 identical in C0 and C1 (and the first platform)
    assert _eq(s0[:, 0], arm.sample_tasks(num, 245011)[1])
    if N > 1:
        agree = (s0[:, 0] == s0[:, 1]).mean()
        assert abs(agree - 0.5) < 4.0 / np.sqrt(num)                   # C0: independent, not coupled


def test_c_c0_arms_independent_multiple_comparison_threshold():
    """Pairwise |r| of goal x, goal y and side over all arm pairs (N = 8: 28 pairs x 3 = 84 tests, n = 3200). Threshold from the
    Bonferroni critical value for family-wise 1% (|z| = 3.85, |r| = 0.068 at n = 3200, slightly stricter than the P0 threshold 0.07 = 3.96 sigma), not 1.96/sqrt(n)."""
    from scipy.stats import norm
    num, N = 3200, 8
    zcrit = norm.isf(0.01 / 2 / (3 * N * (N - 1) // 2))
    thr = zcrit / np.sqrt(num)
    assert 0.066 < thr <= 0.07                                        # = 3.85 sigma, just inside the P0 threshold 0.07
    for seed in (245011, 245023):
        goals, sides, _ = narm.sample_arm_tasks(num, seed, N, "C0")
        feats = [goals[..., 0], goals[..., 1], sides.astype(float)]
        for F in feats:
            C = np.corrcoef(F.T)
            off = np.abs(C[np.triu_indices(N, 1)])
            assert off.max() < thr, (seed, off.max(), thr)
    # the same statistic on C1 sides is exactly 1 (so the test could fail)
    _, s1, _ = narm.sample_arm_tasks(num, 245011, N, "C1")
    assert np.corrcoef(s1.astype(float).T)[0, 1] == pytest.approx(1.0)
    # goals are independent across arms in C1 too (only the side is shared)
    g1, _, _ = narm.sample_arm_tasks(num, 245011, N, "C1")
    assert np.abs(np.corrcoef(g1[..., 0].T)[np.triu_indices(N, 1)]).max() < thr


def test_c_c1_demos_follow_the_common_side_and_expert_pairs_are_consistent():
    d = narm.generate_demos(4, 4, 30, 245005, "C1")
    assert (d.sides == d.sides[:, :1]).all()
    assert d.ok.all()                                                  # expert success (reached, no bar, commanded side)
    assert (d.side_obs == d.sides).all()                               # the realised side equals the commanded one
    m = narm.arm_metrics(d.ok, d.side_obs, "C1")
    assert m["s_arm"] == m["s_pair"] == m["s_joint"] == 1.0 and m["kappa"] == 1.0
    d0 = narm.generate_demos(4, 4, 30, 245005, "C0")
    assert not (d0.sides == d0.sides[:, :1]).all()
    m0 = narm.arm_metrics(d0.ok, d0.side_obs, "C0")
    assert m0["kappa"] < 1.0 and m0["s_pair"] == 1.0                   # C0 pairs need no common side; the expert's s_pair is 1 as well


# ================================================================ (d) latched termination
def test_d_success_is_latched_even_if_the_arm_later_goes_back_through_the_bar():
    k = 3
    g, A, ts = scripted_set(k)
    i = 3                                                              # success at step ts, then retreat through the bar
    r = narm.rollout_narm(Replay(A[i:i + 1]), 1, k, g[i:i + 1][:, None], record_traj=True)
    a = r["arms"]
    assert a["event"][0, 0] == 1 and a["success"][0, 0] and not a["collided"][0, 0] and a["fail_type"][0, 0] == 0
    assert a["t_event"][0, 0] == ts and ts < arm.T_STEPS - 10
    tr = r["traj"][0, 0]
    later = [arm_eval.segment_hits_bar(tr[t], tr[t + 1]) for t in range(ts + 1, arm.T_STEPS)]
    assert any(later)                                                  # without the latch this arm would have recorded a collision
    assert np.linalg.norm(tr[-1] - g[i]) > arm.GOAL_TOL               # it is no longer at the goal at T, still a success
    assert a["post_event_drift"][0, 0] > 0.05
    # the trajectory is the one of an arm that is never terminated: replay the same actions on a bare env
    env = ArmEnv(k); env.reset(g[i]); ref = [env.ee()]
    for t in range(arm.T_STEPS):
        env.step(A[i][t]); ref.append(env.ee())
    assert _eq(np.array(ref), tr)


def test_d_collision_is_latched_even_if_the_arm_reaches_the_goal_afterwards():
    k = 3
    g, A, _ = scripted_set(k)
    r = narm.rollout_narm(Replay(A[1:2]), 1, k, g[1:2][:, None], record_traj=True)
    a = r["arms"]
    assert a["event"][0, 0] == 2 and a["collided"][0, 0] and not a["success"][0, 0] and a["fail_type"][0, 0] == 1
    tr = r["traj"][0, 0]
    assert np.linalg.norm(tr[-1] - g[1]) < arm.GOAL_TOL               # the arm ends at the goal; the first event still decides
    assert a["side"][0, 0] == 0                                        # a collided arm has no defined side
    assert a["t_event"][0, 0] < 40


def test_d_timeout_and_all_arms_stepped_to_T_policy_replans_every_8():
    k = 3
    g, A, ts = scripted_set(k)
    pol = Replay(A[[1, 1, 1]][:, :, :])                                # all three episodes collide early
    r = narm.rollout_narm(pol, 1, k, g[[1, 1, 1]][:, None], record_traj=True)
    assert pol.calls == 8                                              # T = 60: 8 policy calls although every arm latched at ~step 25
    assert (r["arms"]["t_event"] < 40).all()
    pol0 = Replay(A[2:3])
    r0 = narm.rollout_narm(pol0, 1, k, g[2:3][:, None])
    a = r0["arms"]
    assert a["event"][0, 0] == 0 and a["t_event"][0, 0] == -1 and a["fail_type"][0, 0] == 2 and a["side"][0, 0] == 0
    assert a["post_event_drift"][0, 0] == 0 and a["n_latched"][0] == 0 and r0["timeout"] == 1.0


def test_d_one_arm_latching_does_not_change_the_other_arm_and_counts_latched():
    k = 3
    g, A, ts = scripted_set(k)
    goals = np.stack([g[0], g[3]])[None]                               # arm 0 succeeds at ~46, arm 1 succeeds at ts then retreats
    acts = np.concatenate([A[0][None], A[3][None]], -1)
    r = narm.rollout_narm(Replay(acts), 2, k, goals, record_traj=True)
    a = r["arms"]
    assert a["event"][0].tolist() == [1, 1] and a["n_latched"][0] == 2
    solo = narm.rollout_narm(Replay(A[0][None]), 1, k, g[0][None, None], record_traj=True)
    assert _eq(solo["traj"][0, 0], r["traj"][0, 0]) and solo["arms"]["t_event"][0, 0] == a["t_event"][0, 0]


def test_d_side_is_the_sign_of_cross_y_for_non_colliding_arms():
    k = 3
    g, A, _ = scripted_set(k)
    r = narm.rollout_narm(Replay(A[[0, 3]]), 1, k, g[[0, 3]][:, None])
    a = r["arms"]
    assert a["side"][:, 0].tolist() == [1, -1]                         # sides were commanded +1 and -1
    assert (np.sign(a["cross_y"][:, 0]) == a["side"][:, 0]).all()


# ================================================================ (e) metrics on hand-computed examples
def _tile(x, reps):
    return np.tile(np.asarray(x), (reps, 1))


def test_e_c0_example_s_arm_s_joint_s_pair_R():
    S = np.array([[1, 1, 1], [1, 0, 1], [0, 0, 1], [1, 1, 0]], bool)
    side = np.where(S, 1, 0)
    m = narm.arm_metrics(S, side, "C0")                                # E = 4: prod(p) * E = 1.125 < 5 -> R undefined
    assert m["p_arm"] == [0.75, 0.5, 0.75] and m["s_arm"] == pytest.approx(8 / 12)
    assert m["s_joint"] == 0.25 and m["s_pair"] == pytest.approx(3 / 8)   # pairs (0,1): 2 of 4, (1,2): 1 of 4
    assert m["R"] is None
    S5 = _tile(S, 5)                                                   # E = 20: prod(p) * E = 5.625 >= 5
    m5 = narm.arm_metrics(S5, np.where(S5, 1, 0), "C0")
    assert m5["R"] == pytest.approx(0.25 / (0.75 * 0.5 * 0.75))
    assert m5["s_arm"] == pytest.approx(m["s_arm"]) and m5["s_pair"] == pytest.approx(3 / 8)
    # C0 ignores sides entirely: scrambling the (defined) sides changes nothing
    sc = np.where(S5, np.where(np.arange(20)[:, None] % 2 == 0, 1, -1), 0)
    assert narm.arm_metrics(S5, sc, "C0")["s_pair"] == pytest.approx(3 / 8)


def test_e_c1_example_s_pair_needs_same_side_kappa_n_elig():
    S = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 0, 1]], bool)
    side = np.array([[1, 1, 1], [1, -1, 1], [-1, -1, 0], [1, 0, 1]])
    m = narm.arm_metrics(S, side, "C1")
    # pairs: e0 -> 2 ones; e1 -> sides differ -> 0; e2 -> (0,1) same side -> 1, (1,2) arm 2 failed -> 0; e3 -> 0
    assert m["s_pair"] == pytest.approx(3 / 8) and m["s_joint"] == 0.25
    assert m["s_arm"] == pytest.approx(10 / 12)                        # s_arm does not see the side rule at all
    assert m["n_elig"] == 2 and m["kappa"] is None and m["R"] is None  # n_elig < 30 -> NA; R is a C0 quantity
    S15, sd15 = _tile(S, 15), _tile(side, 15)                          # n_elig = 30 -> kappa defined: e0 same, e1 not -> 0.5
    m15 = narm.arm_metrics(S15, sd15, "C1")
    assert m15["n_elig"] == 30 and m15["kappa"] == pytest.approx(0.5)
    assert m15["s_pair"] == pytest.approx(3 / 8)
    # same success matrix under C0: s_pair counts both-arms-success pairs only (e0 2, e1 2, e2 1, e3 0)
    assert narm.arm_metrics(S, side, "C0")["s_pair"] == pytest.approx(5 / 8)


def test_e_undefined_side_is_never_a_consistent_pair_and_n2_pair_equals_joint():
    S = np.ones((6, 2), bool)
    side = np.array([[1, 1], [-1, -1], [1, -1], [1, 0], [0, 0], [-1, -1]])
    for c in ("C0", "C1"):
        m = narm.arm_metrics(S, side, c)
        assert m["s_pair"] == m["s_joint"]                             # N = 2: one pair per episode
    m1 = narm.arm_metrics(S, side, "C1")
    assert m1["s_pair"] == pytest.approx(3 / 6)                        # (1,1), (-1,-1), (-1,-1); the 0s are not consistent
    assert narm.arm_metrics(S, side, "C0")["s_pair"] == 1.0
    assert narm.arm_metrics(S[:, :1], side[:, :1], "C0")["s_pair"] is None   # N = 1: no pair


def test_e_kappa_fixed_side_policy_is_one_and_independent_policy_is_half_per_pair():
    rng = np.random.default_rng(0)
    E = 4000
    S = np.ones((E, 2), bool)
    fixed = np.ones((E, 2), int)
    assert narm.arm_metrics(S, fixed, "C1")["kappa"] == 1.0           # "always go up" policy: kappa = 1 ...
    assert narm.arm_metrics(S, fixed, "C1")["s_pair"] == 1.0          # ... and, with a common commanded side, fully consistent pairs
    ind = rng.choice([-1, 1], size=(E, 2))
    assert narm.arm_metrics(S, ind, "C1")["kappa"] == pytest.approx(0.5, abs=0.03)   # 2^(1-N), N = 2


def test_e_normalise_Q_floor_and_truncation():
    m = dict(n_arms=1, E=300, s_arm=0.45, s_pair=None, s_joint=0.0)
    ex = dict(s_arm=0.9, s_pair=None, s_joint=1.0)
    n = narm.normalise(m, ex)
    assert n["norm_s_arm"] == pytest.approx(0.5) and n["norm_s_pair"] is None
    # floor 0.5/E on s_joint: Q with zero joint successes (v2 section 4: 0.002 / 0.041 / 0.202 / 0.45 for N = 1 / 2 / 4 / 8)
    for N, want in ((1, 0.00167), (2, 0.0408), (4, 0.2020), (8, 0.4505)):
        q = narm.normalise(dict(n_arms=N, E=300, s_arm=0, s_pair=0, s_joint=0.0), dict(s_arm=1, s_pair=1, s_joint=1.0))["Q"]
        assert q == pytest.approx(want, abs=1e-3)
    q = narm.normalise(dict(n_arms=2, E=300, s_arm=0.5, s_pair=0.3, s_joint=0.25), dict(s_arm=1, s_pair=1, s_joint=0.95))
    assert q["Q"] == pytest.approx((0.25 / 0.95) ** 0.5)
    # s~ > 1 (policy luckier than the expert on the same tasks) is stored as is and clipped for the AUC
    assert narm.truncate01(1.07) == (1.0, True, pytest.approx(0.07))
    assert narm.truncate01(0.4) == (0.4, False, 0.0)
    assert narm.truncate01(-0.02)[:2] == (0.0, True)
    assert narm.truncate01(None)[0] is None and math.isnan(narm.truncate01(float("nan"))[0])


def test_e_metrics_from_a_real_rollout_match_the_event_arrays():
    k = 3
    g, A, _ = scripted_set(k)
    goals = np.stack([np.stack([g[i], g[j]]) for i, j in [(0, 1), (3, 0), (2, 0), (0, 0)]])
    acts = np.concatenate([np.stack([A[i] for i in (0, 3, 2, 0)]), np.stack([A[j] for j in (1, 0, 0, 0)])], -1)
    r = narm.rollout_narm(Replay(acts), 2, k, goals)
    a = r["arms"]
    assert a["event"].tolist() == [[1, 2], [1, 1], [0, 1], [1, 1]]
    m = narm.arm_metrics(a["success"], a["side"], "C1")
    assert m["s_arm"] == pytest.approx(6 / 8) and r["success"] == m["s_arm"]
    assert r["collision"] == pytest.approx(1 / 8) and r["timeout"] == pytest.approx(1 / 8)
    # e1: arm0 side is -1 (retreat episode used side -1), arm1 side +1 -> not consistent; e3 both +1
    assert m["s_joint"] == pytest.approx(1 / 4) and m["s_pair"] == m["s_joint"]


# ================================================================ (f) seed range assertions
def test_f_seed_range_assertions():
    ok = lambda **kw: narm.check_seed_ranges(**{**dict(train_base=170000, eval_base=170500, seed_idx=range(12), n_arms=8), **kw})
    ok()                                                               # the planned main sweep layout
    ok(train_base=145000, eval_base=145500, seed_idx=range(3), n_arms=1)   # P0.5 layout
    ok(train_base=150000, eval_base=150500, seed_idx=range(0, 8), n_arms=4)
    with pytest.raises(ValueError):
        ok(train_base=100999)                                          # below the project seed floor
    with pytest.raises(ValueError):
        ok(eval_base=100000)
    with pytest.raises(ValueError):
        ok(eval_base=170005)                                           # train / eval overlap
    with pytest.raises(ValueError):
        narm.check_seed_ranges(101000, 201000, range(1), 1)           # eval seed 201000 == demo seed of train seed 101000
    with pytest.raises(ValueError):
        ok(train_base=999_500)                                         # base seed + stride crossing: arm seeds could collide
    with pytest.raises(ValueError):
        ok(train_base=150777, eval_base=150000, seed_idx=range(1), n_arms=2)   # eval + 777 (jitter stream) == a train seed
    with pytest.raises(ValueError):
        ok(n_arms=9)
    with pytest.raises(ValueError):
        ok(seed_idx=[])
    with pytest.raises(ValueError):
        ok(seed_idx=[-1, 0])
    # derived seeds of different arms never coincide for the planned layouts
    used = {narm.arm_seed(b, i) for b in list(range(170000, 170012)) + list(range(170500, 170512)) + list(range(270000, 270012)) for i in range(8)}
    assert len(used) == 36 * 8


def test_f_runner_refuses_bad_seed_layouts_and_conflicting_options():
    s2 = _load("run_s2")
    good = ["--tag", "t", "--train_base", "170000", "--eval_base", "170500", "--configs", "2x4"]
    s2.check_opts(vars(s2.parse(good)))
    for bad in (["--train_base", "100999"], ["--eval_base", "170001"], ["--train_base", "999500"],
                ["--sigma_train", "0.02", "--rho_train", "0.033"], ["--sigma_eval", "0.02", "--rho_eval", "0.033"],
                ["--configs", "9x4"], ["--configs", "1x1"], ["--method_cfg", "BC-MLP:width=64"], ["--method_cfg", "MIP:foo=1"],
                ["--extra_eval", "bogus=1"], ["--workers", "5"], ["--links", "4"]):
        # later flags override earlier ones in argparse; --links conflicts with --configs
        with pytest.raises(SystemExit):
            s2.check_opts(vars(s2.parse(good + bad)))


# ================================================================ (g) sigma <-> end-effector RMS
PLAN_TABLE = {2: (0.02062, 0.04003, 0.06068), 4: (0.01651, 0.03206, 0.04861), 8: (0.01247, 0.02422, 0.03672),
              16: (0.00910, 0.01767, 0.02679), 32: (0.00654, 0.01269, 0.01925)}
RHOS = (0.017, 0.033, 0.05)


@pytest.mark.parametrize("k", [2, 4, 8, 16, 32])
def test_g_sigma_gives_end_rms_within_ten_percent_of_rho0(k):
    for rho, want in zip(RHOS, PLAN_TABLE[k]):
        sig = narm.sigma_for_rho(k, rho)
        assert sig == pytest.approx(want, abs=1.5e-5)                  # reproduces the 7.2 calibration table (5 decimals)
        q0 = arm.jitter_q0(k, 3200, 245011, sig)                       # an independent sample at the P0 size (n = 3200)
        st = narm.start_spread_stats(k, q0)
        assert abs(st["ee_rms"] - rho) <= 0.10 * rho, (k, rho, sig, st)
        assert abs(st["ee_rms"] - rho) <= 0.04 * rho                   # 7.2: within a few percent in practice
    assert narm.sigma_for_rho(k, 0.0) == 0.0


def test_g_null_space_share_and_perturbation_norm_follow_the_plan():
    for k in (2, 4, 8, 16, 32):
        st = narm.start_spread_stats(k, arm.jitter_q0(k, 3200, 245011, narm.sigma_for_rho(k, 0.033)))
        assert st["null_frac"] == pytest.approx((k - 2) / k, abs=0.03)
    n2 = narm.start_spread_stats(2, arm.jitter_q0(2, 3200, 245011, narm.sigma_for_rho(2, 0.033)))["joint_norm_rms"]
    n32 = narm.start_spread_stats(32, arm.jitter_q0(32, 3200, 245011, narm.sigma_for_rho(32, 0.033)))["joint_norm_rms"]
    assert n2 == pytest.approx(0.054, abs=0.004) and n32 == pytest.approx(0.069, abs=0.004)    # 2.4 item 1


# ================================================================ runner: S4 (a) one call, shared demos, per-method settings
def _fast(extra):
    return ["--tag", "t", "--n_demos", "4", "--seeds", "1", "--train_base", "170000", "--eval_base", "170500", "--steps", "20",
            "--eval_eps", "5", "--probe_n", "8", "--mmd", *extra]


def test_runner_two_methods_share_demos_and_equal_single_method_calls():
    s2 = _load("run_s2")
    common = ["--configs", "2x3", "--coupling", "C1", "--rho_train", "0.033", "--rho_eval", "0.033", "--extra_eval", "sigma=0,steps=1",
              "--extra_eval_eps", "3"]
    cfg = {"FlowMatching": "FlowMatching:act_norm=zscore,width=48", "MIP": "MIP:act_norm=minmax,width=32"}
    def run(methods):
        mc = [x for m in methods.split(",") for x in ("--method_cfg", cfg[m])]
        o = vars(s2.parse(_fast(common + mc + ["--methods", methods])))
        return [r for r, _ in s2.compute_group((o, 2, 3, 4, 0, methods.split(",")))]
    both = run("FlowMatching,MIP")
    fm, mip = run("FlowMatching")[0], run("MIP")[0]
    by = {r["method"]: r for r in both}
    assert both[0]["demo_sha"] == both[1]["demo_sha"]                  # one demo set for both methods
    assert (by["FlowMatching"]["act_norm"], by["FlowMatching"]["width"]) == ("zscore", 48)
    assert (by["MIP"]["act_norm"], by["MIP"]["width"]) == ("minmax", 32)
    assert by["FlowMatching"]["n_params"] != by["MIP"]["n_params"]
    assert len(_compare_rows(fm, by["FlowMatching"])) > 60 and len(_compare_rows(mip, by["MIP"])) > 60
    assert "mmd" in _compare_rows(mip, by["MIP"]) and "extra_evals" in _compare_rows(fm, by["FlowMatching"])
    r = by["FlowMatching"]
    assert r["n_arms"] == 2 and r["coupling"] == "C1" and r["D"] == 6 and r["n_links"] == 3
    assert r["demo_seeds"] == [270000, 1270000] and r["eval_seeds"] == [170500, 1170500]
    assert r["sigma_train"] == r["sigma_eval"] == narm.sigma_for_rho(3, 0.033) and r["rho_train"] == 0.033
    assert r["git_sha"] and r["argv"] is not None and "git_dirty" in r             # provenance on every row
    assert [e["spec"] for e in r["extra_evals"]] == ["sigma=0", "steps=1"] and [e["spec"] for e in by["MIP"]["extra_evals"]] == ["sigma=0"]
    for k in ("s_arm", "s_joint", "s_pair", "kappa", "n_elig", "R", "p_arm", "Q", "norm_s_pair", "expert_s_pair", "expert_s_joint",
              "mmd", "probe_all_same_side", "drift_max", "n_latched_mean"):
        assert k in r
    assert r["s_pair"] == r["s_joint"]                                 # N = 2
    assert r["expert_s_pair"] == r["expert_s_joint"] == 1.0 and r["R"] is None
    for m in (r, by["MIP"]):                                           # 16-step probe columns: present, N entries, in [0, 1]; the
        assert m["probe16_expert_pass"] is True and m["probe16_mid_half"] == 0.065     # fixed band: bar_half 0.16 pre-check passes
        assert len(m["probe16_mid_arm"]) == 2 and len(m["probe16_y"]) == 2 and m["probe16_n"] == 8


def test_runner_probe16_columns_reported_when_precheck_passes():
    s2 = _load("run_s2")
    o = vars(s2.parse(_fast(["--configs", "2x3", "--coupling", "C1", "--bar_half", "0.08", "--methods", "MIP,FlowMatching"])))
    rows = {r["method"]: r for r, _ in s2.compute_group((o, 2, 3, 4, 0, ["MIP", "FlowMatching"]))}
    for m, r in rows.items():
        assert r["probe16_expert_pass"] is True and r["probe16_expert_acc"] >= 0.95
        for key in ("probe16_mid_arm", "probe16_top_arm", "probe16_bottom_arm"):
            assert len(r[key]) == 2 and all(0.0 <= v <= 1.0 for v in r[key]), (m, key)
        assert 0.0 <= r["probe16_mid"] <= 1.0 and 0.0 <= r["probe16_all_same_side"] <= 1.0
        assert r["secs_probe16"] >= 0 and "t_probe16_policy" in r
    assert all(v in (0.0, 1.0) for v in rows["MIP"]["probe16_mid_arm"])      # deterministic policy
    assert "probe_all_same_side" in rows["MIP"] and "probe_y" in rows["MIP"]  # original probe columns untouched


def test_runner_cli_smoke_resume_config_mismatch_and_seed_refusal(tmp_path):
    def run(extra, workers=1):
        cmd = [sys.executable, str(ROOT / "scripts/run_s2.py"), "--out", str(tmp_path), *_fast(["--configs", "2x3", "--methods", "BC-MLP,FlowMatching",
               "--workers", str(workers), *extra])]
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    r = run(["--episode_log"])
    assert r.returncode == 0, r.stderr[-2000:]
    ep = np.load(tmp_path / "t_eplog" / "FlowMatching_N2_L3_nd4_s0.npz")
    assert ep["event"].shape == (5, 2) and ep["post_event_drift"].shape == (5, 2) and ep["n_latched"].shape == (5,)
    rows = [json.loads(l) for l in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and {x["method"] for x in rows} == {"BC-MLP", "FlowMatching"}
    assert all(x["demo_seed"] == x["seed"] + 100000 >= 200000 and x["n_arms"] == 2 for x in rows)
    assert all("--configs" in x["argv"] and x["git_sha"] for x in rows)
    r2 = run(["--seeds", "2"], workers=2)                              # resume: seed 0 done, seed 1 new, two workers
    assert r2.returncode == 0, r2.stderr[-2000:]
    assert "2 cells to run" in r2.stdout and "2 already done" in r2.stdout
    assert run(["--bar_half", "0.08"]).returncode != 0                 # config mismatch refused
    assert run(["--coupling", "C1"]).returncode != 0
    bad = [sys.executable, str(ROOT / "scripts/run_s2.py"), "--out", str(tmp_path), "--tag", "bad", "--train_base", "100999", "--eval_base", "170500"]
    assert subprocess.run(bad, capture_output=True, text=True, cwd=ROOT, timeout=120).returncode != 0


# ================================================================ S2 controls (plan 8.3, 14 item 4): --train_seed_offset, --arm_perm
class Feedback:
    """Deterministic obs-driven block-diagonal policy: arm i's chunk is tanh(obs_block_i @ W) (the same W for every arm, so it is
    equivariant to arm order). Not a good controller - it only has to depend on the observation and make events differ per arm."""
    def __init__(self, n_arms, k, seed=5):
        self.N, self.k = n_arms, k
        self.W = np.random.default_rng(seed).normal(0, 1.5, (k + 4, 16 * k))

    def sample(self, obs, n=1, **kw):
        D = self.k + 4
        out = [np.tanh(obs[:, i * D:(i + 1) * D] @ self.W).reshape(len(obs), 16, self.k) for i in range(self.N)]
        return np.concatenate(out, -1).astype(np.float32)


def _arms_all_equal(a, b):
    for key in ARM_KEYS:
        assert _eq(a["arms"][key], b["arms"][key]), key


def test_perm_spec_parsing_and_block_helpers():
    assert narm.parse_arm_perm("none", 3) == [0, 1, 2] and narm.parse_arm_perm(None, 2) == [0, 1]
    assert narm.parse_arm_perm("reverse", 3) == [2, 1, 0] and narm.parse_arm_perm("reverse", 1) == [0]
    assert narm.parse_arm_perm("1,2,0", 3) == [1, 2, 0] and narm.parse_arm_perm("0", 1) == [0]
    for bad, n in (("0,0", 2), ("0,1", 3), ("2,0,1", 2), ("a,b", 2)):
        with pytest.raises(ValueError):
            narm.parse_arm_perm(bad, n)
    x = np.arange(2 * 6).reshape(2, 6)
    p = [2, 0, 1]
    y = narm.permute_blocks(x, p, 2)
    assert np.array_equal(y[:, 0:2], x[:, 4:6]) and np.array_equal(y[:, 2:4], x[:, 0:2]) and np.array_equal(y[:, 4:6], x[:, 2:4])
    assert np.array_equal(narm.permute_blocks(y, narm.invert_perm(p), 2), x)


def test_perm_dataset_blocks_are_the_permuted_demo_blocks():
    k, N = 3, 3
    ds = narm.generate_demos(N, k, 4, 245001, "C0").chunks(arm_eval.H_P)
    perm = [1, 2, 0]
    dp = narm.permute_chunk_dataset(ds, perm, k)
    for j, p in enumerate(perm):
        assert _eq(dp.obs[:, j * (k + 4):(j + 1) * (k + 4)], ds.obs[:, p * (k + 4):(p + 1) * (k + 4)])
        assert _eq(dp.act[:, :, j * k:(j + 1) * k], ds.act[:, :, p * k:(p + 1) * k])
    assert narm.permute_chunk_dataset(ds, [0, 1, 2], k).obs.tobytes() == ds.obs.tobytes()


@pytest.mark.parametrize("N,perm", [(2, [1, 0]), (3, [2, 0, 1])])
def test_perm_equivalence_feedback_and_scripted_policies_give_identical_results(N, perm):
    """The wrapped policy (defined in the permuted frame) gives exactly the unpermuted result in the original frame."""
    k, E = 3, 5
    goals, _, _ = narm.sample_arm_tasks(E, 170500, N, "C0")
    q0s = narm.sample_arm_q0(k, E, 170500, N, 0.05)
    # (1) obs-driven, equivariant policy: the same block-diagonal function in either frame
    fb = Feedback(N, k)
    base = narm.rollout_narm(fb, N, k, goals, q0s=q0s, record_traj=True)
    wrapped = narm.rollout_narm(narm.PermutedPolicy(Feedback(N, k), perm, k), N, k, goals, q0s=q0s, record_traj=True)
    _arms_all_equal(base, wrapped)
    assert _eq(base["traj"], wrapped["traj"])                                          # whole end-effector paths, every arm
    assert base["success"] == wrapped["success"] and base["collision"] == wrapped["collision"]
    assert not _eq(base["traj"][:, 0], base["traj"][:, 1]) and np.ptp(base["traj"][..., 1]) > 0.05    # arms differ and really move
    # (2) open-loop scripted policy: scripted in the original order, handed over in the permuted order
    g1, acts1, _ = scripted_set(k)
    E = 4
    A = np.stack([np.concatenate([acts1[(e + i) % 4] for i in range(N)], -1) for e in range(E)])      # arm i runs script (e + i) % 4
    gl = np.stack([np.stack([g1[(e + i) % 4] for i in range(N)]) for e in range(E)])
    ref = narm.rollout_narm(Replay(A), N, k, gl, record_traj=True)
    got = narm.rollout_narm(narm.PermutedPolicy(Replay(narm.permute_blocks(A, perm, k)), perm, k), N, k, gl, record_traj=True)
    _arms_all_equal(ref, got)
    assert _eq(ref["traj"], got["traj"])
    assert len({int(x) for x in ref["arms"]["event"].ravel()}) >= 2


def test_perm_n1_is_the_identity_and_wrapper_detects_a_wrong_permutation():
    k = 3
    goals, _, _ = narm.sample_arm_tasks(4, 170500, 1, "C0")
    fb = Feedback(1, k)
    assert narm.parse_arm_perm("reverse", 1) == [0]
    a = narm.rollout_narm(fb, 1, k, goals)
    b = narm.rollout_narm(narm.PermutedPolicy(Feedback(1, k), [0], k), 1, k, goals)
    _arms_all_equal(a, b)
    # power: a position-asymmetric policy (arm 0 gets action scale 1, arm 1 gets 0 = timeout) is NOT order-invariant, so
    # the wrapper really moves the blocks
    class Asym:
        def sample(self, obs, n=1, **kw):
            c = Feedback(2, k).sample(obs)
            c[..., k:] = 0.0
            return c
    g2, _, _ = narm.sample_arm_tasks(4, 170500, 2, "C0")
    plain = narm.rollout_narm(Asym(), 2, k, g2, record_traj=True)
    swapped = narm.rollout_narm(narm.PermutedPolicy(Asym(), [1, 0], k), 2, k, g2, record_traj=True)
    assert not _eq(plain["traj"], swapped["traj"])


def _s2_opts(extra, methods="MIP,FlowMatching"):
    s2 = _load("run_s2")
    return s2, vars(s2.parse(_fast(["--methods", methods, "--bar_half", "0.16", "--width", "32", *extra])))


def _rows(s2, o, N, k, methods=("MIP", "FlowMatching")):
    return [r for r, _ in s2.compute_group((o, N, k, 4, 0, list(methods)))]


def _same_rows(r1, r2, drop=("arm_perm",)):
    r1, r2 = ({k: v for k, v in r.items() if k not in drop} for r in (r1, r2))
    a, b = _compare_rows(r1, r2), _compare_rows(r2, r1)
    assert len(a) == len(b) > 60


def test_train_seed_offset_zero_equals_no_flag_bitwise_and_nonzero_changes_only_the_training():
    cfg = ["--configs", "2x3", "--rho_train", "0.033", "--rho_eval", "0.033"]
    s2, o_def = _s2_opts(cfg)
    _, o_0 = _s2_opts(cfg + ["--train_seed_offset", "0"])
    _, o_k = _s2_opts(cfg + ["--train_seed_offset", "7919"])
    assert o_def["train_seed_offset"] == 0 and o_def["arm_perm"] == "none"
    base = _rows(s2, o_def, 2, 3)
    for x, y in zip(base, _rows(s2, o_0, 2, 3)):
        _same_rows(x, y)                                                   # offset 0 = default, every key (loss curve, probe, MMD, ...)
    import unittest.mock as mock
    seen = []
    orig = narm.rollout_narm
    def spy(pol, N, k, goals, *a, **kw):
        seen.append((np.array(goals), None if kw.get("q0s") is None else np.array(kw["q0s"])))
        return orig(pol, N, k, goals, *a, **kw)
    with mock.patch.object(narm, "rollout_narm", spy):
        rk = _rows(s2, o_k, 2, 3)
        n_k = len(seen)
        _rows(s2, o_def, 2, 3)
    assert n_k == 2 and len(seen) == 4
    for (g1, q1), (g2, q2) in zip(seen[:2], seen[2:]):                    # same eval tasks and eval start postures
        assert np.array_equal(g1, g2) and np.array_equal(q1, q2)
    for x, y in zip(base, rk):
        assert x["demo_sha"] == y["demo_sha"] and x["demo_seeds"] == y["demo_seeds"] and x["eval_seeds"] == y["eval_seeds"]
        assert x["seed"] == y["seed"] and x["eval_seed"] == y["eval_seed"] and x["demo_seed"] == y["demo_seed"]
        assert x["expert_success"] == y["expert_success"] and x["demo_success"] == y["demo_success"]
        assert x["sigma_train"] == y["sigma_train"] == y["sigma_eval"] and x["n_chunks"] == y["n_chunks"]
        assert x["train_seed_offset"] == 0 and y["train_seed_offset"] == 7919 and y["policy_seed"] == y["seed"] + 7919
        assert x["loss_curve"] != y["loss_curve"] and x["final_loss"] != y["final_loss"]     # the training differs
        assert y["arm_perm"] == "none" and y["arm_perm_idx"] == [0, 1]


def test_arm_perm_n1_row_equals_default_and_n2_runs_with_same_demos_and_eval_tasks():
    s2, o_def = _s2_opts(["--configs", "1x3"])
    _, o_rev = _s2_opts(["--configs", "1x3", "--arm_perm", "reverse"])
    for x, y in zip(_rows(s2, o_def, 1, 3), _rows(s2, o_rev, 1, 3)):
        _same_rows(x, y)                                                   # N = 1: identity, bitwise (arm_perm_idx = [0] both)
        assert y["arm_perm"] == "reverse" and y["arm_perm_idx"] == [0]
    s2, o_def = _s2_opts(["--configs", "2x3"])
    _, o_rev = _s2_opts(["--configs", "2x3", "--arm_perm", "reverse"])
    base, rev = _rows(s2, o_def, 2, 3), _rows(s2, o_rev, 2, 3)
    for x, y in zip(base, rev):
        assert x["demo_sha"] == y["demo_sha"] and x["expert_success"] == y["expert_success"] and x["eval_seeds"] == y["eval_seeds"]
        assert y["arm_perm"] == "reverse" and y["arm_perm_idx"] == [1, 0] and y["n_arms"] == 2
        assert len(y["probe_y"]) == len(x["probe_y"]) == 2 * 8 and len(y["probe16_y"]) == 2
        assert x["loss_curve"] != y["loss_curve"]                         # trained on column-permuted data -> a different net


def test_arm_perm_cli_validation_and_resume_refuses_other_flag_values(tmp_path):
    def run(extra, tag="t"):
        cmd = [sys.executable, str(ROOT / "scripts/run_s2.py"), "--out", str(tmp_path), *_fast(["--configs", "2x3", "--methods", "BC-MLP", *extra])]
        cmd[cmd.index("t")] = tag
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    assert run(["--arm_perm", "0,0"]).returncode != 0                     # not a permutation
    assert run(["--train_seed_offset", "-1"]).returncode != 0
    assert run(["--arm_perm", "reverse", "--train_seed_offset", "3"]).returncode == 0
    r = run(["--arm_perm", "reverse", "--train_seed_offset", "3"])         # same flags -> resume, nothing to do
    assert r.returncode == 0 and "0 cells to run" in r.stdout
    assert run([]).returncode != 0                                         # same tag, defaults: refused (different config)
    assert run(["--arm_perm", "reverse", "--train_seed_offset", "4"]).returncode != 0
    row = json.loads((tmp_path / "t.jsonl").read_text().splitlines()[0])
    assert row["train_seed_offset"] == 3 and row["arm_perm"] == "reverse" and "--arm_perm" in row["argv"]


# ================================================================ memory trim (dpm/memtrim.py): no effect on any value
def _timing_free(r):
    skip = {"git_sha", "git_dirty", "argv", "torch_version"}
    return {k: v for k, v in r.items() if k not in skip and not k.startswith("secs") and not k.startswith("t_")}


@pytest.mark.parametrize("N,k,extra", [(2, 3, ["--coupling", "C1"]), (8, 2, [])])
def test_memtrim_does_not_change_the_row(monkeypatch, N, k, extra):
    """compute_group with the real memtrim.trim vs trim patched to a no-op: the whole row (extra_evals, mmd, probes included) is
    identical key for key, only timings / provenance excluded."""
    from dpm import memtrim
    s2 = _load("run_s2")
    argv = _fast(["--configs", f"{N}x{k}", "--methods", "MIP,FlowMatching", "--extra_eval", "rho=0.034,steps=1,sigma=0",
                  "--extra_eval_eps", "3", "--rho_train", "0.017", "--rho_eval", "0.017", *extra])
    def run():
        o = vars(s2.parse(argv))
        return [r for r, _ in s2.compute_group((o, N, k, 4, 0, ["MIP", "FlowMatching"]))]
    real = memtrim.trim
    calls = []
    def spy(label=""):
        calls.append(label)
        return real(label)
    monkeypatch.setattr(memtrim, "trim", spy)
    with_trim = run()
    n_real = len(calls)
    monkeypatch.setattr(memtrim, "trim", lambda label="": False)
    without = run()
    assert n_real == 1 + (6 + 2) + (6 + 3) + 1             # setup; per method trained / main eval / probe / probe16 / mmd / cell end + its extra evals (MIP skips steps=1); group end
    assert len(with_trim) == len(without) == 2
    for a, b in zip(with_trim, without):
        a, b = _timing_free(a), _timing_free(b)
        assert a.keys() == b.keys()
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        assert "mmd" in a and len(a["extra_evals"]) >= 2


def test_memtrim_never_raises_without_glibc(monkeypatch):
    import ctypes
    from dpm import memtrim
    def boom(*a, **kw):
        raise OSError("no libc.so.6")
    monkeypatch.setattr(memtrim, "_libc", None)
    monkeypatch.setattr(memtrim, "_tried", False)
    monkeypatch.setattr(ctypes, "CDLL", boom)
    assert memtrim.trim("no glibc") is False                  # no-op, no exception
    class NoTrim:                                              # a libc without malloc_trim (musl): AttributeError on lookup
        def __getattr__(self, name):
            raise AttributeError(name)
    monkeypatch.setattr(memtrim, "_tried", False)
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **kw: NoTrim())
    assert memtrim.trim("musl") is False
    class Broken:                                              # malloc_trim exists but fails when called
        def malloc_trim(self, n):
            raise OSError("trim failed")
    monkeypatch.setattr(memtrim, "_tried", False)
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **kw: Broken())
    assert memtrim.trim("broken") is False


def test_memtrim_runs_on_this_glibc_and_memlog_goes_to_stderr_only(monkeypatch, capsys):
    from dpm import memtrim
    monkeypatch.setattr(memtrim, "_libc", None)
    monkeypatch.setattr(memtrim, "_tried", False)
    monkeypatch.setenv("DPM_MEMLOG", "1")
    ok = memtrim.trim("probe")
    out = capsys.readouterr()
    assert out.out == "" and "[memtrim]" in out.err and "rss=" in out.err
    if sys.platform.startswith("linux"):
        import platform
        if platform.libc_ver()[0] == "glibc":
            assert ok is True
