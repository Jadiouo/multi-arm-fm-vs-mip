import json, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

from dpm import arm, arm_eval
from dpm.arm import ArmEnv, run_demo

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _default_cfg():
    arm_eval.set_config(0.08, 60)
    yield
    arm_eval.set_config(0.08, 60)


@pytest.mark.parametrize("n", (2, 3, 8))
def test_probe_mode_judgement_expert_and_average(n):
    """Expert chunks (both sides) land outside the bar half-width; the average of the two lands in the middle."""
    env = ArmEnv(n)
    goal = np.array(arm_eval.PROBE_GOAL)
    chunks = [run_demo(env, goal, side, 0.06)[1][:16] for side in (1, -1)]
    ys = [arm_eval.probe_cross_y(env, c) for c in chunks]
    ym = arm_eval.probe_cross_y(env, (chunks[0] + chunks[1]) / 2)
    assert ys[0] > 0.2 and ys[1] < -0.2
    assert abs(ym) < 0.01
    c = arm_eval.classify_y(np.array([ys[0], ys[1], ym, np.nan]))
    assert (c["probe_top"], c["probe_bottom"], c["probe_mid"], c["probe_never"]) == (.25, .25, .25, .25)


def test_classify_boundaries_and_never():
    h = arm.BAR_HALF
    c = arm_eval.classify_y(np.array([h - 1e-6, h, -h, 0.0, np.nan]))
    assert c["probe_mid"] == 0.4 and c["probe_top"] == 0.2 and c["probe_bottom"] == 0.2 and c["probe_never"] == 0.2
    assert arm_eval.classify_y(np.array([0.1]), bar_half=0.16)["probe_mid"] == 1.0


def test_probe_never_reached_and_hold():
    env = ArmEnv(3)
    assert np.isnan(arm_eval.probe_cross_y(env, np.zeros((16, 3))))                 # no motion -> never
    y = arm_eval.probe_cross_y(env, run_demo(env, np.array([0.9, 0.0]), 1, 0.06)[1][:16])
    assert np.isfinite(y)                                                             # hold carries it past x=0.8


def test_bar_segment_collision_catches_tunnelling():
    assert arm_eval.segment_hits_bar(np.array([0.78, 0.0]), np.array([0.83, 0.0]))     # jumps over the thin bar
    assert not arm_eval.segment_hits_bar(np.array([0.78, 0.2]), np.array([0.83, 0.2]))


def test_set_config_scales_reference():
    arm_eval.set_config(0.16, 40)
    assert arm.BAR_HALF == 0.16 and arm.T_STEPS == 40 and arm.T_REF == 30
    ref = arm.ee_reference(np.array([0.9, 0.0]), 1, 0.06)
    assert len(ref) == 41 and abs(ref[-1, 0] - 0.9) < 1e-9


def test_rollout_zero_policy_times_out():
    """Rollout plumbing: a zero-action policy neither succeeds nor collides, every episode times out."""
    class Zero:
        def sample(self, obs, n=1):
            return np.zeros((len(obs), 16, 3), np.float32)
    goals = np.array([[0.9, 0.0]] * 4)
    r = arm_eval.rollout(Zero(), 3, goals)
    assert r["success"] == 0 and r["collision"] == 0 and r["timeout"] == 1.0


def _run(tmp, workers, extra=()):
    cmd = [sys.executable, str(ROOT / "scripts/run_s1.py"), "--tag", "smoke", "--out", str(tmp), "--links", "3",
           "--n_demos", "4", "--seeds", "2", "--train_base", "107000", "--eval_base", "107500", "--steps", "20",
           "--eval_eps", "4", "--probe_n", "8", "--workers", str(workers), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=600)


def test_runner_smoke_resume_and_workers(tmp_path):
    r = _run(tmp_path, 1, ["--methods", "BC-MLP,FlowMatching"])
    assert r.returncode == 0, r.stderr[-2000:]
    rows = [json.loads(l) for l in (tmp_path / "smoke.jsonl").read_text().splitlines()]
    assert len(rows) == 4                                              # 2 methods x 2 seeds
    for x in rows:
        assert x["demo_seed"] >= 200000 and x["demo_seed"] == x["seed"] + 100000
        assert x["eval_seed"] != x["seed"] and 0 <= x["success"] <= 1 and x["expert_success"] > 0
        assert abs(x["probe_top"] + x["probe_mid"] + x["probe_bottom"] + x["probe_never"] - 1) < 1e-9
        assert len(x["probe_y"]) == 8
    # resume: nothing to do for finished cells; a new method is added only
    r2 = _run(tmp_path, 2, ["--methods", "BC-MLP,FlowMatching,MIP"])
    assert r2.returncode == 0, r2.stderr[-2000:]
    assert "2 cells to run" in r2.stdout and "4 already done" in r2.stdout
    rows = [json.loads(l) for l in (tmp_path / "smoke.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and len({(x["method"], x["seed_idx"]) for x in rows}) == 6
    # config mismatch is refused; K > 4 is refused
    r3 = _run(tmp_path, 1, ["--bar_half", "0.16"])
    assert r3.returncode != 0
    assert _run(tmp_path / "x", 5).returncode != 0


def test_rollout_reports_timing_and_policy_called_once_per_replan():
    calls = []

    class Zero:
        def sample(self, obs, n=1):
            calls.append(len(obs))
            return np.zeros((len(obs), 16, 3), np.float32)
    r = arm_eval.rollout(Zero(), 3, np.array([[0.9, 0.0]] * 5))
    assert calls == [5] * 8                       # T=60 steps, replan every 8 -> 8 batched calls of all 5 episodes
    assert r["t_eval_mujoco"] > 0 and r["t_eval_total"] >= r["t_eval_policy"] + r["t_eval_mujoco"] - 1e-6


def test_cuda_policies_fit_and_sample():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA in this env")
    from dpm.policies import POLICIES
    from dpm.data import ChunkDataset
    rng = np.random.default_rng(0)
    ds = ChunkDataset(rng.normal(size=(64, 7)).astype(np.float32), rng.uniform(-1, 1, (64, 16, 3)).astype(np.float32))
    for m in POLICIES:
        kw = dict(param="v") if m == "Diffusion" else {}
        pol = POLICIES[m](steps=5, seed=0, device="cuda", **kw)
        pol.fit(ds)
        assert pol.sample(ds.obs[:2], 3).shape == (2, 3, 16, 3)


# ---- default-off switches added after the freeze (MMD, D1-D3); the main sweep must not change
def test_jitter_q0_deterministic_truncated_and_off_by_default():
    a = arm.jitter_q0(5, 50, 123, 0.02)
    assert np.array_equal(a, arm.jitter_q0(5, 50, 123, 0.02))
    assert np.abs(a - arm.start_posture(5)).max() <= 2 * 0.02 + 1e-12
    d0 = arm.generate_demos(3, 4, 210000, "A")
    d1 = arm.generate_demos(3, 4, 210000, "A", q0_sigma=0.0)
    assert np.array_equal(d0.goals, d1.goals) and np.array_equal(d0.q_traj, d1.q_traj)
    dj = arm.generate_demos(3, 4, 210000, "A", q0_sigma=0.02)
    assert np.array_equal(dj.goals, d0.goals)                       # task sampling untouched
    assert not np.array_equal(dj.q_traj[:, 0], d0.q_traj[:, 0])     # start posture actually differs


def test_rollout_default_unchanged_and_detail_flag():
    class P:
        def sample(self, obs, n=1):
            return np.zeros((len(obs), 16, 3), np.float32)
    g = arm.sample_tasks(4, 5)[0]
    r0 = arm_eval.rollout(P(), 3, g)
    r1 = arm_eval.rollout(P(), 3, g, detail=True)
    assert "success_each" not in r0 and len(r1["success_each"]) == 4
    assert r0["success"] == r1["success"]


def test_const_goal_wrapper_replaces_goal_only():
    seen = {}
    class P:
        def sample(self, obs, n=1):
            seen["o"] = obs.copy()
            return np.zeros((len(obs), 16, 3), np.float32)
    obs = np.arange(14, dtype=np.float32).reshape(2, 7)
    arm_eval.ConstGoal(P()).sample(obs, 1)
    assert np.array_equal(seen["o"][:, :5], obs[:, :5]) and np.allclose(seen["o"][:, 5:], [0.9, 0.0])
    assert obs[0, 6] == 6                                            # input not mutated


def test_chunk_mmd_separates_distributions():
    from dpm.data import ChunkDataset
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(200, 7)).astype(np.float32)
    act = np.sign(obs[:, :1, None]) * np.ones((200, 16, 3), np.float32)      # chunk is a function of obs
    held = ChunkDataset(obs, act)
    class Good:
        def sample(self, o, n=1):
            return np.repeat((np.sign(o[:, :1, None]) * np.ones((len(o), 16, 3)))[:, None], n, 1).astype(np.float32)
    class Bad:
        def sample(self, o, n=1):
            return np.zeros((len(o), n, 16, 3), np.float32)             # "averaged" chunk
    assert arm_eval.chunk_mmd(Bad(), held) > arm_eval.chunk_mmd(Good(), held) + 0.1


def test_runner_switches_default_off():
    src = (ROOT / "scripts" / "run_s1.py").read_text()
    for flag in ("--mmd", "--const_goal", "--d2"):
        assert f'"{flag}", action="store_true"' in src
    assert '"--q0_jitter", type=float, default=0.0' in src


# ---- RC1 / RC3 switches (default off)
@pytest.mark.parametrize("n", (3, 8))
def test_null_jitter_keeps_start_ee_but_changes_q0(n):
    q = arm.jitter_q0(n, 40, 321, 0.05, "null")
    err = np.linalg.norm(arm.fk(q) - arm.START, axis=-1)
    assert err.max() < 1e-4
    assert np.abs(q - arm.start_posture(n)).max(axis=1).min() > 1e-4          # q0 really differs from nominal
    assert np.array_equal(q, arm.jitter_q0(n, 40, 321, 0.05, "null"))
    # full mode is untouched and moves the ee
    full = arm.jitter_q0(n, 40, 321, 0.05)
    assert np.array_equal(full, arm.jitter_q0(n, 40, 321, 0.05, "full"))
    assert np.linalg.norm(arm.fk(full) - arm.START, axis=-1).max() > 1e-3


def test_null_jitter_d2_is_degenerate_and_bad_mode_rejected():
    q = arm.jitter_q0(2, 5, 1, 0.05, "null")
    assert np.array_equal(q, np.repeat(arm.start_posture(2)[None], 5, 0))
    with pytest.raises(ValueError):
        arm.jitter_q0(3, 2, 1, 0.05, "bogus")


def test_null_mode_expert_precheck_and_demos_start_at_nominal_ee():
    d = arm.generate_demos(3, 6, 210000, "A", q0_sigma=0.05, q0_mode="null")
    assert d.meta["success_rate"] >= 0.98
    assert np.linalg.norm(d.ee_traj[:, 0] - arm.START, axis=-1).max() < 1e-4
    assert np.abs(d.q_traj[:, 0] - arm.start_posture(3)).max() > 1e-4
    d0 = arm.generate_demos(3, 6, 210000, "A")
    d1 = arm.generate_demos(3, 6, 210000, "A", q0_sigma=0.0, q0_mode="null")   # sigma 0: switch inert
    assert np.array_equal(d0.q_traj, d1.q_traj)


def test_count_side_switches_definition():
    nan = np.nan
    y = np.array([[0.0, 0.1, 0.2, nan, nan],          # no change
                  [0.0, 0.1, -0.1, 0.1, -0.2],        # +,-,+,- -> 3
                  [0.1, 0.0, -0.1, nan, nan],         # exact-zero chunk skipped, +,- -> 1
                  [nan, nan, nan, nan, nan]])
    assert list(arm_eval.count_side_switches(y)) == [0, 3, 1, 0]


def test_episode_log_is_pure_observation_and_fields():
    class P:
        def sample(self, obs, n=1):
            a = np.zeros((len(obs), 16, 3), np.float32)
            a[:, :, 1] = 0.5
            a[:, :, 2] = 0.5
            return a
    g = arm.sample_tasks(5, 9)[0]
    r0 = arm_eval.rollout(P(), 3, g)
    r1 = arm_eval.rollout(P(), 3, g, episode_log=True)
    for k in ("success", "collision", "timeout"):
        assert r0[k] == r1[k]
    assert "ep_log" not in r0
    L = r1["ep_log"]
    assert L["start_xy"].shape == (5, 2) and np.allclose(L["start_xy"], arm.START, atol=1e-6)
    assert np.array_equal(L["goal"], g) and L["chunk_y"].shape == (5, 8)
    assert set(np.unique(L["fail_type"])) <= {0, 1, 2, 3}
    assert (L["fail_type"] == 0).sum() == L["success"].sum()
    done = ~np.isnan(L["cross_y"])
    assert np.all(L["fail_type"][~done & ~L["success"]] >= 1)


def test_runner_episode_log_side_file_and_rows_unchanged(tmp_path):
    a = _run(tmp_path / "off", 1, ["--methods", "BC-MLP"])
    b = _run(tmp_path / "on", 1, ["--methods", "BC-MLP", "--episode_log"])
    assert a.returncode == 0 and b.returncode == 0, b.stderr[-2000:]
    ra = [json.loads(l) for l in (tmp_path / "off" / "smoke.jsonl").read_text().splitlines()]
    rb = [json.loads(l) for l in (tmp_path / "on" / "smoke.jsonl").read_text().splitlines()]
    keys = ("success", "collision", "timeout", "probe_y", "final_loss")
    assert [{k: x[k] for k in keys} for x in ra] == [{k: x[k] for k in keys} for x in rb]
    assert set(ra[0]) == set(rb[0])                                    # no new keys in rows
    assert not (tmp_path / "off" / "smoke_eplog").exists()
    z = np.load(tmp_path / "on" / "smoke_eplog" / "BC-MLP_L3_nd4_s0.npz")
    assert z["fail_type"].shape == (4,) and z["chunk_y"].shape == (4, 8)


def test_runner_null_mode_flags_and_default_rows(tmp_path):
    r = _run(tmp_path, 1, ["--methods", "BC-MLP", "--q0_jitter", "0.05", "--q0_jitter_mode", "null", "--q0_jitter_train"])
    assert r.returncode == 0, r.stderr[-2000:]
    rows = [json.loads(l) for l in (tmp_path / "smoke.jsonl").read_text().splitlines()]
    assert rows[0]["q0_jitter_mode"] == "null" and rows[0]["q0_jitter_train"] is True and rows[0]["expert_success"] >= 0.98


def test_new_switches_off_reproduce_pre_change_tiny_cell():
    """Golden values were produced by the code BEFORE the RC1/RC3 change (main bac1dac), same tiny cell."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_s1", ROOT / "scripts" / "run_s1.py")
    run_s1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_s1)
    gold = json.loads((ROOT / "tests" / "data" / "golden_tiny_cell.json").read_text())
    o = dict(steps=20, eval_eps=4, probe_n=8, bar_half=0.08, T=60, device="cpu", train_base=107000, eval_base=107500, file="")
    for m, g in gold.items():
        (r, _), = list(run_s1.compute_group((o, 3, 4, 0, [m])))
        assert "_eplog" not in r and "q0_jitter_mode" not in r
        for k, v in g.items():
            assert r[k] == v, (m, k)


def test_runner_rc_switch_defaults():
    src = (ROOT / "scripts" / "run_s1.py").read_text()
    assert '"--episode_log", action="store_true"' in src and '"--q0_jitter_train", action="store_true"' in src
    assert '"--q0_jitter_mode", default="full"' in src


# ---- ext (first-platform extension): --seed_start and large-D expert feasibility
def _run_ss(out, extra, tag="ss"):
    cmd = [sys.executable, str(ROOT / "scripts/run_s1.py"), "--tag", tag, "--out", str(out), "--links", "3", "--n_demos", "4",
           "--methods", "BC-MLP", "--train_base", "140000", "--eval_base", "140500", "--steps", "20", "--eval_eps", "4",
           "--probe_n", "8", "--bar_half", "0.16", "--T", "60", "--workers", "1", *extra]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=600)


def test_runner_seed_start_maps_to_same_seeds_and_default_unchanged(tmp_path):
    r = _run_ss(tmp_path, ["--seeds", "3"], tag="a")                      # seed_idx 0,1,2 (default seed_start 0)
    assert r.returncode == 0, r.stderr[-2000:]
    r = _run_ss(tmp_path, ["--seeds", "2", "--seed_start", "1"], tag="b")  # seed_idx 1,2 only
    assert r.returncode == 0, r.stderr[-2000:]
    ra = {x["seed_idx"]: x for x in map(json.loads, (tmp_path / "a.jsonl").read_text().splitlines())}
    rb = {x["seed_idx"]: x for x in map(json.loads, (tmp_path / "b.jsonl").read_text().splitlines())}
    assert sorted(ra) == [0, 1, 2] and sorted(rb) == [1, 2]
    skip = {"secs", "secs_train", "secs_eval", "secs_probe", "secs_demo", "argv", "git_sha", "git_dirty", "torch_version"}
    skip |= {k for k in ra[0] if k.startswith("t_")}                       # wall-clock timers of rollout / probe
    for s in (1, 2):                                                       # same seeds -> same numbers as when run inside 0..2
        assert rb[s]["seed"] == 140000 + s and rb[s]["eval_seed"] == 140500 + s and rb[s]["demo_seed"] == 240000 + s
        assert {k: v for k, v in ra[s].items() if k not in skip} == {k: v for k, v in rb[s].items() if k not in skip}
    # resume by (method, D, n, seed_idx): extending to 0..2 with the b file adds only seed_idx 0
    r = _run_ss(tmp_path, ["--seeds", "3"], tag="b")
    assert r.returncode == 0 and "1 cells to run" in r.stdout and "2 already done" in r.stdout, r.stdout + r.stderr[-1000:]
    assert _run_ss(tmp_path, ["--seeds", "1", "--seed_start", "-1"], tag="c").returncode != 0


@pytest.mark.parametrize("n", (16, 26, 34))
def test_large_d_arm_geometry_and_expert_with_jitter(n):
    arm_eval.set_config(0.16, 60)
    q = arm.start_posture(n)
    assert np.abs(q).max() < arm.JLIM and np.linalg.norm(arm.fk(q) - arm.START) < 1e-6
    d = arm.generate_demos(n, 6, 140500, "A", q0_sigma=0.02, q0_mode="full")      # jit-eval expert pre-check, tiny
    assert d.meta["success_rate"] >= 0.98
    assert d.meta["joint_limit_violation"] == 0.0
