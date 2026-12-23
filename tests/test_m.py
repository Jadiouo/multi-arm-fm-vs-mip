"""M-section (mechanism discrimination) switches: V1 fixed noise, V2 exec_h, V3 temporal ensembling, V4 side oracle,
N1 zscore, N2 width, N3 sample steps, and the bar_half 0.24 expert pre-check. All switches default off; the
golden-cell identity with everything off is in test_s1.py::test_new_switches_off_reproduce_pre_change_tiny_cell."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import pytest

from dpm import arm, arm_eval
from dpm.arm import ArmEnv, run_demo
from dpm.data import episode_sides
from dpm.normalize import ActionNormalizer
from dpm.policies import BCMLP, DDPMPolicy, FlowMatching, MIP

ROOT = Path(__file__).resolve().parents[1]
GOALS = np.array([[0.9, 0.0]] * 3)


@pytest.fixture(autouse=True)
def _default_cfg():
    arm_eval.set_config(0.08, 60)
    yield
    arm_eval.set_config(0.08, 60)


def _run_s1():
    spec = importlib.util.spec_from_file_location("run_s1", ROOT / "scripts" / "run_s1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _tiny_ds():
    ds = arm.generate_demos(3, 4, 207000, sweep="A")
    return ds, ds.chunks(16)


# ---- N1
def test_zscore_normaliser_roundtrip_clip_and_default():
    rng = np.random.default_rng(0)
    a = rng.normal(2.0, 0.5, (50, 16, 3)).astype(np.float32)
    a[0, 0, 0] = 100.0                                             # outlier -> clipped
    n = ActionNormalizer.fit(a, "zscore")
    z = n.encode(a)
    assert n.zmax == 3.0 and z.max() == 3.0 and z.min() >= -3.0
    inside = np.abs((a - n.mid) / n.scale) < 3
    assert np.allclose(n.decode(z)[inside], a[inside], atol=1e-4)
    assert not np.allclose(n.decode(z)[0, 0, 0], 100.0)
    d = ActionNormalizer.fit(a)                                    # default = minmax, untouched
    assert d.kind == "minmax" and d.encode(a).max() == pytest.approx(1.0) and d.encode(a).min() == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        ActionNormalizer.fit(a, "nope")


def test_zscore_policy_samples_within_decoded_range():
    _, ds = _tiny_ds()
    p = FlowMatching(steps=20, act_norm="zscore", device="cpu", seed=0)
    p.fit(ds)
    assert p.zmax == 3.0 and p.an.kind == "zscore"
    out = p.sample(ds.obs[:5], 2)
    lo, hi = p.an.decode(np.full(3, -3.0)), p.an.decode(np.full(3, 3.0))
    assert out.shape == (5, 2, 16, 3) and (out >= lo - 1e-5).all() and (out <= hi + 1e-5).all()


# ---- N2 / N3
def test_width_and_sample_steps_reach_the_policies():
    _, ds = _tiny_ds()
    a, b = FlowMatching(steps=2, hidden=32, euler_steps=5, seed=0), FlowMatching(steps=2, seed=0)
    a.fit(ds); b.fit(ds)
    assert a.n_params() < b.n_params() and a.euler_steps == 5 and b.euler_steps == 20 and b.hidden == 256
    d = DDPMPolicy(steps=2, ddim_steps=7, seed=0)
    assert d.ddim_steps == 7 and DDPMPolicy(steps=2).ddim_steps == 20


# ---- V1
def test_fixed_initial_noise_is_deterministic_and_used():
    _, ds = _tiny_ds()
    for cls in (FlowMatching, DDPMPolicy):
        p = cls(steps=20, seed=0)
        p.fit(ds)
        o = ds.obs[:4]
        z1 = np.random.default_rng(1).standard_normal((4, p.x_dim)).astype(np.float32)
        z2 = np.random.default_rng(2).standard_normal((4, p.x_dim)).astype(np.float32)
        a, b, c = p.sample(o, 1, noise=z1), p.sample(o, 1, noise=z1), p.sample(o, 1, noise=z2)
        assert a.shape == (4, 16, 3) and np.array_equal(a, b) and not np.allclose(a, c)
        with pytest.raises(ValueError):
            p.sample(o, 2, noise=z1)
    for cls in (BCMLP, MIP):
        p = cls(steps=2, seed=0)
        p.fit(ds)
        with pytest.raises(ValueError):
            p.sample(ds.obs[:2], 1, noise=np.zeros((2, p.x_dim), np.float32))


class _Rec:
    """Stub policy recording what the rollout hands it."""
    x_dim = 48

    def __init__(self, fn=None):
        self.noises, self.calls, self.fn = [], 0, fn

    def sample(self, obs, n=1, noise=None):
        self.noises.append(None if noise is None else np.array(noise))
        out = np.zeros((len(obs), 16, 3), np.float32) if self.fn is None else self.fn(self.calls, len(obs))
        self.calls += 1
        return out


def test_rollout_fixed_noise_one_vector_per_episode_reused_every_chunk():
    p = _Rec()
    arm_eval.rollout(p, 3, GOALS, fixed_noise_seed=5)
    assert len(p.noises) == 8 and all(np.array_equal(p.noises[0], z) for z in p.noises)
    assert p.noises[0].shape == (3, 48) and not np.allclose(p.noises[0][0], p.noises[0][1])
    q = _Rec(); arm_eval.rollout(q, 3, GOALS, fixed_noise_seed=5)
    r = _Rec(); arm_eval.rollout(r, 3, GOALS, fixed_noise_seed=6)
    assert np.array_equal(q.noises[0], p.noises[0]) and not np.allclose(r.noises[0], p.noises[0])
    s = _Rec(); arm_eval.rollout(s, 3, GOALS)
    assert all(z is None for z in s.noises)


# ---- V2
def test_exec_h_controls_replan_period():
    for h, n_calls in ((8, 8), (16, 4), (4, 15)):
        p = _Rec()
        r = arm_eval.rollout(p, 3, GOALS, exec_h=h, episode_log=True)
        assert p.calls == n_calls and r["ep_log"]["chunk_y"].shape == (3, n_calls)
    for bad in (0, 17):
        with pytest.raises(ValueError):
            arm_eval.rollout(_Rec(), 3, GOALS, exec_h=bad)
    with pytest.raises(ValueError):
        arm_eval.rollout(_Rec(), 3, GOALS, exec_h=8, temporal_ens=0.01)


# ---- V3
@pytest.mark.parametrize("k", (0.0, 0.3))
def test_temporal_ensembling_weights_oldest_first(k, monkeypatch):
    base = lambda c, h: 0.001 * (c + 1) + 0.0001 * h                 # value of prediction c at chunk position h (all dims)

    def fn(call, E):
        return np.broadcast_to(np.array([base(call, h) for h in range(16)], np.float32)[None, :, None], (E, 16, 3)).copy()
    acts = []
    orig = ArmEnv.step
    monkeypatch.setattr(ArmEnv, "step", lambda self, a: (acts.append(np.array(a)), orig(self, a))[1])
    p = _Rec(fn)
    arm_eval.rollout(p, 3, GOALS[:1], temporal_ens=k, episode_log=True)
    assert p.calls == 60
    for t in (0, 1, 5, 15, 16, 30):                                   # window = predictions j in [max(0,t-15), t], oldest first
        js = list(range(max(0, t - 15), t + 1))
        w = np.exp(-k * np.arange(len(js))); w /= w.sum()
        exp = sum(wi * base(j, t - j) for wi, j in zip(w, js))
        assert np.allclose(acts[t], exp, atol=1e-6), t


# ---- V4
def test_side_oracle_wrapper_sides_and_training_column():
    s = arm_eval.balanced_sides(10, 3)
    assert s.sum() == 0 and set(s) == {-1.0, 1.0} and np.array_equal(s, arm_eval.balanced_sides(10, 3))
    seen = []

    class P:
        def sample(self, obs, n=1, **kw):
            seen.append(np.array(obs)); return np.zeros((len(obs), 16, 3), np.float32)
    w = arm_eval.SideOracle(P(), s[:3])
    w.sample(np.zeros((3, 7), np.float32))
    assert seen[0].shape == (3, 8) and np.array_equal(seen[0][:, -1], s[:3])
    with pytest.raises(ValueError):
        w.sample(np.zeros((2, 7), np.float32))
    ds, ch = _tiny_ds()
    sd = episode_sides(ds.episodes)
    assert len(sd) == len(ch) == sum(len(e.act) for e in ds.episodes)
    assert set(sd) <= {-1.0, 1.0} and sd[0] == np.sign(ds.episodes[0].mode) and sd[-1] == np.sign(ds.episodes[-1].mode)


def test_side_oracle_rollout_logs_sides_and_probe_follows_side():
    env = ArmEnv(3)
    goal = np.array(arm_eval.PROBE_GOAL)
    ch = {1.0: run_demo(env, goal, 1, 0.06)[1][:16].astype(np.float32), -1.0: run_demo(env, goal, -1, 0.06)[1][:16].astype(np.float32)}

    class Follow:                                                    # reads the side column and plays the matching expert chunk
        def sample(self, obs, n=1, **kw):
            out = np.stack([ch[float(o[-1])] for o in obs])
            return out if n == 1 else np.repeat(out[:, None], n, 1)
    y, side = arm_eval.probe_side(Follow(), 3, 9)
    assert len(y) == 9 and side.sum() == 1 and (side[:5] == 1).all() and (side[5:] == -1).all()
    assert arm_eval.side_follow(y, side) == 1.0
    assert arm_eval.side_follow(y, -side) == 0.0
    w = arm_eval.SideOracle(Follow(), arm_eval.balanced_sides(4, 0))
    r = arm_eval.rollout(w, 3, np.array([[0.9, 0.0]] * 4), episode_log=True)
    assert np.array_equal(r["ep_log"]["oracle_side"], w.sides.astype(np.int8))


# ---- runner
def _opts(**kw):
    o = dict(steps=20, eval_eps=4, probe_n=8, bar_half=0.08, T=60, device="cpu", train_base=107000, eval_base=107500, file="")
    o.update(kw)
    return o


def _cell(run_s1, m, **kw):
    (r, _), = list(run_s1.compute_group((_opts(**kw), 3, 4, 0, [m])))
    return r


M_KEYS = ("lr", "fixed_noise", "fixed_noise_applied", "exec_h", "temporal_ens", "side_oracle", "act_norm", "width", "sample_steps", "probe_side_follow")


def test_runner_switches_off_write_no_new_fields_even_with_explicit_defaults():
    run_s1 = _run_s1()
    gold = json.loads((ROOT / "tests" / "data" / "golden_tiny_cell.json").read_text())
    for m in gold:
        r = _cell(run_s1, m, fixed_noise=False, exec_h=8, temporal_ens=None, side_oracle=False, act_norm="minmax", width=256, sample_steps=20, lr=1e-3)
        assert not any(k in r for k in M_KEYS)
        for k, v in gold[m].items():
            assert r[k] == v, (m, k)


def test_runner_switches_on_write_fields_and_run():
    run_s1 = _run_s1()
    r = _cell(run_s1, "FlowMatching", fixed_noise=True, exec_h=16, act_norm="zscore", width=32, sample_steps=5)
    assert (r["fixed_noise"], r["fixed_noise_applied"], r["exec_h"], r["act_norm"], r["width"], r["sample_steps"]) == (True, True, 16, "zscore", 32, 5)
    assert "temporal_ens" not in r and "side_oracle" not in r
    r2 = _cell(run_s1, "BC-MLP", fixed_noise=True)
    assert r2["fixed_noise"] is True and r2["fixed_noise_applied"] is False
    r3 = _cell(run_s1, "Diffusion", temporal_ens=0.01, episode_log=True)
    assert r3["temporal_ens"] == 0.01 and r3["_eplog"]["chunk_y"].shape[1] == 60
    r4 = _cell(run_s1, "FlowMatching", side_oracle=True, episode_log=True)
    base = _cell(run_s1, "FlowMatching")
    assert r4["side_oracle"] is True and 0.0 <= r4["probe_side_follow"] <= 1.0 and len(r4["probe_y"]) == 8
    assert r4["n_params"] == base["n_params"] + 256                    # one more obs column -> 256 more first-layer weights
    assert set(r4["_eplog"]["oracle_side"]) <= {-1, 1}
    r5 = _cell(run_s1, "FlowMatching", side_oracle=True)
    assert r5["probe_y"] == r4["probe_y"] and r5["success"] == r4["success"]       # deterministic


def test_runner_option_checks_and_defaults(monkeypatch):
    run_s1 = _run_s1()
    monkeypatch.setattr(sys, "argv", ["run_s1.py", "--tag", "x", "--train_base", "107000", "--eval_base", "107500"])
    a = run_s1.parse()
    assert (a.fixed_noise, a.exec_h, a.temporal_ens, a.side_oracle, a.act_norm, a.width, a.sample_steps) == (False, arm_eval.H_A, None, False, "minmax", 256, 20)
    from dpm.policies import _TorchPolicy
    assert _TorchPolicy().hidden == 256 and FlowMatching().euler_steps == 20 and DDPMPolicy().ddim_steps == 20
    for bad in (dict(temporal_ens=0.01, exec_h=16), dict(exec_h=17), dict(side_oracle=True, const_goal=True),
                dict(side_oracle=True, mmd=True), dict(side_oracle=True, d2=True)):
        with pytest.raises(SystemExit):
            run_s1.check_opts(bad)
    run_s1.check_opts(dict(temporal_ens=0.01, exec_h=8))


# ---- M2 pre-check
@pytest.mark.parametrize("n", (3, 8))
def test_expert_precheck_bar_half_024_with_jitter(n):
    """100 expert demos on eval-like tasks, q0 jitter sigma 0.02 (full), bar_half 0.24 -> success >= 0.98."""
    arm_eval.set_config(0.24, 60)
    ed = arm.generate_demos(n, 100, 200777, sweep="A", q0_sigma=0.02, q0_mode="full")
    assert ed.meta["success_rate"] >= 0.98


def test_lr_switch_default_bitwise_and_nondefault_changes_row():
    run_s1 = _run_s1()
    gold = json.loads((ROOT / "tests" / "data" / "golden_tiny_cell.json").read_text())
    r0 = _cell(run_s1, "FlowMatching")                                   # no lr key in opts -> default
    r1 = _cell(run_s1, "FlowMatching", lr=1e-3)
    assert "lr" not in r0 and "lr" not in r1
    for k, v in gold["FlowMatching"].items():
        assert r1[k] == v and r0[k] == v, k
    r2 = _cell(run_s1, "FlowMatching", lr=3e-4)
    assert r2["lr"] == 3e-4 and r2["final_loss"] != r0["final_loss"]
    import sys as _s
    _s.argv = ["run_s1.py", "--tag", "x", "--train_base", "107000", "--eval_base", "107500"]
    assert run_s1.parse().lr == 1e-3
