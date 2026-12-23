"""Tests for the tier C tools (docs/narm/tierC_addendum_6.md): scripts/narm_crossarm_eval.py (E1, E4) and scripts/narm_tierC_describe.py (E1-E4 rules).

A  E1 mixing logic: derangement; MixPolicy builds the full input from the recorded stream (own block live, other blocks from the stream / the donor episode /
   the initial observation); the single-arm `normal` view equals the full N-arm rollout bit for bit (real environment, scripted policy); shuffle leaves a
   policy without cross-arm input unchanged and changes one with it; donor side agreement; verification of a retrained row.
B  E4 geometry: why the runner's cross_y cannot be used (it is NaN for colliding arms), contact points against the runner's own segment test and bar_dist,
   plane crossing against the runner's cross_y, histogram bins.
C  plans and call lines: every planned cell has exactly one call line and a published row (real results, skipped when absent); the dry run.
D  rules of narm_tierC_describe (E1-E4): every rule returns each of its three phrases on hand-made inputs, boundary cases, the integrity gates stop the output.
E  output: no attribution words, rule lines carry exactly one fixed phrase, provenance and sha256 of every input, stale outputs removed.
Nothing here writes into results/, paper/ or .claude/worktrees/.  The whole file takes about 20 s; the two tests that load every published row and start a fresh
process (test_dry_run_passes, about 10 s of it) are skipped by `pytest -q -k "not dry_run"`.
"""
import json, math, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import narm_crossarm_eval as ce

REAL = ROOT / "results" / "narm"


# ------------------------------------------------------------------ scripted policies (deterministic, depend on the observation)
class ScriptedPolicy:
    """chunk = tanh(0.05 * obs @ W + b) repeated over the 16 steps.  coupled=False zeroes the cross-arm blocks of W."""

    def __init__(self, N, k, seed, coupled=True, scale=0.05):
        self.N, self.k = N, k
        r = np.random.default_rng(seed)
        D = k + 4
        W = r.normal(0, 1.5, (N * D, N * k))
        if not coupled:
            for i in range(N):
                for j in range(N):
                    if i != j:
                        W[i * D:(i + 1) * D, j * k:(j + 1) * k] = 0.0
        self.W, self.b, self.scale = W, r.normal(0, 0.5, (N * k,)), scale
        self.calls = []

    def sample(self, obs, n_samples=1, **kw):
        obs = np.asarray(obs, np.float32)
        self.calls.append(obs.copy())
        a = np.tanh(obs.astype(np.float64) @ self.W * self.scale + self.b)
        return np.repeat(a[:, None, :], 16, 1).astype(np.float32)


@pytest.fixture(scope="module")
def env():
    from dpm import arm_eval, narm
    arm_eval.set_config(0.16, 60)
    return narm


def tasks(narm, E, N, coupling="C1", seed=170500):
    goals, sides, _ = narm.sample_arm_tasks(E, seed, N, coupling)
    return goals, sides


# ------------------------------------------------------------------ A: E1 mixing logic
@pytest.mark.parametrize("E", [2, 3, 7, 300])
def test_derangement_has_no_fixed_point_and_is_one_cycle(E):
    for seed in (0, 1, 170500, 99):
        p = ce.derangement(E, seed)
        assert sorted(p.tolist()) == list(range(E))
        assert (p != np.arange(E)).all()
        x, n = 0, 0
        while True:                                          # Sattolo: a single cycle through all E episodes
            x = int(p[x]); n += 1
            if x == 0:
                break
        assert n == E
    assert (ce.derangement(E, 5) == ce.derangement(E, 5)).all()
    assert E < 4 or not (ce.derangement(E, 5) == ce.derangement(E, 6)).all()


def test_derangement_needs_two_episodes():
    with pytest.raises(ValueError):
        ce.derangement(1, 0)


def fake_stream(E, N, k, steps=8, seed=0):
    r = np.random.default_rng(seed)
    return [r.normal(size=(E, N * (k + 4))).astype(np.float32) for _ in range(steps)]


class EchoPolicy:
    """records the full input and returns an easily recognised chunk [E,16,N*k]."""

    def __init__(self, N, k):
        self.N, self.k, self.seen = N, k, []

    def sample(self, obs, n_samples=1, **kw):
        self.seen.append(np.array(obs, np.float32))
        E = len(obs)
        return np.broadcast_to(np.arange(self.N * self.k, dtype=np.float32), (E, 16, self.N * self.k)).copy()


@pytest.mark.parametrize("mode", ["normal", "shuffle", "frozen"])
@pytest.mark.parametrize("target", [0, 1, 3])
def test_mixpolicy_input_blocks(mode, target):
    E, N, k = 9, 4, 3
    D = k + 4
    stream = fake_stream(E, N, k)
    perm = ce.derangement(E, 3)
    pol = EchoPolicy(N, k)
    mp = ce.MixPolicy(pol, stream, perm, target, N, k, mode)
    live = np.random.default_rng(1).normal(size=(E, D)).astype(np.float32) + 100.0      # cannot coincide with any stream value
    for j in range(3):
        out = mp.sample(live + j)
        full = pol.seen[-1]
        t = slice(target * D, (target + 1) * D)
        assert np.array_equal(full[:, t], live + j)                           # the target arm sees its own CURRENT observation
        src = {"normal": stream[j], "shuffle": stream[j][perm], "frozen": stream[0]}[mode]
        mask = np.ones(N * D, bool); mask[t] = False
        assert np.array_equal(full[:, mask], src[:, mask])
        assert out.shape == (E, 16, k)
        assert np.array_equal(out[0, 0], np.arange(target * k, (target + 1) * k))   # only the target arm's slice of the chunk comes back
    same_target, changed = ce.other_blocks_changed(pol.seen[-1], stream[2], target, k)
    assert not same_target                                                      # live block differs from the recorded one in this test
    assert changed or mode == "normal"


def test_mixpolicy_stream_exhausted_and_bad_mode():
    stream = fake_stream(4, 2, 2, steps=2)
    mp = ce.MixPolicy(EchoPolicy(2, 2), stream, ce.derangement(4, 0), 0, 2, 2, "normal")
    mp.sample(np.zeros((4, 6), np.float32)); mp.sample(np.zeros((4, 6), np.float32))
    with pytest.raises(RuntimeError):
        mp.sample(np.zeros((4, 6), np.float32))
    with pytest.raises(ValueError):
        ce.MixPolicy(EchoPolicy(2, 2), stream, np.arange(4), 0, 2, 2, "mean")


def test_other_blocks_changed_helper():
    a = np.arange(24, dtype=np.float32).reshape(2, 12)
    b = a.copy(); b[:, 6:] += 1
    assert ce.other_blocks_changed(b, a, 0, 2) == (True, True)               # k = 2 -> D = 6, target 0 = columns 0-5
    assert ce.other_blocks_changed(a, a, 0, 2) == (True, False)
    c = a.copy(); c[:, 0] += 1
    assert ce.other_blocks_changed(c, a, 0, 2) == (False, False)


@pytest.mark.parametrize("coupled", [True, False])
def test_single_arm_normal_view_equals_full_rollout_bit_for_bit(env, coupled):
    narm = env
    N, k, E = 3, 2, 6
    goals, _ = tasks(narm, E, N)
    pol = ScriptedPolicy(N, k, seed=1, coupled=coupled)
    rec = ce.StreamRecorder(pol)
    full = narm.rollout_narm(rec, N, k, goals)
    assert len(rec.stream) == 8                                               # T = 60, 8 executed steps per chunk
    perm = ce.derangement(E, 1)
    for i in range(N):
        mp = ce.MixPolicy(pol, rec.stream, perm, i, N, k, "normal")
        r1 = narm.rollout_narm(mp, 1, k, goals[:, i:i + 1])["arms"]
        for f in ("event", "t_event", "side", "fail_type"):
            assert np.array_equal(np.asarray(r1[f])[:, 0], np.asarray(full["arms"][f])[:, i]), (i, f)
        assert np.array_equal(np.nan_to_num(np.asarray(r1["cross_y"])[:, 0], nan=9e9), np.nan_to_num(np.asarray(full["arms"]["cross_y"])[:, i], nan=9e9))


def test_shuffle_and_frozen_change_a_coupled_policy_and_not_an_uncoupled_one(env):
    narm = env
    N, k, E = 2, 2, 24
    goals, _ = tasks(narm, E, N)
    perm = ce.derangement(E, 4)
    out = {}
    for coupled in (False, True):
        pol = ScriptedPolicy(N, k, seed=1, coupled=coupled, scale=2.0)
        rec = ce.StreamRecorder(pol)
        res = narm.rollout_narm(rec, N, k, goals, record_traj=True)
        var = ce.eval_variants(narm.rollout_narm, pol, rec.stream, perm, goals, None, k)
        out[coupled] = (res, var)
    res, var = out[False]
    for v in ce.VARIANTS:                                                   # no cross-arm input: nothing can change
        for i in range(N):
            assert np.array_equal(np.asarray(var[v][i]["event"])[:, 0], np.asarray(res["arms"]["event"])[:, i])
    res, var = out[True]
    changed = [not np.array_equal(np.asarray(var[v][i]["event"])[:, 0], np.asarray(res["arms"]["event"])[:, i]) or
               not np.array_equal(np.nan_to_num(np.asarray(var[v][i]["cross_y"])[:, 0], nan=9e9), np.nan_to_num(np.asarray(res["arms"]["cross_y"])[:, i], nan=9e9))
               for v in ce.VARIANTS for i in range(N)]
    assert any(changed)


def test_donor_side_match_and_agree_counts():
    sides = np.array([[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1]])    # C1: four episodes, two with each side
    perm = np.array([1, 2, 3, 0])                                           # donors: e0 <- e1 (same), e1 <- e2 (other), e2 <- e3 (same), e3 <- e0 (other)
    m = ce.donor_side_match(sides, perm, 0)
    assert m.tolist() == [1.0, 0.0, 1.0, 0.0]
    sides0 = np.array([[1, 1, -1], [1, -1, -1], [-1, 1, 1]])                # C0: a fraction over the other arms
    m0 = ce.donor_side_match(sides0, np.array([1, 2, 0]), 0)
    assert m0.tolist() == [0.0, 1.0, 0.5]
    assert np.isnan(ce.donor_side_match(np.array([[1], [-1]]), np.array([1, 0]), 0)).all()
    arms = [dict(event=np.array([[1], [2], [1], [1]]))]                       # shuffle outcomes of the four episodes
    normal = np.array([[1], [1], [1], [2]])                                  # normal outcomes of the same episodes (arm 0)
    c = ce.agree_counts(arms, [m], normal)[0]
    assert (c["n_agree"], c["succ_agree"], c["succ_agree_normal"], c["n_conflict"], c["succ_conflict"], c["succ_conflict_normal"], c["n_mixed"]) == (2, 2, 2, 2, 1, 1, 0)


def test_arm_counts_shares_add_up(env):
    narm = env
    goals, _ = tasks(narm, 12, 2)
    res = narm.rollout_narm(ScriptedPolicy(2, 2, 0), 2, 2, goals)
    c = ce.arm_counts(res["arms"])
    for i in range(2):
        assert abs(c["success"][i] + c["collision"][i] + c["timeout"][i] - 1.0) < 1e-12
        assert c["n_side_plus"][i] + c["n_side_minus"][i] + c["n_side_none"][i] == 12


def _row(**kw):
    r = {f: 1 for f in ce.tf.SETTING_FIELDS}
    r.update({f: 1 for f in ("n_chunks", "n_params", "demo_sha", "expert_success")})
    r.update(norm_success=0.7, s_arm=0.7, collision=0.2, timeout=0.1, final_loss=0.01)
    r.update(kw)
    return r


def test_verify_row_cases():
    pub = _row()
    assert ce.verify_row(_row(), pub)["ok"]
    assert not ce.verify_row(_row(norm_success=0.7 + 1e-9), pub)["ok"]
    assert ce.verify_row(_row(norm_success=0.7 + 1e-14), pub)["ok"]
    assert not ce.verify_row(_row(demo_sha="x"), pub)["ok"]
    assert not ce.verify_row(_row(seed=2), pub)["ok"]
    assert not ce.verify_row(_row(collision=0.25), pub)["ok"]
    v = ce.verify_row(_row(final_loss=0.02), pub)
    assert v["ok"] and abs(v["final_loss_abs_diff"] - 0.01) < 1e-12              # the loss is recorded, not gating (as in narm_traj_figure)
    assert ce.verify_row(_row(), None) == dict(ok=False, published_found=False)


# ------------------------------------------------------------------ B: E4 geometry
def test_runner_cross_y_is_nan_for_colliding_arms_while_contact_points_exist(env):
    narm = env
    N, k, E = 2, 2, 12
    goals, _ = tasks(narm, E, N)
    pol = ScriptedPolicy(N, k, seed=0)                                        # seed 0: 12 of 24 arm-episodes collide, none has a cross_y
    res = narm.rollout_narm(pol, N, k, goals, record_traj=True)
    a = res["arms"]
    col = a["event"] == 2
    assert col.sum() == 12
    assert not np.isfinite(a["cross_y"][col]).any()
    cp = ce.contact_points(res["traj"], a["event"], a["t_event"], 0.16)
    assert np.isfinite(cp[col]).all() and np.isnan(cp[~col]).all()
    from dpm import arm
    d = arm.bar_dist(cp[col])
    assert (d < 1e-9).all() and (d > -0.02).all()                             # on the bar's skin (touching), not deep inside
    assert (np.abs(cp[col][:, 1]) <= 0.17 + 1e-9).all()
    assert (cp[col][:, 0] >= 0.79 - 1e-9).all() and (cp[col][:, 0] <= 0.81 + 1e-9).all()


def test_first_contact_is_the_first_interpolation_point_inside_the_bar():
    p0, p1 = np.array([0.70, 0.05]), np.array([0.84, 0.05])
    c = ce.first_contact(p0, p1, 0.16)
    t = np.linspace(0, 1, 9)[1:]
    pts = p0 + t[:, None] * (p1 - p0)
    inside = np.flatnonzero(ce.bar_dist_np(pts, 0.16) < 0)
    assert np.allclose(c, pts[inside[0]])
    assert ce.first_contact(p0, np.array([0.76, 0.05]), 0.16) is None
    assert ce.first_contact(np.array([0.70, 0.30]), np.array([0.84, 0.30]), 0.16) is None      # passes above the bar tip
    assert ce.first_contact(np.array([0.70, 0.168]), np.array([0.84, 0.168]), 0.16) is not None  # clips the end cap (0.16 + 0.01)


def test_bar_dist_np_equals_the_runner_function():
    from dpm import arm
    arm.BAR_HALF = 0.16
    r = np.random.default_rng(0)
    p = np.stack([r.uniform(0.7, 0.9, 200), r.uniform(-0.3, 0.3, 200)], -1)
    assert np.allclose(ce.bar_dist_np(p, 0.16), arm.bar_dist(p))


def test_plane_crossing_equals_the_runners_cross_y_where_it_exists(env):
    narm = env
    N, k, E = 2, 2, 12
    goals, _ = tasks(narm, E, N)
    for seed in (1, 3):
        res = narm.rollout_narm(ScriptedPolicy(N, k, seed), N, k, goals, record_traj=True)
        yp = ce.plane_crossing(res["traj"])
        m = np.isfinite(res["arms"]["cross_y"])
        assert np.allclose(yp[m], res["arms"]["cross_y"][m], atol=1e-12)
    synth = np.zeros((1, 1, 5, 2))
    synth[0, 0, :, 0] = [0.70, 0.76, 0.79, 0.83, 0.90]
    synth[0, 0, :, 1] = [0.0, 0.01, 0.02, 0.06, 0.2]
    assert abs(ce.plane_crossing(synth)[0, 0] - (0.02 + 0.25 * 0.04)) < 1e-12      # crosses between steps 2 and 3 at w = 0.25
    synth[0, 0, :, 0] = 0.7
    assert np.isnan(ce.plane_crossing(synth)[0, 0])


def test_u_hist_bins():
    u = np.array([0.0, 0.2499, 0.25, 0.49, 0.5, 0.99, 1.0, 1.06, 1.0625, 1.3, 1.99, 2.0, 7.0, np.nan])
    h = ce.u_hist(u)
    assert len(h) == len(ce.U_EDGES) - 1 and sum(h) == 13
    assert h == [2, 2, 1, 1, 2, 1, 1, 1, 2]


def test_plan_sizes_and_uniqueness():
    for exp, n in (("e1", 144), ("e4", 99)):
        c = ce.plan(exp)
        assert len(c) == n and len(set(c)) == n
    e1 = ce.plan("e1")
    assert {x[0] for x in e1} == {"C0", "C1"} and {x[4] for x in e1} == {200, 800}
    assert sum(x[0] == "C1" for x in e1) == 96 and sum(x[0] == "C0" for x in e1) == 48
    assert {x[5] for x in e1 if x[0] == "C1"} == set(range(12)) and {x[5] for x in e1 if x[0] == "C0"} == set(range(6))
    e4 = ce.plan("e4")
    assert {(x[1], x[4]) for x in e4} == {("MIP", 800), ("MIP", 3200), ("MIP-L", 3200)} and {x[5] for x in e4} == {0, 1, 2}
    assert {(x[2], x[3]) for x in e4} == set(ce.C0_CONFIGS)
    with pytest.raises(SystemExit):
        ce.plan("e5")


# ------------------------------------------------------------------ C: call lines and published rows (real results)
@pytest.fixture(scope="module")
def published():
    if not all((REAL / d).is_dir() for d in ("main", "c1", "capmatch")):
        pytest.skip("results/narm main / c1 / capmatch not available")
    return ce.load_published(ROOT)


@pytest.mark.parametrize("exp", ["e1", "e4"])
def test_every_planned_cell_has_a_published_row_and_one_call_line(published, exp):
    for c in ce.plan(exp):
        assert c in published, c
        coupling, lab, N, k, n, s = c
        f, tok = ce.find_call(lab, coupling, N, k, n, s)
        assert "--methods" in tok


def test_model_labels_of_published_rows(published):
    labs = {k[1] for k in published}
    assert labs == {"MIP", "MIP-L"}
    r = published[("C0", "MIP-L", 1, 32, 200, 0)]
    assert (r["width"], r["steps"]) == (1024, 48000)


@pytest.mark.skipif(not (ROOT / ".claude/worktrees/narm-run").is_dir(), reason="needs the pinned worktree")
@pytest.mark.parametrize("exp", ["e1", "e4"])
def test_dry_run_passes(published, exp):
    """in a fresh process (the pinned worktree's dpm must be the first one imported); nothing is trained."""
    import subprocess
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "narm_crossarm_eval.py"), "--exp", exp, "--dry-run"], cwd=ROOT, capture_output=True, text=True, timeout=300,
                       env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "missing published row: 0" in r.stdout and "derived settings differing from the published row: 0" in r.stdout


# ------------------------------------------------------------------ D: rules of narm_tierC_describe
import narm_tierC_describe as d
ce = d.ce

CONS, INCONS, CANT = d.CONS, d.INCONS, d.CANT
_noise = np.random.default_rng(0).normal(0, 0.004, 12)
_noise6 = np.random.default_rng(1).normal(0, 0.004, 6)


def e1_inputs(gap=0.15, sh_drop=0.10, fr_drop=0.10, c0_sh=0.0, c0_fr=0.0, c0_published_level=0.70, conf_drop=None):
    c0p = c0_published_level + _noise
    c1n = c0p + gap + _noise
    c0n = c0_published_level + _noise6
    return dict(c1_normal=c1n, c1_shuffle=c1n - sh_drop + _noise, c1_frozen=c1n - fr_drop + _noise, c0_normal=c0n, c0_shuffle=c0n - c0_sh + _noise6,
                c0_frozen=c0n - c0_fr + _noise6, c0_published=c0p, c1_conflict_drop=(2 * sh_drop if conf_drop is None else conf_drop) + _noise)     # all conflicts lose 2x the all-episode drop (half of the episodes conflict)


def test_e1_returns_all_three_phrases_for_shuffle_and_frozen():
    r = d.e1_rule(**e1_inputs(sh_drop=0.14, fr_drop=0.14))                 # removes ~93 % of the gain
    assert r["rules"] == {"shuffle": CONS, "frozen": CONS, "combined": CONS}
    r = d.e1_rule(**e1_inputs(sh_drop=0.01, fr_drop=0.01))                 # removes ~7 %
    assert r["rules"] == {"shuffle": INCONS, "frozen": INCONS, "combined": INCONS}
    r = d.e1_rule(**e1_inputs(sh_drop=0.05, fr_drop=0.05, conf_drop=0.05))   # ~33 %, between 0.20 and 0.50
    assert r["rules"] == {"shuffle": CANT, "frozen": CANT, "combined": CANT}


def test_e1_combined_is_cannot_tell_when_the_two_variants_disagree():
    r = d.e1_rule(**e1_inputs(sh_drop=0.14, fr_drop=0.01))
    assert (r["rules"]["shuffle"], r["rules"]["frozen"], r["rules"]["combined"]) == (CONS, INCONS, CANT)


def test_e1_gates():
    r = d.e1_rule(**e1_inputs(gap=0.02, sh_drop=0.0, fr_drop=0.0))         # no C1 gain to explain
    assert r["rules"]["combined"] == CANT
    r = d.e1_rule(**e1_inputs(sh_drop=0.14, fr_drop=0.14, c0_sh=0.10))      # the shuffle moves a C0 model by 0.10: the procedure itself is not null
    assert r["rules"]["shuffle"] == CANT and not r["shuffle"]["gate"]
    r = d.e1_rule(**e1_inputs(sh_drop=0.14, fr_drop=0.14, c0_fr=0.20))      # frozen alone removes more from C0 than the whole C1 gain
    assert r["rules"]["frozen"] == CANT and not r["frozen"]["gate"]


def test_e1_boundaries_of_the_share():
    base = e1_inputs(gap=0.20, sh_drop=0.0, fr_drop=0.0)
    n = np.zeros(12)
    for drop, want in ((0.30, CONS), (0.02, INCONS)):
        inp = dict(base)
        inp["c1_shuffle"] = np.asarray(inp["c1_normal"]) - drop           # exact, no noise: the share's interval is a point
        inp["c1_conflict_drop"] = np.full(12, drop)
        inp["c1_frozen"] = np.asarray(inp["c1_normal"]) - drop
        r = d.e1_rule(**inp)
        assert r["rules"]["shuffle"] == want


def test_e2_share_rule_all_outcomes():
    r4 = np.random.default_rng(2).normal(0.0140, 0.003, 12)
    for x8_mean, want_phrase, want_shape in ((0.0070, CONS, "declines, as 1/N"), (0.0005, INCONS, "declines more than 1/N"),
                                              (0.0095, INCONS, "declines less than 1/N"), (0.0300, INCONS, "no decline")):
        x8 = np.random.default_rng(3).normal(x8_mean, 0.0010, 12)
        r = d.e2_share_rule(x8, r4)
        assert r["phrase"] == want_phrase and want_shape in r["shape"], (x8_mean, r["shape"], r["d_vs_n4"], r["d_vs_half"])
    flat = d.e2_share_rule(np.random.default_rng(3).normal(0.0140, 0.0010, 12), r4)                  # excess stays at the N = 4 level
    assert flat["phrase"] == INCONS and "flat or weaker" in flat["shape"], flat["shape"]
    noisy = d.e2_share_rule(np.random.default_rng(4).normal(0.0070, 0.02, 12), r4)
    assert noisy["phrase"] == CANT
    zero4 = d.e2_share_rule(np.random.default_rng(5).normal(0.0070, 0.0015, 12), np.random.default_rng(6).normal(0.0, 0.004, 12))
    assert zero4["phrase"] == CANT and "not above 0" in zero4["shape"]


def test_e2_primary_rule_three_returns_and_boundaries():
    def run(mean, sd=0.02):
        z = np.random.default_rng(7).normal(size=12)
        z = (z - z.mean()) / z.std(ddof=1)                                   # exact mean and sd so the interval is known
        return d.e2_rule(mean + sd * z)
    c = run(0.22)
    assert c["phrase"] == CONS and c["rise8"]["lo"] > 0.10
    assert run(0.02)["phrase"] == INCONS and run(0.02)["rise8"]["hi"] < 0.05
    assert run(0.075)["phrase"] == CANT                                      # between the two bars
    assert run(0.12, sd=0.08)["phrase"] == CANT                              # mean above 0.10 but the interval reaches below it
    # exact boundaries: lower bound == 0.10 is NOT consistent (strict >), upper bound == 0.05 is NOT inconsistent (strict <)
    assert d.e2_rule(np.full(12, 0.10))["phrase"] == CANT                    # zero spread: lo = hi = 0.10
    assert d.e2_rule(np.full(12, 0.1001))["phrase"] == CONS
    assert d.e2_rule(np.full(12, 0.05))["phrase"] == CANT                    # hi == 0.05 is NOT inconsistent (strict <)
    assert d.e2_rule(np.full(12, 0.0499))["phrase"] == INCONS


def test_rank_split_gap_rule():
    v = [0.373, 0.423, 0.383, 0.453, 0.593, 0.737, 0.760, 0.363, 0.827, 0.753, 0.463, 0.420]       # published (1,32) n=200 MIP-L, lr 1e-3
    low, high, gap = d.rank_split(v)
    assert low == [0, 1, 2, 3, 4, 7, 10, 11] and high == [5, 6, 8, 9] and abs(gap - (0.737 - 0.593)) < 1e-9
    assert d.rank_split([0.5] * 12) is None
    assert d.rank_split([0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]) is None      # a single low seed: smaller than the minimum group


LOW, HIGH = [0, 1, 2, 3, 4, 7, 10, 11], [5, 6, 8, 9]


def e3_success(low_val, high_val, jitter=0.0):
    r = np.random.default_rng(0)
    return {**{s: low_val + jitter * r.normal() for s in LOW}, **{s: high_val + jitter * r.normal() for s in HIGH}}


def test_e3_label_all_outcomes():
    assert d.e3_label(e3_success(0.78, 0.80), LOW, HIGH)["phrase"] == CONS                     # low group gone
    assert d.e3_label(e3_success(0.78, 0.80), LOW, HIGH)["label"] == "low group gone"
    assert d.e3_label(e3_success(0.43, 0.77), LOW, HIGH)["label"] == "low group stays"
    assert d.e3_label(e3_success(0.43, 0.77), LOW, HIGH)["phrase"] == INCONS
    assert d.e3_label(e3_success(0.45, 0.50), LOW, HIGH)["label"] == "all lower"
    assert d.e3_label(e3_success(0.45, 0.50), LOW, HIGH)["phrase"] == CANT
    mid = d.e3_label(e3_success(0.62, 0.80), LOW, HIGH)                                        # in between: neither
    assert mid["label"] == "undetermined" and mid["phrase"] == CANT
    few = e3_success(0.78, 0.80)
    for s in LOW[:3]:
        few[s] = 0.40                                                                           # mean still >= 0.70?  5 of 8 at 0.78 = 0.6 -> no, so use 6 of 8
    assert d.e3_label(few, LOW, HIGH)["label"] != "low group gone"


def test_e3_boundaries():
    exact = d.e3_label(e3_success(0.70, 0.80), LOW, HIGH)
    assert exact["label"] == "low group gone"                                                   # mean exactly 0.70, all >= 0.65
    s = e3_success(0.78, 0.80)
    s[LOW[0]], s[LOW[1]] = 0.60, 0.60                                                           # 6 of 8 at 0.78, two at 0.60: mean 0.7350, 6 >= 0.65
    assert d.e3_label(s, LOW, HIGH)["label"] == "low group gone"
    s[LOW[2]] = 0.60                                                                            # only 5 of 8 at or above 0.65
    assert d.e3_label(s, LOW, HIGH)["label"] != "low group gone"


def test_e3_rule_needs_both_rates_to_agree():
    a = d.e3_label(e3_success(0.78, 0.80), LOW, HIGH)
    b = d.e3_label(e3_success(0.43, 0.77), LOW, HIGH)
    assert d.e3_rule({"0.0003": a, "0.0001": a})["phrase"] == CONS
    assert d.e3_rule({"0.0003": b, "0.0001": b})["phrase"] == INCONS
    r = d.e3_rule({"0.0003": a, "0.0001": b})
    assert r["phrase"] == CANT and not r["same_at_both"]


def e4_units(q, n_col=40, seen_first=True):
    """units with the given list of central shares; each unit = n_col colliders, round(q * n_col) of them central."""
    out = {}
    for j, qq in enumerate(q):
        k = round(qq * n_col)
        out[(4, 4, j)] = [0.1] * k + [0.9] * (n_col - k)
    return out


def test_e4_set_rule_all_outcomes():
    assert d.e4_set_rule(e4_units([0.8] * 33))["phrase"] == CONS
    assert d.e4_set_rule(e4_units([0.2] * 33))["phrase"] == INCONS
    assert d.e4_set_rule(e4_units([0.5] * 33))["phrase"] == CANT
    assert d.e4_set_rule(e4_units([0.8] * 10))["phrase"] == CANT                                # fewer than 20 defined units
    few = {k: v[:5] for k, v in e4_units([0.8] * 33).items()}
    r = d.e4_set_rule(few)
    assert r["phrase"] == CANT and r["n_defined"] == 0                                         # < 20 colliders each: not defined
    mixed = d.e4_set_rule(e4_units([0.9] * 16 + [0.3] * 17))                                    # median ~0.3-0.9 boundary, 16/33 units >= 0.5
    assert mixed["phrase"] == CANT


def test_e4_central_share_threshold_uses_strict_less_than():
    u = {(0, 0, j): [0.5] * 20 for j in range(20)}                                              # u == 0.5 is not central
    r = d.e4_set_rule(u)
    assert r["median"] == 0.0 and r["phrase"] == INCONS


def rows_e4(q800, q3200, ql=None, seen_q=None):
    rows = []
    for lab, n, q in (("MIP", 800, q800), ("MIP", 3200, q3200), ("MIP-L", 3200, ql if ql is not None else q3200)):
        for j, ((N, k), s) in enumerate([(c, s) for c in d.ce.C0_CONFIGS for s in range(3)]):
            qq = seen_q if (seen_q is not None and (lab, n, N, k, s) == d.E4_SEEN_UNIT) else q
            kk = round(qq * 40)
            rows.append(dict(model=lab, n_demos=n, n_arms=N, n_links=k, seed_idx=s, u_contact=[0.1] * kk + [0.9] * (40 - kk)))
    return rows


def test_e4_rule_combines_sets_and_is_robust_to_the_seen_unit():
    assert d.e4_rule(rows_e4(0.8, 0.8))["combined"] == CONS
    assert d.e4_rule(rows_e4(0.8, 0.2))["combined"] == CANT                                     # sets disagree
    assert d.e4_rule(rows_e4(0.2, 0.2))["combined"] == INCONS
    sens = d.e4_rule(rows_e4(0.8, 0.8, seen_q=0.1), drop_seen=True)
    assert sens["sets"]["MIP n=800"]["n_defined"] == 32 and sens["combined"] == CONS


def test_welch_and_ci_helpers():
    a, b = np.arange(12) * 0.01, np.arange(12) * 0.01 + 0.05
    w = d.welch(b, a)
    assert abs(w["mean"] - 0.05) < 1e-12 and w["lo"] < 0.05 < w["hi"]
    c = d.ci(a)
    assert c["lo"] < c["mean"] < c["hi"]
    assert abs(d.tail_mean(list(range(100))) - np.mean(range(90, 100))) < 1e-12 and d.tail_mean([1.0, 3.0]) == 2.0


# ------------------------------------------------------------------ E: integrity gates and output (fabricated results trees under tmp_path)
FORBIDDEN = ("because", "caused by", "therefore proves", "proves", "demonstrates that", "mechanism is", "due to", "explains why", "the reason is", "confirms")


def fake_pub(configs, ns, label="MIP", coupling="C1", seeds=12, width=512, steps=24000, **kw):
    kw.setdefault("norm_success", 0.7)
    rows = {}
    for (N, k) in configs:
        for n in ns:
            for s in range(seeds):
                rows[(coupling, label, N, k, n, s)] = dict(method="MIP", coupling=coupling, n_arms=N, n_links=k, n_demos=n, seed_idx=s, width=width, steps=steps, demo_sha=f"d{N}{k}{n}{s}",
                                                        eval_seed=170500 + s, seed=170000 + s, demo_seed=270000 + s, **kw)
    return rows


GOOD_PROV = dict(git_sha="5b1642dbb9c9c59fefbb2eede610719fa55f79b0", git_dirty=False, torch_version=d.TORCH_REQ)


def e3_rows(tag, kind, lr, success, pub):
    rows = []
    for s in range(12):
        label = "MIP-L" if kind == "L" else "MIP"
        p = pub[("C0", label, 1, 32, 200, s)]
        rows.append(dict(method="MIP", coupling="C0", n_arms=1, n_links=32, n_demos=200, seed_idx=s, width=1024 if kind == "L" else 512, steps=48000 if kind == "L" else 24000,
                         act_norm="minmax", lr=lr, norm_success=success[s], success=0.5, collision=0.3, timeout=0.2, expert_success=0.95, final_loss=0.001,
                         loss_curve=[0.002] * 99 + [0.001], demo_sha=p["demo_sha"], eval_seed=p["eval_seed"], seed=p["seed"], demo_seed=p["demo_seed"], **GOOD_PROV))
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


@pytest.fixture()
def e3_tree(tmp_path):
    pub = {**fake_pub([(1, 32)], [200], "MIP-L", "C0", width=1024, steps=48000), **fake_pub([(1, 32)], [200], "MIP", "C0")}
    pubv = [0.373, 0.423, 0.383, 0.453, 0.593, 0.737, 0.760, 0.363, 0.827, 0.753, 0.463, 0.420]
    for s in range(12):
        pub[("C0", "MIP-L", 1, 32, 200, s)]["norm_success"] = pubv[s]
    res = tmp_path / "results" / "narm"
    for (kind, lr), tag in d.E3_TAGS.items():
        succ = e3_success(0.78, 0.80)
        write_jsonl(res / "tierC" / f"{tag}.jsonl", e3_rows(tag, kind, lr, succ, pub))
    return res, pub


def test_e3_end_to_end_and_output_properties(e3_tree, tmp_path):
    res, pub = e3_tree
    out = tmp_path / "out"
    rc = d.run("e3", res, out, published=pub)
    assert rc == 0
    md = (out / "tierC_e3.md").read_text()
    assert md.count(d.RULE_LINE) == 3                                                           # two learning rates + the combined line
    assert md.count(CONS) >= 3 and "low group gone" in md
    for w in FORBIDDEN:
        assert w not in md.lower(), w
    js = json.loads((out / "tierC_e3.json").read_text())
    assert js["inputs"] and all(len(i["sha256"]) == 64 for i in js["inputs"]) and js["provenance"]["git_sha"]
    assert "追加實驗" in md and "B1" in md and "R1–R35" in md


def test_e3_integrity_failures_stop_the_output(e3_tree, tmp_path):
    res, pub = e3_tree
    out = tmp_path / "out"
    p = res / "tierC" / "e3_L_lr0001.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    for mutate in (lambda r: r.pop(), lambda r: r[0].update(lr=1e-3), lambda r: r[0].update(demo_sha="zz"), lambda r: r[0].update(git_dirty=True),
                   lambda r: r[0].update(norm_success=float("nan")), lambda r: r.append(dict(r[0])), lambda r: r[0].update(width=512),
                   lambda r: r[0].update(timeout=0.9), lambda r: r[0].update(torch_version="2.14.1+cpu")):
        bad = [dict(x) for x in rows]
        mutate(bad)
        write_jsonl(p, bad)
        (out).mkdir(exist_ok=True)
        (out / "tierC_e3.md").write_text("STALE")
        assert d.run("e3", res, out, published=pub) == 1
        md = (out / "tierC_e3.md").read_text()
        assert "完整性檢查沒有通過" in md and "STALE" not in md and d.RULE_LINE not in md
    write_jsonl(p, rows)
    (res / "tierC" / "e3_M_lr0003.jsonl").unlink()
    assert d.run("e3", res, out, published=pub) == 1                                            # a missing file


def test_e3_refuses_when_the_published_run_has_no_low_group(e3_tree, tmp_path):
    res, pub = e3_tree
    for s in range(12):
        pub[("C0", "MIP-L", 1, 32, 200, s)]["norm_success"] = 0.8
    assert d.run("e3", res, tmp_path / "o", published=pub) == 1


def test_e2_end_to_end_and_integrity(tmp_path):
    res = tmp_path / "results" / "narm"
    pub = {}
    for (c, m) in (("C1", "FlowMatching"), ("C1", "MIP"), ("C0", "FlowMatching"), ("C0", "MIP")):
        for (N, k) in ([(2, 8), (2, 16), (4, 4), (4, 8)] if c == "C1" or m == "MIP" else [(8, 2), (8, 4)]) + ([(8, 2), (8, 4)] if c == "C0" and m == "MIP" else []):
            for n in d.NS:
                for s in range(12):
                    ns_ = 0.99 if m == "FlowMatching" else (0.80 if (c == "C0" and N < 8) else 0.975)
                    pub[(c, m, N, k, n, s)] = dict(method=m, coupling=c, n_arms=N, n_links=k, n_demos=n, seed_idx=s, norm_success=ns_, demo_sha="x", eval_seed=170500 + s,
                                                  seed=170000 + s, demo_seed=270000 + s)
    rows = []
    for m, (an, w, st) in (("FlowMatching", ("zscore", 1024, 48000)), ("MIP", ("minmax", 512, 24000))):
        for (N, k) in d.E2_CONFIGS:
            for n in d.NS:
                for s in range(12):
                    r = dict(pub[("C0", m, N, k, n, s)])
                    r.update(coupling="C1", act_norm=an, width=w, steps=st, lr=1e-3, train_seed_offset=0, arm_perm="none", success=0.9, collision=0.05, timeout=0.05, expert_success=0.95,
                             final_loss=0.01, demo_sha=f"nd{N}{k}{n}{s}", norm_success=(0.99 if m == "FlowMatching" else 0.985 + 0.0001 * s), **GOOD_PROV)
                    rows.append(r)
    write_jsonl(res / "tierC" / "e2_s0.jsonl", [r for r in rows if r["seed_idx"] < 6])
    write_jsonl(res / "tierC" / "e2_s6.jsonl", [r for r in rows if r["seed_idx"] >= 6])
    assert d.run("e2", res, tmp_path / "o", published=pub) == 0
    md = (tmp_path / "o" / "tierC_e2.md").read_text()
    assert md.count(d.RULE_LINE) == 2 and "N＝8" in md and "rise8" in md
    assert json.loads((tmp_path / "o" / "tierC_e2.json").read_text())["rule"]["phrase"] == INCONS          # C1 0.985 vs C0 0.975: rise 0.01 < 0.05
    assert abs(json.loads((tmp_path / "o" / "tierC_e2.json").read_text())["rise_seen"]["N=2"]["mean"] - 0.175) < 1e-9
    for w in FORBIDDEN:
        assert w not in md.lower()
    bad = [dict(r) for r in rows]
    bad[0]["seed"] = 1
    write_jsonl(res / "tierC" / "e2_s0.jsonl", [r for r in bad if r["seed_idx"] < 6])
    assert d.run("e2", res, tmp_path / "o", published=pub) == 1
    bad = [dict(r) for r in rows if not (r["method"] == "MIP" and r["n_demos"] == 50 and r["seed_idx"] == 0 and r["n_links"] == 2)]
    write_jsonl(res / "tierC" / "e2_s0.jsonl", [r for r in bad if r["seed_idx"] < 6])
    assert d.run("e2", res, tmp_path / "o", published=pub) == 1


def test_missing_input_dir_returns_failure(tmp_path):
    for e in ("e1", "e2", "e3", "e4"):
        assert d.run(e, tmp_path / "none", tmp_path / "o", published={}) == 1


def test_statement_and_no_attribution_words_in_the_script():
    s = d.STATEMENT
    assert "B1" in s and "C3" in s and "R1–R35" in s and "不是登記分析" in s
    src = Path(d.__file__).read_text().lower()
    for w in ("caused by", "proves that", "demonstrates that", "due to the"):
        assert w not in src, w


def e1_fake(tmp_path, gap=0.15, sh=0.14, fr=0.14):
    res = tmp_path / "results" / "narm"
    pub = {}
    for coupling, S in (("C0", 12), ("C1", 12)):
        pub.update(fake_pub(ce.C1_CONFIGS, (200, 800), "MIP", coupling, S, norm_success=0.70))
    for k in (8, 16):
        pub.update(fake_pub([(1, k)], (200, 800), "MIP", "C0", 12, norm_success=0.74))
    rows = []
    for coupling, S in (("C1", 12), ("C0", 6)):
        for (N, k) in ce.C1_CONFIGS:
            for n in (200, 800):
                for s in range(S):
                    ex = 0.95
                    nrm = (0.70 + (gap if coupling == "C1" else 0.0)) + 0.002 * s
                    sh_v = nrm - (sh if coupling == "C1" else 0.0)
                    fr_v = nrm - (fr if coupling == "C1" else 0.0)
                    one = lambda v: dict(success=[v * ex] * N, collision=[(1 - v * ex) / 2] * N, timeout=[(1 - v * ex) / 2] * N, n_side_plus=[1] * N, n_side_minus=[1] * N, n_side_none=[0] * N)
                    r = dict(exp="e1", model="MIP", coupling=coupling, n_arms=N, n_links=k, n_demos=n, seed_idx=s, smoke=False, expert_success=ex, eval_eps=300,
                             demo_sha=pub[(coupling, "MIP", N, k, n, s)]["demo_sha"], runner_git_sha=GOOD_PROV["git_sha"], runner_git_dirty=False, runner_torch=d.TORCH_REQ,
                             script=dict(git_sha="abc", git_dirty=False, argv=["x"]), full=dict(success=nrm * ex, collision=0.0, timeout=0.0),
                             verify=dict(ok=True), intercept_s_arm_equals_row=True, perm_fixed_points=0, selfcheck_normal_single_arm_equals_full={"0": True, f"{N - 1}": True},
                             variants=dict(shuffle=one(sh_v), frozen=one(fr_v)))
                    if coupling == "C1":
                        r["shuffle_donor_agree"] = [dict(n_agree=150, succ_agree=140, succ_agree_normal=140, n_conflict=150, succ_conflict=int(150 * (0.85 - sh) ), succ_conflict_normal=140, n_mixed=0)] * N
                    rows.append(r)
    write_jsonl(res / "tierC" / "e1" / "e1.jsonl", rows)
    return res, pub, rows


def test_e1_end_to_end_and_integrity(tmp_path):
    res, pub, rows = e1_fake(tmp_path)
    out = tmp_path / "o"
    assert d.run("e1", res, out, published=pub) == 0
    md = (out / "tierC_e1.md").read_text()
    assert md.count(d.RULE_LINE) == 3 and CONS in md
    for w in FORBIDDEN:
        assert w not in md.lower()
    for mutate in (lambda r: r[0]["verify"].update(ok=False), lambda r: r[0].update(perm_fixed_points=1), lambda r: r[0].update(smoke=True),
                   lambda r: r[0]["script"].update(git_dirty=True), lambda r: r[0].update(selfcheck_normal_single_arm_equals_full={"0": False}),
                   lambda r: r[0].update(demo_sha="zz"), lambda r: r.pop(), lambda r: r.append(dict(r[0])), lambda r: r[0]["variants"]["shuffle"]["success"].pop(),
                   lambda r: r[0]["variants"]["frozen"]["timeout"].__setitem__(0, 0.9), lambda r: r[0].update(eval_eps=100), lambda r: r[0]["shuffle_donor_agree"][0].update(n_conflict=0), lambda r: r[0].pop("intercept_s_arm_equals_row"),
                   lambda r: r[0]["shuffle_donor_agree"][0].update(succ_conflict=999)):
        import copy
        bad = copy.deepcopy(rows)
        mutate(bad)
        write_jsonl(res / "tierC" / "e1" / "e1.jsonl", bad)
        assert d.run("e1", res, out, published=pub) == 1
        assert d.RULE_LINE not in (out / "tierC_e1.md").read_text()


def e4_fake(tmp_path, q=0.8):
    res = tmp_path / "results" / "narm"
    pub = {}
    rows = []
    for (N, k) in ce.C0_CONFIGS:
        for s in range(3):
            for lab, n in (("MIP", 800), ("MIP", 3200), ("MIP-L", 3200)):
                pub[("C0", lab, N, k, n, s)] = dict(demo_sha=f"d{N}{k}{n}{s}")
                kk = round(q * 40)
                u = [0.1] * kk + [0.9] * (40 - kk)
                rows.append(dict(exp="e4", model=lab, coupling="C0", n_arms=N, n_links=k, n_demos=n, seed_idx=s, smoke=False, eval_eps=300, n_arm_episodes=300 * N,
                                 n_collision=40, n_collision_contact_missing=0, u_contact=u, hist_contact=[kk, 0, 0, 40 - kk, 0, 0, 0, 0, 0], x_contact_mean=0.79,
                                 hist_plane=dict(collision=[1] * 9, success=[2] * 9, timeout=[0] * 9), never_reach_plane=dict(collision=0, success=0, timeout=3),
                                 runner_cross_y_finite_among_collisions=0, full=dict(collision=40 / (300 * N)), demo_sha=pub[("C0", lab, N, k, n, s)]["demo_sha"],
                                 runner_git_sha=GOOD_PROV["git_sha"], runner_git_dirty=False, runner_torch=d.TORCH_REQ, script=dict(git_sha="abc", git_dirty=False),
                                 verify=dict(ok=True), intercept_s_arm_equals_row=True))
    write_jsonl(res / "tierC" / "e4" / "e4.jsonl", rows)
    return res, pub, rows


def test_e4_end_to_end_and_integrity(tmp_path):
    res, pub, rows = e4_fake(tmp_path)
    out = tmp_path / "o"
    assert d.run("e4", res, out, published=pub) == 0
    md = (out / "tierC_e4.md").read_text()
    assert md.count(d.RULE_LINE) == 3 and CONS in md
    import copy
    for mutate in (lambda r: r[0].update(n_collision_contact_missing=1), lambda r: r[0]["u_contact"].append(1.5), lambda r: r[0].update(n_collision=39),
                   lambda r: r.pop(), lambda r: r[0]["verify"].update(ok=False), lambda r: r[0].update(demo_sha="zz")):
        bad = copy.deepcopy(rows)
        mutate(bad)
        write_jsonl(res / "tierC" / "e4" / "e4.jsonl", bad)
        assert d.run("e4", res, out, published=pub) == 1


def test_e1_conflict_drop_arithmetic():
    rows = [dict(coupling="C1", seed_idx=0, expert_success=0.8,
                 shuffle_donor_agree=[dict(n_agree=100, succ_agree=80, succ_agree_normal=80, n_conflict=200, succ_conflict=60, succ_conflict_normal=140),
                                      dict(n_agree=100, succ_agree=70, succ_agree_normal=90, n_conflict=200, succ_conflict=100, succ_conflict_normal=180)])]
    conf, agr = d.e1_conflict_drop(rows, [0])
    assert abs(conf[0] - ((140 + 180 - 60 - 100) / 400) / 0.8) < 1e-12          # pooled over the arms of the cell, divided by the expert success
    assert abs(agr[0] - ((80 + 90 - 80 - 70) / 200) / 0.8) < 1e-12


def test_default_loader_has_the_published_rows_e2_needs():
    """Regression: the real loader (not an injected dict) must contain FM as well as MIP for every cell E2 compares with (keys only, no values)."""
    pub = d.load_published_all(ROOT)
    for m in ("FlowMatching", "MIP"):
        for n in (50, 200, 800, 3200):
            for s in range(12):
                assert all(("C0", m, 8, k, n, s) in pub for k in (2, 4))
                assert all(("C1", m, N, k, n, s) in pub for (N, k) in ((2, 8), (4, 4), (2, 16), (4, 8)))
    assert set(d.ce.load_published(ROOT)) <= set(pub)
