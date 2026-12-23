"""Tests for the tier D tools (docs/narm/tierD_addendum_7.md): scripts/narm_tierD_run.py, scripts/narm_tierD_describe.py, docs/narm/narm_tierd_job.sh.

A  logic: pooled per-arm dataset; the per-arm policy sees one block only; with one arm it IS the runner's MIP (bitwise fit and sample); two_pass equals
   policy.sample; open-loop y equals the closed-loop path; side / split definitions on hand-made paths and on the expert.
B  plan and call lines: every planned cell has one call line and a published row (real files, skipped when absent); dry run and the job script's dry run.
C  rules: every rule returns each phrase on hand-made inputs, boundaries and gates.
D  integrity and output: complete hand-made row sets produce the tables; each damaged field stops the output; no attribution words.
E  end to end on CPU (subprocess, tiny settings): d1, d2, d3 write rows, the two-pass self check is 0, a second run skips the finished cells.
Nothing here writes into results/, paper/ or .claude/worktrees/.
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import narm_tierD_describe as tdd
import narm_tierD_run as td

REAL = ROOT / "results" / "narm"
WORKTREE = ROOT / ".claude" / "worktrees" / "narm-run"
H = td.SIDE_H


@pytest.fixture(scope="module")
def narm():
    from dpm import arm_eval, narm as m
    arm_eval.set_config(0.16, 60)
    return m


@pytest.fixture(scope="module")
def demos(narm):
    return {c: narm.generate_demos(2, 4, 16, 270500, c, q0_sigma=narm.sigma_for_rho(4, 0.017)) for c in ("C0", "C1")}


def tiny_mip(ds, steps=30):
    import torch
    from dpm.policies import POLICIES
    torch.set_num_threads(1)
    pol = POLICIES["MIP"](steps=steps, seed=170000, device="cpu", hidden=32, act_norm="minmax", lr=1e-3)
    pol.fit(ds)
    return pol


# ------------------------------------------------------------------ A: logic
def test_pooled_dataset_is_the_per_arm_slices(narm, demos):
    for coupling, d in demos.items():
        ds = d.chunks(16)
        obs, act = td.pool_arm_dataset(ds.obs, ds.act, 2, 4)
        M = len(ds)
        assert obs.shape == (2 * M, 8) and act.shape == (2 * M, 16, 4)
        for i in range(2):
            own = d.arm_demo_set(i).chunks(16)                         # arm i as a first-platform demo set
            assert np.array_equal(obs[i * M:(i + 1) * M], own.obs) and np.array_equal(act[i * M:(i + 1) * M], own.act)
        for i in range(2):
            assert d.sides[:, i].sum() == 0                            # each arm balanced under both couplings
    assert np.array_equal(demos["C0"].sides[:, 0], demos["C1"].sides[:, 0]) and (demos["C1"].sides[:, 1] == demos["C1"].sides[:, 0]).all()
    with pytest.raises(ValueError):
        td.pool_arm_dataset(np.zeros((3, 17)), np.zeros((3, 16, 8)), 2, 4)


def test_split_join_and_per_arm_policy_sees_one_block_only():
    class Echo:                                                        # chunk = first k obs entries of the block, constant over 16 steps
        def sample(self, obs, n_samples=1):
            return np.repeat(obs[:, None, :4], 16, 1)
    E, N, k = 5, 3, 4
    obs = np.random.default_rng(0).normal(size=(E, N * (k + 4))).astype(np.float32)
    assert td.split_obs(obs, N, k).shape == (E * N, k + 4)
    assert np.array_equal(td.split_obs(obs, N, k)[1 * N + 2], obs[1, 2 * 8:3 * 8])
    pol = td.DecentralizedPolicy(Echo(), N, k)
    out = pol.sample(obs)
    assert out.shape == (E, 16, N * k)
    for i in range(N):
        assert np.array_equal(out[:, 0, i * k:(i + 1) * k], obs[:, i * 8:i * 8 + 4])
    obs2 = obs.copy()
    obs2[:, 8:16] += 1.0                                               # change arm 1 only
    out2 = pol.sample(obs2)
    assert np.array_equal(out2[..., 0:4], out[..., 0:4]) and np.array_equal(out2[..., 8:12], out[..., 8:12]) and not np.array_equal(out2[..., 4:8], out[..., 4:8])
    with pytest.raises(ValueError):
        pol.sample(obs, 2)


def test_one_arm_per_arm_model_is_the_runner_mip_and_two_pass_equals_sample(narm):
    from dpm.data import ChunkDataset
    d = narm.generate_demos(1, 4, 8, 270500, "C0")
    ds = d.chunks(16)
    pooled = ChunkDataset(*td.pool_arm_dataset(ds.obs, ds.act, 1, 4))
    a, b = tiny_mip(ds), tiny_mip(pooled)
    obs = ds.obs[::37]
    want = a.sample(obs)
    assert np.array_equal(td.DecentralizedPolicy(b, 1, 4).sample(obs), want)
    a1, a2 = td.two_pass(a, obs)
    assert np.array_equal(a2, want) and a1.shape == a2.shape and not np.array_equal(a1, a2)


def test_open_loop_y_equals_the_closed_loop_path(narm, demos):
    from dpm import arm
    pol = tiny_mip(demos["C1"].chunks(16))
    goals, _, _ = narm.sample_arm_tasks(4, 170500, 2, "C1")
    q0 = narm.sample_arm_q0(4, 4, 170500, 2, narm.sigma_for_rho(4, 0.017))

    class Rec:
        stream = []

        def sample(self, obs, n=1):
            self.stream.append(obs.copy())
            return pol.sample(obs, n)
    r = Rec()
    res = narm.rollout_narm(r, 2, 4, goals, q0s=q0, record_traj=True)
    _, a2 = td.two_pass(pol, r.stream[0])
    y = td.open_loop_y(arm.ArmEnv(4), a2, goals, q0, 4)
    assert np.abs(y[8] - res["traj"][:, :, 8, 1]).max() == 0.0 and y[16].shape == (4, 2)


def test_side_definitions():
    assert td.side_of_y([H, -H, H - 1e-6, -H + 1e-6, 0.0]).tolist() == [1, -1, 0, 0, 0]
    y = np.array([[0.1, 0.2], [-0.1, -0.2], [0.1, -0.1], [0.1, 0.0]])
    assert td.all_same_side(y).tolist() == [True, True, False, False]
    s = np.array([[1, 1, -1, 0], [1, -1, 0, 0], [-1, -1, -1, 1]])
    assert td.minority_arms(s).tolist() == [[False, False, True, False], [False, False, False, False], [False, False, False, True]]


def paths(y_at):
    """traj [E, N, 61, 2] with y given per arm as a constant from step 8 on; x goes from 0.70 to 0.90."""
    y_at = np.asarray(y_at, float)
    E, N = y_at.shape
    tr = np.zeros((E, N, 61, 2))
    tr[..., 0] = np.linspace(0.70, 0.90, 61)
    tr[:, :, 8:, 1] = y_at[:, :, None]
    return tr


def test_mixed_state_and_split_summary():
    tr = paths([[0.2, 0.2, 0.2], [0.2, -0.2, 0.2], [0.2, 0.0, 0.2], [0.2, -0.2, 0.2]])
    assert td.mixed_state(tr, td.APPROACH_STEPS).tolist() == [False, True, False, True]
    late = paths([[0.2, 0.2]])
    late[0, 1, 40:, 1] = -0.2                                          # crosses over only late: not an approach split, but a split at some replanning step
    assert not td.mixed_state(late, td.APPROACH_STEPS)[0] and td.mixed_state(late, td.REPLAN_STEPS)[0]
    ev = np.array([[1, 1, 1], [1, 0, 1], [1, 2, 1], [1, 1, 1]])
    # arm (1,1): stops in front of the bar in the middle band from step 30 on and does not move
    tr[1, 1, 30:] = (0.75, 0.0)
    s = td.split_summary(ev, tr)
    assert (s["n_episodes"], s["n_failed"], s["n_success"], s["n_failed_split"], s["n_success_split"]) == (4, 2, 2, 1, 1)
    assert (s["n_timeout"], s["n_collision"], s["n_timeout_with_side"], s["n_timeout_minority"]) == (1, 1, 1, 1)
    assert (s["n_timeout_before_bar_mid"], s["n_timeout_before_bar_side"], s["n_timeout_past_bar"], s["n_timeout_not_moving"]) == (1, 0, 0, 1)
    assert s["first_split_step_hist"][0] == 2 and sum(s["first_split_step_hist"]) == 2 and s["n_arms_total"] == 12
    assert td.early_side(tr)[1].tolist() == [1, -1, 1]


def test_expert_paths_are_never_split_under_same_side_demos(narm, demos):
    one = narm.generate_demos(8, 4, 12, 170500, "C1", q0_sigma=narm.sigma_for_rho(4, 0.017))
    ev = np.ones((12, 8))
    assert td.split_summary(ev, one.ee_traj)["n_success_split"] == 0
    assert (td.side_of_y(one.ee_traj[:, :, 24, 1]) == one.sides).all() and (td.side_of_y(one.ee_traj[:, :, 16, 1]) == one.sides).all()
    assert td.mixed_state(demos["C0"].ee_traj, td.APPROACH_STEPS).any()


def test_t0_summary():
    y1 = np.zeros((2, 2))
    y2 = np.array([[0.2, 0.2], [-0.1, 0.1]])
    s = td.t0_summary(y1, y2)
    assert (s["all_same_1"], s["all_same_2"], s["committed_1"], s["committed_2"]) == (0.0, 0.5, 0.0, 1.0)
    assert s["abs_shift"] == pytest.approx(0.15) and s["signed_push"] == pytest.approx(0.1) and s["alignment"] == pytest.approx(0.5)
    assert td.t0_summary(y1, y1)["alignment"] is None


# ------------------------------------------------------------------ B: plan and call lines
def test_plan_counts_and_order():
    d1, d2, d3 = td.plan("d1"), td.plan("d2"), td.plan("d3")
    assert (len(d1), len(d2), len(d3)) == (96, 18, 96) and all(len(set(p)) == len(p) for p in (d1, d2, d3))
    assert {c[:2] for c in d1} == {("C0", "D1"), ("C1", "D1")} and {(c[2], c[3]) for c in d1} == set(td.D1_CONFIGS)
    assert sum(c[0] == "C1" for c in d2) == 12 and {(c[2], c[3]) for c in d2} == {(8, 4)} and {c[4] for c in d2} == {800, 3200}
    assert {(c[2], c[3]) for c in d3} == set(td.D3_CONFIGS) and {c[5] for c in d3} == {0, 1, 2, 3}
    assert set(td.D1_CONFIGS) <= set(td.D3_CONFIGS)
    with pytest.raises(SystemExit):
        td.plan("e1")


def test_every_cell_has_one_call_line_with_the_recipe():
    for exp in ("d1", "d2", "d3"):
        for c in td.plan(exp):
            method = td.method_of(c)
            f, tok = td.find_call(c[0], method, *c[2:])
            text = " ".join(tok)
            r = td.RECIPE[method]
            assert f"{method}:act_norm=" in text and f"width={r['width']},steps={r['steps']}" in text and "--train_base 170000" in text and "--rho_train 0.017" in text


@pytest.mark.skipif(not (REAL / "tierC" / "e2_s0.jsonl").is_file() or not WORKTREE.is_dir(), reason="needs the published rows and the pinned worktree")
def test_dry_run_and_job_dry_run(tmp_path):
    pub = td.load_published(ROOT)
    assert all(td.pub_key(c) in pub for exp in ("d1", "d2", "d3") for c in td.plan(exp))
    r = subprocess.run(["bash", "docs/narm/narm_tierd_job.sh", "docs/narm/calls/tierD_d2.txt", "--dry-run"], cwd=ROOT, capture_output=True, text=True, timeout=120,
                       env={"PATH": "/usr/bin:/bin", "APY": sys.executable, "NARM_LOGDIR": str(tmp_path)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cells planned: 18" in r.stdout and "differing from the published row: 0" in r.stdout and "DRY RUN done" in r.stdout


def test_job_script_refuses_without_calls_file():
    r = subprocess.run(["bash", "docs/narm/narm_tierd_job.sh", "no_such_file"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "calls file missing" in r.stdout


# ------------------------------------------------------------------ C: rules
def six(x, sd=0.004):
    return x + sd * np.array([-1.0, 1.0, -0.5, 0.5, -0.2, 0.2])


def test_d1_rule_three_phrases_boundaries_and_gates():
    c0, c1 = six(0.75), six(0.92)
    r = tdd.d1_rule(six(0.75), six(0.752), c0, c1)
    assert r["phrase"] == tdd.CONS and r["gate_design"] and r["gate_gap"] and r["rho"]["hi"] < 0.25
    assert tdd.d1_rule(six(0.92), six(0.92), c0, c1)["phrase"] == tdd.INCONS
    assert tdd.d1_rule(six(0.835), six(0.835), c0, c1)["phrase"] == tdd.CANT
    assert tdd.d1_rule(six(0.60), six(0.60), c0, c1)["phrase"] == tdd.CONS                     # below the independent centralized level
    bad = tdd.d1_rule(six(0.60), six(0.90), c0, c1)                                            # per-arm C0 and C1 differ although their data distribution does not
    assert not bad["gate_design"] and bad["phrase"] == tdd.CANT
    small = tdd.d1_rule(six(0.75), six(0.75), six(0.75), six(0.79))                            # gap 0.04 < 0.05
    assert not small["gate_gap"] and small["phrase"] == tdd.CANT and small["rho"] is None
    flat = np.full(6, 0.0)
    gap = 0.16
    for share, want in ((0.2499, tdd.CONS), (0.2501, tdd.CANT), (0.7499, tdd.CANT), (0.7501, tdd.INCONS)):
        a = flat + share * gap
        assert tdd.d1_rule(a, a, flat, flat + gap)["phrase"] == want


def test_d2_rule_three_phrases_and_gates():
    nf, ns = np.full(6, 400), np.full(6, 200)
    base = np.array([-3, 3, -1, 1, -2, 2])
    r = tdd.d2_rule(260 + base, 2 + 0 * base, nf, ns, 0)
    assert r["phrase"] == tdd.CONS and r["f_failed"]["lo"] > 0.5 and r["diff"]["lo"] > 0
    assert tdd.d2_rule(12 + base, 1 + 0 * base, nf, ns, 0)["phrase"] == tdd.INCONS
    assert tdd.d2_rule(120 + base, 1 + 0 * base, nf, ns, 0)["phrase"] == tdd.CANT
    assert tdd.d2_rule(260 + base, 140 + 0 * base, nf, ns, 0)["phrase"] == tdd.CANT             # split just as often when nothing fails
    assert tdd.d2_rule(260 + base, 0 * base, nf, np.full(6, 5), 0)["phrase"] == tdd.CANT        # too few successful episodes to compare
    assert tdd.d2_rule(12 + base, 0 * base, nf, np.full(6, 5), 0)["phrase"] == tdd.INCONS       # "hardly any split" needs no comparison
    assert tdd.d2_rule(12 + base, 0 * base, nf, ns, 3)["phrase"] == tdd.CANT                    # the expert itself classed as split: the measure is off
    few = tdd.d2_rule(np.full(6, 1), np.full(6, 1), np.full(6, 19), ns, 0)
    assert not few["gate_failed"] and few["phrase"] == tdd.CANT and few["f_failed"] is None
    assert tdd.d2_rule(np.full(6, 40), np.full(6, 0), nf, ns, 0)["phrase"] == tdd.INCONS        # exactly 0.10
    assert tdd.d2_rule(np.full(6, 200), np.full(6, 0), nf, ns, 0)["phrase"] == tdd.CONS         # exactly 0.50


def test_d3_rule_three_phrases_and_growth():
    def four(x):
        return x + np.array([-0.004, 0.004, -0.002, 0.002])
    r = tdd.d3_rule({2: four(0.35), 4: four(0.5), 8: four(0.7)})
    assert r["phrase"] == tdd.CONS and r["growth"]["phrase"] == tdd.CONS
    r = tdd.d3_rule({2: four(0.02), 4: four(0.0), 8: four(0.01)})
    assert r["phrase"] == tdd.INCONS and r["growth"]["phrase"] == tdd.INCONS
    r = tdd.d3_rule({2: four(0.02), 4: four(0.2), 8: four(0.6)})
    assert r["phrase"] == tdd.CANT and r["per_n"][8]["phrase"] == tdd.CONS and r["per_n"][4]["phrase"] == tdd.CANT
    assert tdd.d3_rule({2: four(0.3), 4: four(0.3), 8: four(0.37)})["growth"]["phrase"] == tdd.CANT
    flat = np.zeros(4)
    edge = tdd.d3_rule({2: flat + 0.25, 4: flat + 0.25, 8: flat + 0.25})
    assert edge["phrase"] == tdd.CONS
    assert tdd.d3_rule({2: flat + 0.10, 4: flat + 0.10, 8: flat + 0.10})["phrase"] == tdd.INCONS


# ------------------------------------------------------------------ D: integrity and output
def fake_row(exp, cell):
    coupling, model, N, k, n, s = cell
    level = 0.76 if model == "D1" else 0.8
    split = dict(n_episodes=300, n_failed=200, n_success=100, n_failed_split=10, n_success_split=1, n_failed_split_any=20, n_success_split_any=2, n_arms_total=300 * N,
                 n_timeout=30, n_collision=20, n_timeout_with_side=10, n_timeout_minority=2, n_success_arm_minority=1, n_timeout_before_bar_mid=5,
                 n_timeout_before_bar_side=5, n_timeout_past_bar=20, n_timeout_not_moving=7, first_split_step_hist=[0, 3, 4, 0, 0, 0, 0])
    r = dict(exp=exp, model=model, coupling=coupling, n_arms=N, n_links=k, n_demos=n, seed_idx=s, smoke=False, script=dict(git_dirty=False, git_sha="abc"),
             runner_git_sha=td.RUNNER_SHA + "0", runner_git_dirty=False, runner_torch=td.TORCH_REQ, eval_eps=300, norm_success=level + 0.001 * s, s_arm=level,
             collision=0.1, timeout=round(1 - level - 0.1, 12), final_loss=0.001, expert_success=1.0, demo_sha=f"{coupling}{N}{k}{n}{s}", split=split)
    if model in ("D1", "MIP"):
        r.update(selfcheck_y8_maxdiff=0.0, t0=dict(n_episodes=300, all_same_1=0.1, all_same_2=0.1, committed_1=0.5, committed_2=0.5, abs_shift=0.01,
                                                     signed_push=0.0, alignment=0.5))
    if model == "D1":
        r["pair"] = dict(published_found=True, ok=True)
    else:
        r.update(verify=dict(ok=True), intercept_s_arm_equals_row=True)
    if exp == "d2":
        r["expert_split"] = dict(n_episodes=300, n_split=0, n_split_any=0)
    return r


def fake_tree(tmp_path, rows):
    res = tmp_path / "results" / "narm"
    (res / "tierD").mkdir(parents=True, exist_ok=True)
    for exp, rr in rows.items():
        (res / "tierD" / f"{exp}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rr))
    for fam, coupling, level in (("main", "C0", 0.75), ("c1", "C1", 0.92)):
        (res / fam).mkdir(exist_ok=True)
        out = []
        for N, k in td.D1_CONFIGS:
            for n in td.D1_NS:
                for s in td.D1_SEEDS:
                    out.append(dict(coupling=coupling, method="MIP", width=512, steps=24000, n_arms=N, n_links=k, n_demos=n, seed_idx=s, norm_success=level + 0.001 * s,
                                    collision=0.05, timeout=0.0, demo_sha=f"{coupling}{N}{k}{n}{s}"))
        (res / fam / "x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    return res


def all_rows():
    return {e: [fake_row(e, c) for c in td.plan(e)] for e in ("d1", "d2", "d3")}


BANNED = ("因為", "造成", "導致", "證明", "確認", "機制是", "原因是", "解釋了", "證實")


def test_complete_rows_produce_the_tables(tmp_path):
    res = fake_tree(tmp_path, all_rows())
    out = tmp_path / "out"
    assert tdd.main(["--exp", "all", "--results", str(res), "--out-dir", str(out)]) == 0
    for e in ("d1", "d2", "d3"):
        text = (out / f"tierD_{e}.md").read_text()
        assert tdd.RULE_LINE in text and not any(w in text for w in BANNED)
        for line in text.splitlines():
            if line.startswith(tdd.RULE_LINE):
                assert line[len(tdd.RULE_LINE):].split("（")[0] in (tdd.CONS, tdd.INCONS, tdd.CANT)
        j = json.loads((out / f"tierD_{e}.json").read_text())
        assert j["failures"] == [] and all(len(x["sha256"]) == 64 for x in j["inputs"]) and j["provenance"]["git_sha"]
    assert json.loads((out / "tierD_d1.json").read_text())["rule"]["phrase"] == tdd.CONS


DAMAGE = [("d1", lambda r: r.pop()), ("d1", lambda r: r.append(dict(r[0]))), ("d1", lambda r: r[0].update(demo_sha="zz")), ("d1", lambda r: r[0]["pair"].update(ok=False)),
          ("d1", lambda r: r[1].update(selfcheck_y8_maxdiff=1e-3)), ("d1", lambda r: r[2]["script"].update(git_dirty=True)), ("d2", lambda r: r[0]["verify"].update(ok=False)),
          ("d2", lambda r: r[0].update(runner_git_sha="deadbeef")), ("d2", lambda r: r[0]["split"].update(n_failed=150)), ("d2", lambda r: r[0].pop("expert_split")),
          ("d2", lambda r: r[0].update(smoke=True)), ("d3", lambda r: r[0]["t0"].update(all_same_2=1.5)), ("d3", lambda r: r[0].update(norm_success=float("nan"))),
          ("d3", lambda r: r[0].update(intercept_s_arm_equals_row=False)), ("d3", lambda r: r[0].update(collision=0.5))]


@pytest.mark.parametrize("i", range(len(DAMAGE)))
def test_damaged_rows_stop_the_output(tmp_path, i):
    exp, damage = DAMAGE[i]
    rows = all_rows()
    damage(rows[exp])
    res = fake_tree(tmp_path, rows)
    out = tmp_path / "out"
    out.mkdir()
    (out / f"tierD_{exp}.md").write_text("stale")
    assert tdd.run(exp, res, out) == 1
    text = (out / f"tierD_{exp}.md").read_text()
    assert "stale" not in text and "integrity check failed" in text and tdd.RULE_LINE not in text


# ------------------------------------------------------------------ E: end to end on CPU with tiny settings
@pytest.mark.skipif(not WORKTREE.is_dir(), reason="needs the pinned worktree")
@pytest.mark.parametrize("exp", ["d1", "d2", "d3"])
def test_smoke_run_writes_a_row_and_resumes(tmp_path, exp):
    cmd = [sys.executable, "scripts/narm_tierD_run.py", "--exp", exp, "--smoke", "--limit", "1", "--out-dir", str(tmp_path)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [json.loads(l) for l in (tmp_path / f"{exp}.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and td.row_ok(rows[0]) and rows[0]["split"]["n_episodes"] == 6
    assert (tmp_path / rows[0]["ckpt"]["path"]).is_file() and (tmp_path / rows[0]["eplog"]["path"]).is_file()
    if exp != "d2":
        assert rows[0]["selfcheck_y8_maxdiff"] == 0.0 and rows[0]["t0"]["n_episodes"] == 6
    else:
        assert rows[0]["expert_split"]["n_split"] == 0 and rows[0]["intercept_s_arm_equals_row"] is True
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0 and "0 new rows" in r.stdout


def test_smoke_rows_are_refused_under_results():
    assert td.main(["--exp", "d1", "--smoke", "--out-dir", str(ROOT / "results" / "narm" / "tierD_x")]) == 2
    assert not (ROOT / "results" / "narm" / "tierD_x").exists()
