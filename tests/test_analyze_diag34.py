"""Tests for scripts/analyze_diag34.py, diag34_gate.py, diag34_arms.py, diag34_repro_check.py and diag34_job.sh (docs/ANALYSIS_PLAN_diag34.md).
No results/diag34 file exists when this is written; end-to-end cases use synthetic rows built from the EXISTING baseline rows plus known shifts."""
import collections, copy, json, math, os, random, re, shutil, signal, subprocess, sys, textwrap, time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import oracle_diag34 as ORA  # noqa: E402  (independent oracle written from the plan text)
import analyze_diag34 as A  # noqa: E402
import diag34_arms as AR  # noqa: E402
import diag34_gate as G  # noqa: E402
import diag34_repro_check as RC  # noqa: E402

SHA = "a" * 40
NB = 300


@pytest.fixture(scope="module")
def tab():
    return AR.baseline_table()


@pytest.fixture(scope="module")
def bs(tab):
    return A.baseline_stats(tab)


# ---------------------------------------------------------------- synthetic rows
def make_rows(arm, method, tab, shift=0.0, sha=SHA, expert=1.0, loss_mult=1.0, nan_loss=False, dirty=False, curve_change=False):
    """rows of one (arm, method) tag: the baseline row of the same (method, D, n, seed) + shift(n, s) on norm_success + the arm's setting fields"""
    f = shift if callable(shift) else (lambda n, s, v=shift: v)
    cfg = AR.arm_cfg(arm, method); D = AR.ARMS[arm]["D"]
    rows = []
    for n in AR.NS:
        for s in AR.SEEDS:
            r = copy.deepcopy(tab[(method, D, n, s)])
            r["norm_success"] = r["norm_success"] + f(n, s)
            for k in ("width", "act_norm", "lr", "sample_steps"):
                r.pop(k, None)
            if cfg["width"] != 256: r["width"] = cfg["width"]
            if cfg["act_norm"] != "minmax": r["act_norm"] = cfg["act_norm"]
            if cfg["sample_steps"] != 20: r["sample_steps"] = cfg["sample_steps"]
            r.update(q0_jitter=cfg["sigma"], steps=cfg["steps"], q0_jitter_mode="full", q0_jitter_train=True, device="cuda", git_sha=sha, git_dirty=dirty,
                     torch_version=AR.TORCH_VERSION, expert_success=expert, final_loss=float("nan") if nan_loss else r["final_loss"] * loss_mult)
            if curve_change:
                r["loss_curve"] = [x + 1e-3 for x in r["loss_curve"]]
            rows.append(r)
    return rows


def repro_rows(m, tab, sha=SHA):
    out = []
    for D in (12, 34):
        for n in AR.NS:
            r = copy.deepcopy(tab[(m, D, n, 0)]); r.update(git_sha=sha, git_dirty=False, argv=["x"], torch_version=AR.TORCH_VERSION)
            out.append(r)
    return out


def full_data(tab, shifts=None, mods=None, wave2_all=False, sha=SHA):
    """Wave 0 + Wave 1 rows, then the Wave 2 arms the machine gate says RUN (two phases, like the real job). shifts[(arm, method)] = float or f(n, s)."""
    shifts, mods = shifts or {}, mods or {}
    data = {f"dg34_repro_{m}": repro_rows(m, tab, sha) for m in (AR.METHODS_FM, AR.METHODS_MIP)}
    def add(arm):
        for m in AR.ARMS[arm]["methods"]:
            data[AR.tag_of(arm, m)] = make_rows(arm, m, tab, shifts.get((arm, m), 0.0), sha=sha, **mods.get((arm, m), {}))
    for arm in AR.WAVE1_ORDER:
        add(arm)
    w1 = A.wave1(data, tab, sha, NB)
    assert w1["stop"] is None, w1["stop"]
    dec = A.wave2_decision({a: w1["recs"][a] for a in AR.WAVE1_MAIN})
    for arm in AR.WAVE2_ORDER:
        if dec[arm]["status"] == "RUN" or wave2_all:
            add(arm)
    return data, dec


def done_for(dec):
    """what the finished w2 job would have recorded: every gate-approved arm ran, none skipped"""
    return dict(ran=[a for a in AR.WAVE2_ORDER if dec[a]["status"] == "RUN"], skipped=[], sha=SHA, finished=True)


def run(tab, shifts=None, mods=None, **kw):
    data, dec = full_data(tab, shifts, mods, **kw)
    res = A.analyze(data, tab, SHA, NB, w2done=done_for(dec))
    return res, dec


def ids(res):
    return [s["id"] for s in res["sentences"]]


FM, MP = AR.METHODS_FM, AR.METHODS_MIP


# ---------------------------------------------------------------- baseline selftest (existing rows only)
def test_selftest_numbers(bs):
    assert A.check_baseline(bs) == []
    assert abs(bs["thr"][("G", 34)]["mean"] - (-0.2069)) < 5e-5 and abs(bs["thr"][("G", 12)]["mean"] - 0.1856) < 5e-5
    assert abs(bs["gamma"] - 0.3925) < 5e-5
    # review r1 M3: the X3 'A larger than B' bar equals tau_hi(G, D=34) = 4.0 x SE, SE = sd/2 (shared baseline cancels), NOT 4.0 x sqrt(2) x SE
    assert abs(bs["thr"][("G", 34)]["hi"] - 0.1222) < 1e-3
    assert "0.173" not in A.TEMPLATES["X3"] and "0.122" in A.TEMPLATES["X3"]


def test_selftest_function_passes():
    res = A.selftest(check_plan=False)
    assert all(ok for _, ok, _ in res), [r for r in res if not r[1]]


def test_baseline_paths_and_counts(tab):
    assert len(tab) == 96                      # 3 methods x 2 D x 2 n x 8 seeds, unique keys
    assert len(AR.BASELINE_PATHS) == 9


# ---------------------------------------------------------------- zone()
T = (0.073, 0.122)


@pytest.mark.parametrize("x,lo,hi,want", [
    (0.0, -0.1, 0.1, "0"), (T[0] - 1e-9, 0.01, 0.2, "0"), (T[0], 0.01, 0.2, "1+"), (T[1] - 1e-9, 0.01, 0.2, "1+"), (T[1], 0.01, 0.2, "2+"),
    (T[1], -0.01, 0.3, "1+"),                  # |x| >= tau_hi but CI contains 0 -> Z1
    (T[0], -0.01, 0.2, "0"),                   # tau_lo <= |x| < tau_hi but CI contains 0 -> Z0
    (-T[0], -0.2, -0.01, "1-"), (-T[1], -0.3, -0.01, "2-"), (-T[1], -0.3, 0.01, "1-"), (0.5, 0.4, 0.6, "2+"),
    (0.2, -0.2, -0.1, "1+"),                   # CI on the other side of 0 than the point estimate cannot give Z2
])
def test_zone_boundaries(x, lo, hi, want):
    assert A.zone(x, lo, hi, *T) == want


# ---------------------------------------------------------------- exhaustiveness and rule coverage
def test_no_uncovered_and_every_rule_fires():
    unc, fired = A.enumerate_rules()
    assert unc == [], unc[:3]
    assert set(A.TEMPLATES) - fired - {"N3"} == set()


def test_random_worlds_never_uncovered():
    rnd = random.Random(7)
    for _ in range(3000):
        st = {}
        for a in A.RULE_ARMS:
            k = rnd.choice(A.STATES + ["VOID6"] + (["NC5"] if AR.ARMS[a]["family"] == "C" else []))
            st[a] = (k, rnd.choice(A.ZONES), rnd.choice(A.ZONES)) if k in A.ZONES else k
        out = A.evaluate(A.synth_world(**st))
        assert not [s for s in out if s["id"] == "UNCOVERED"], st


def test_every_arm_gets_a_headline_for_every_state():
    for a in A.RULE_ARMS:
        for s in A.STATES + ["VOID6"]:
            out = A.evaluate(A.synth_world(**{a: s}))
            assert any(a in x["arms"] and x["id"] != "UNCOVERED" for x in out), (a, s)


def test_plan_contains_templates_and_rule_rows():
    txt = A.plan_text()
    assert txt, "plan file missing"
    miss = [k for k, v in A.TEMPLATES.items() if v not in txt]
    assert not miss, miss
    rows = set(re.findall(r"^\| ([A-Z]\d+) \|", txt, re.M))
    assert rows == set(A.TEMPLATES), (rows ^ set(A.TEMPLATES))
    for ph in A.X5_PHRASES.values():
        assert ph in txt


# ---------------------------------------------------------------- the three cases of review r1 s6.3(b)
def test_case_fm_up_009_mip_up_005_at_D12_is_general_not_D_specific(tab):
    """FM +0.09 and MIP +0.05 at D=12: the old G-based control would call this 'no corresponding rise' (K1, D-specific) - wrong. Ends-based control: K2."""
    sh = {("W34", FM): 0.15, ("W12", FM): 0.09, ("W12", MP): 0.05}
    res, dec = run(tab, sh)
    assert dec["W12"]["status"] == "RUN"
    r = res["recs"]
    assert r["W34"]["zP"] == "2+" and r["W12"]["zF"] == "2+" and r["W12"]["zM"] == "0" and r["W12"]["zG"] == "0"   # G at D=12 is Z0: the old control would be blind
    assert "K2" in ids(res) and "K1" not in ids(res)


def test_case_W34_Z1_up_is_covered(tab):
    res, dec = run(tab, {("W34", FM): 0.09})
    assert res["recs"]["W34"]["zP"] == "1+"
    assert "K7" in ids(res) and not [i for i in ids(res) if i == "UNCOVERED"]
    assert dec["W12"]["status"] == "RUN"                                  # the gate fired on Z1 up


def test_case_N2_and_J1_together_N2_wins(tab):
    f200 = lambda n, s: -0.06 if n == 200 else 0.40                        # mean +0.17 (Z2) but the two n disagree and both exceed the per-n SE
    sh = {("A1", FM): f200, ("R1", FM): -0.25}
    res, _ = run(tab, sh)
    r = res["recs"]
    assert r["A1"]["zP"] == "2+" and r["R1"]["zP"] == "2-" and r["A1"]["n2"]
    assert "N2" in ids(res) and "J7" in ids(res) and "J1" not in ids(res)
    assert not [s for s in res["sentences"] if s["id"] in ("M1", "M2", "M3", "M4", "M5") and s["arms"] == ["A1"]]


# ---------------------------------------------------------------- scenarios through the whole pipeline
def test_all_null_gives_X1_with_ALL34_run(tab):
    res, dec = run(tab)
    assert dec["ALL34"]["status"] == "RUN" and dec["W12"]["status"] == "GATE_FALSE" and dec["WS34"]["status"] == "GATE_FALSE"
    i = ids(res)
    assert "X1" in i and "J4" in i and "K3" in i and "C2" in i and "N1" in i


def test_J1_and_M5(tab):
    sh = {("A1", FM): 0.0, ("A1", MP): -0.15, ("R1", FM): -0.25, ("R1", MP): 0.0}
    res, _ = run(tab, sh)
    i = ids(res)
    assert "J1" in i
    a1 = res["recs"]["A1"]
    assert a1["zP"] == "2+" and a1["zM"] == "2-" and "M2" in i and "M5" in i                    # MIP Z2 -> M5 allowed


def test_M5_needs_Z2_not_Z1(tab):
    res, _ = run(tab, {("A1", MP): -0.09})                                                      # Delta_MIP -0.09: Z1 only (tau_lo 0.061, tau_hi 0.101)
    assert res["recs"]["A1"]["zM"] == "1-" and "M5" not in ids(res)


def test_J2_J3_J5_J6(tab):
    r1, _ = run(tab, {("A1", FM): 0.2})
    assert "J2" in ids(r1)
    r2, _ = run(tab, {("R1", FM): -0.25})
    assert "J3" in ids(r2)
    r3, _ = run(tab, {("A1", FM): 0.09})
    assert "J5" in ids(r3)
    r4, _ = run(tab, {("A1", FM): -0.2})
    assert "J6" in ids(r4)


def test_X2_only_ALL34_moves(tab):
    res, _ = run(tab, {("ALL34", FM): 0.25})
    i = ids(res)
    assert "X2" in i and "X5" in i and "M6" in i and "X1" not in i


def test_X3_two_factors_and_ALL34_not_run(tab):
    res, dec = run(tab, {("A1", FM): 0.2, ("W34", FM): 0.2})
    assert dec["ALL34"]["status"] == "GATE_FALSE" and "X3" in ids(res)
    txt = [s["text"] for s in res["sentences"] if s["id"] == "X3"][0]
    assert "ALL34 依閘門未執行" in txt


def test_WS34_not_counted_in_X3_X4(tab):
    sh = {("A1", FM): 0.2, ("W34", FM): 0.2, ("S34", FM): 0.09, ("WS34", FM): 0.2}
    res, dec = run(tab, sh)
    assert dec["WS34"]["status"] == "RUN" and dec["ALL34"]["status"] == "GATE_FALSE"
    i = ids(res)
    assert "X3" in i and res["sentences"][i.index("X3")]["arms"] == ["A1", "W34"]                 # WS34 is not a third 'factor'
    assert "K11" in i and "K4" not in i


def test_K4_needs_both(tab):
    sh = {("A1", FM): 0.2, ("W34", FM): 0.09, ("S34", FM): 0.09, ("WS34", FM): 0.2}      # A1 Z2 up -> ALL34 not needed -> room for WS34
    res, dec = run(tab, sh)
    assert dec["WS34"]["status"] == "RUN" and "K4" in ids(res)


def test_X6_two_same_direction_Z1(tab):
    res, _ = run(tab, {("A1", FM): 0.09, ("W34", FM): 0.09})
    assert "X6" in ids(res) and "X1" in ids(res)


def test_K1_D_specific_when_control_flat(tab):
    res, _ = run(tab, {("W34", FM): 0.15})
    i = ids(res)
    assert "K1" in i                                                           # W12 ran (gate) and both ends Z0
    assert "FM 基準已達 0.909" in [s["text"] for s in res["sentences"] if s["id"] == "K1"][0]


def test_K8_K9_K10(tab):
    r8, _ = run(tab, {("W34", FM): 0.15, ("W12", FM): -0.09})
    assert "K8" in ids(r8)
    r9, _ = run(tab, {("W34", FM): 0.15, ("W12", FM): 0.09, ("W12", MP): 0.12})
    assert "K9" in ids(r9)
    # K10: control void -> cannot tell
    r10, _ = run(tab, {("W34", FM): 0.15}, {("W12", FM): dict(expert=0.9)})
    assert "K10" in ids(r10) and "N4" in ids(r10)


def test_K5_down_and_C3(tab):
    res, _ = run(tab, {("W34", FM): -0.15, ("C34", FM): -0.12})
    i = ids(res)
    assert "K5" in i and "C3" in i


def test_C1_with_C12_and_C4(tab):
    res, dec = run(tab, {("C34", FM): 0.15})
    assert dec["C12"]["status"] == "RUN" and "C1" in ids(res)
    res2, _ = run(tab, {("C34", FM): 0.08})
    assert res2["recs"]["C34"]["zP"] == "1+" and "C4" in ids(res2)


def test_C_zone_uses_FM_thresholds(tab):
    res, _ = run(tab, {("C34", FM): 0.10})           # 0.10 >= tau_hi(FM, 34) = 0.098 but < tau_hi(G, 34) = 0.122
    assert res["recs"]["C34"]["zP"] == "2+" and res["recs"]["C34"]["zG"] == "1+"


def test_N5_C_arm_not_bit_identical(tab):
    res, _ = run(tab, {("C34", FM): 0.2}, {("C34", FM): dict(curve_change=True)})
    i = ids(res)
    assert "N5" in i and "C1" not in i
    assert A.eff_state(res["recs"]["C34"]) == "NC"


def test_N4_N6_void(tab):
    res, _ = run(tab, {("W34", FM): 0.2}, {("W34", FM): dict(expert=0.5)})
    assert "N4" in ids(res) and "K1" not in ids(res) and "K2" not in ids(res)
    res2, _ = run(tab, {}, {("S34", FM): dict(nan_loss=True)})
    assert "N6" in ids(res2)
    res3, _ = run(tab, {("W34", FM): 0.3}, {("W34", FM): dict(loss_mult=2.5)})
    assert "N6" in ids(res3) and "K5" not in ids(res3)
    # ratio rule does not apply to A1 (the data distribution changes) - only NaN/Inf voids it
    res4, _ = run(tab, {}, {("A1", MP): dict(loss_mult=3.0)})
    assert "N6" not in ids(res4)


def test_N7_and_wave2_reasons(tab):
    res, dec = run(tab)
    assert any(s["id"] == "N7" and "閘門條件未成立" in s["text"] for s in res["sentences"])


def test_cap_excluded_when_all_gates_true(tab):
    sh = {("W34", FM): 0.2, ("S34", FM): 0.2}
    res, dec = run(tab, sh)
    assert dec["W12"]["status"] == "RUN" and dec["S12"]["status"] == "RUN" and dec["WS34"]["status"] == "CAP_EXCLUDED"
    assert any(s["id"] == "N7" and "牆鐘上限" in s["text"] for s in res["sentences"])


def test_partial_wave2_arm_is_not_analysed(tab):
    data, dec = full_data(tab, {("W34", FM): 0.2})
    data[AR.tag_of("W12", FM)] = data[AR.tag_of("W12", FM)][:5]
    res = A.analyze(data, tab, SHA, NB)
    assert res["stop"] is None and not res["recs"]["W12"]["run"] and "未完成" in res["recs"]["W12"]["nr_reason"]


def test_Z1_when_effect_big_but_ci_contains_zero(tab):
    one = lambda n, s: 1.2 if s == 0 else 0.0                              # mean +0.15 but driven by one seed
    res, _ = run(tab, {("W34", FM): one})
    r = res["recs"]["W34"]
    assert r["zP"] == "1+" and r["dP"][1] <= 0


# ---------------------------------------------------------------- N3 and integrity
def test_N3_conditions(tab):
    base, _ = full_data(tab)
    ok = A.analyze(base, tab, SHA, NB)
    assert ok["stop"] is None
    def stops(mut, **kw):
        d = copy.deepcopy(base); mut(d)
        r = A.analyze(d, tab, kw.get("sha", SHA), NB, kw.get("extra", ()))
        return r["stop"]
    assert stops(lambda d: d[AR.tag_of("A1", FM)].pop())                                           # missing cell
    assert stops(lambda d: d[AR.tag_of("A1", FM)].append(d[AR.tag_of("A1", FM)][0]))               # duplicate
    assert stops(lambda d: d[AR.tag_of("A1", FM)][3].update(git_dirty=True))
    assert stops(lambda d: d[AR.tag_of("A1", FM)][3].update(git_sha="b" * 40))
    assert stops(lambda d: d[AR.tag_of("A1", FM)][3].update(seed=1))
    assert stops(lambda d: d[AR.tag_of("A1", FM)][3].update(q0_jitter=0.02))
    assert stops(lambda d: d[AR.tag_of("W34", FM)][3].update(width=512))
    assert stops(lambda d: d["dg34_repro_FlowMatching"][0].update(final_loss=0.123))                # reproduction differs
    assert stops(lambda d: d["dg34_repro_MIP"].pop())
    assert stops(lambda d: None, extra=["dg34_stray.jsonl"])
    assert stops(lambda d: None, sha="c" * 40)                                                      # not the pinned sha
    # an arm the gate says must not run
    def add_forbidden(d):
        d[AR.tag_of("WS34", FM)] = make_rows("WS34", FM, tab)
    assert "WS34" in " ".join(stops(add_forbidden))
    r = A.analyze({**base, AR.tag_of("A1", FM): base[AR.tag_of("A1", FM)]}, tab, SHA, NB)
    assert r["stop"] is None


def test_N3_report_has_no_judgement(tab, bs):
    base, _ = full_data(tab)
    base[AR.tag_of("A1", FM)].pop()
    res = A.analyze(base, tab, SHA, NB)
    txt = A.report(res, bs, SHA, NB, [("x", True, "")])
    assert "本診斷不產生判讀" in txt and "規則句" not in txt and "## D." not in txt


def test_report_full(tab, bs):
    res, _ = run(tab, {("A1", FM): 0.2})
    txt = A.report(res, bs, SHA, NB, [("x", True, "")])
    for h in ("## A.", "## B.", "## C.", "## D.", "## E.", "## F."):
        assert h in txt
    assert "UNCOVERED" not in txt and "provenance:" in txt and "DDPM-v" in txt
    assert "不可以寫" in txt                                    # section 6 pasted back verbatim


def test_summary_is_json_serialisable(tab, bs):
    res, _ = run(tab, {("A1", FM): 0.2})
    js = json.dumps(A.build_summary(res, bs, NB, [("x", True, "")]), default=A.to_json, ensure_ascii=False)
    assert "sentences" in js and "provenance" not in js
    stop = A.build_summary(dict(stop=["x"], bs=bs), bs, NB, [("x", True, "")])
    assert json.dumps(stop, default=A.to_json, ensure_ascii=False)


def test_deterministic_bootstrap(tab):
    a, _ = run(tab, {("A1", FM): 0.1})
    b, _ = run(tab, {("A1", FM): 0.1})
    assert a["recs"]["A1"]["dP"] == b["recs"]["A1"]["dP"]
    assert (A.boot_idx(50) == A.boot_idx(50)).all() and A.SEED == 20261107


def test_ddpm_arms_are_descriptive_only(tab):
    res, _ = run(tab, {("A1v", AR.METHODS_DDPM): 0.3})
    assert "A1v" not in res["recs"] and "delta" in res["stats"]["A1v"]
    assert not any("A1v" in s["arms"] for s in res["sentences"])


# ---------------------------------------------------------------- gate
def test_gate_conditions_from_records():
    def world(**st):
        w = A.synth_world(**st)
        return {a: w[a] for a in AR.WAVE1_MAIN}
    d = A.wave2_decision(world())
    assert d["ALL34"]["status"] == "RUN" and all(d[a]["status"] == "GATE_FALSE" for a in ("W12", "S12", "C12", "WS34"))
    d = A.wave2_decision(world(W34="2+"))
    assert d["ALL34"]["status"] == "GATE_FALSE" and d["W12"]["status"] == "RUN" and d["WS34"]["status"] == "GATE_FALSE"
    d = A.wave2_decision(world(W34="1+", S34="1+"))
    assert d["WS34"]["gate"] and d["ALL34"]["gate"]
    d = A.wave2_decision(world(W34=("0", "1+", "0")))                          # Delta_FM Z1 up with G Z0: W12 still runs ('G or Delta_FM')
    assert d["W12"]["gate"] and not d["WS34"]["gate"]
    d = A.wave2_decision(world(W34="VOID"))
    assert not d["W12"]["gate"]
    d = A.wave2_decision(world(A1="2+"))                                        # A1 Z2 up -> ALL34 not needed
    assert not d["ALL34"]["gate"]
    d = A.wave2_decision(world(R1="2+"))                                        # R1 is a D=12 arm: does not count
    assert d["ALL34"]["gate"]


def test_gate_cap_order_and_admission():
    w = A.synth_world(W34="1+", S34="1+", C34="1+")
    d = A.wave2_decision({a: w[a] for a in AR.WAVE1_MAIN})
    assert [a for a in AR.WAVE2_ORDER if d[a]["status"] == "RUN"] == ["ALL34", "C12", "W12"]
    assert d["S12"]["status"] == "CAP_EXCLUDED" and d["WS34"]["status"] == "CAP_EXCLUDED"
    assert d["_order"] == ["ALL34", "WS34", "C12", "W12", "S12"]                      # no partner is Z2 up -> no decisive control first
    w = A.synth_world(W34="2+", S34="2+")
    d = A.wave2_decision({a: w[a] for a in AR.WAVE1_MAIN})
    assert d["_order"][:3] == ["ALL34", "W12", "S12"] and d["W12"]["status"] == "RUN" and d["S12"]["status"] == "RUN" and d["WS34"]["status"] == "CAP_EXCLUDED"
    total = sum(d[a]["wall_exp_h"] for a in AR.WAVE2_ORDER if d[a]["status"] == "RUN")
    assert total <= AR.WAVE2_CAP_H



def test_gate_output_has_no_numbers(tab):
    data, dec = full_data(tab, {("W34", FM): 0.2})
    probs, d2 = G.decide(data, tab, SHA, NB)
    assert probs is None
    out = "\n".join(G.format_decision(d2))
    assert re.fullmatch(r"(RUN [A-Z0-9,\-]+\nGATE_FALSE [A-Z0-9,\-]+\nCAP_EXCLUDED [A-Z0-9,\-]+)", out)
    run_line = out.splitlines()[0].split()[1].split(",")
    assert run_line == [a for a in d2["_order"] if d2[a]["status"] == "RUN"]                  # execution order = priority order


# ---------------------------------------------------------------- manifest, whitelist, cost, job script
def test_whitelist():
    for bad in (ROOT / "results/s1/main_v3_summary.json", ROOT / "results/s1/ext_jit_BC-MLP_newD.jsonl", ROOT / "results/diag34/health/dg34_health_W.jsonl",
                ROOT / "results/diag34/other.jsonl", ROOT / "results/diag34/sub/dg34_x.jsonl", ROOT / "results/s1/../diag34/dg34_a.txt", Path("/etc/passwd")):
        with pytest.raises(AR.PathError):
            AR.read_rows(bad)
    assert AR.allowed_path(ROOT / "results/diag34/dg34_A1_MIP.jsonl") and AR.allowed_path(ROOT / "results/s1/ext_jit_MIP_newD.jsonl")
    assert AR.allowed_path(ROOT / "results/diag34/health/dg34_health_W.jsonl", allow_health=True)


def test_plan_lines_and_cells():
    w01 = AR.plan("w01")
    cells = lambda L: sum(int(l.split("|")[8]) for l in L)
    kinds = [l.split("|")[0] for l in w01]
    assert kinds.count("repro") == 2 and kinds.count("health") == 2 and kinds.count("arm") == 11
    assert sum(int(l.split("|")[8]) for l in w01 if l.startswith("repro")) == 8
    main = [l for l in w01 if l.startswith("arm") and l.split("|")[10] in AR.WAVE1_MAIN]
    assert cells(main) == 144                                                  # 32 + 32 + 16 + 32 + 32
    ddpm = [l for l in w01 if l.split("|")[10] in ("A1v", "R1v")]
    assert cells(ddpm) == 32 and all(l.split("|")[2] == "Diffusion" for l in ddpm)
    # Wave 0 covers --links 12,34 --n_demos 200,800 --seeds 1 (seed_start 0), 4 cells per method
    rep = [l.split("|") for l in w01 if l.startswith("repro")]
    assert all(r[4] == "12,34" and r[5] == "200,800" and r[6] == "0" and r[7] == "1" and r[8] == "4" for r in rep)
    w2 = AR.plan("w2", AR.WAVE2_ORDER)
    assert cells(w2) == 1 + 32 + 16 + 32 + 32 + 32                           # + the single w2-start reproduction cell (plan s8.1)
    assert AR.plan("w2", []) == [] and AR.plan("w2", ["C12"])[0].split("|")[1] == AR.REPRO2_TAG
    byarm = {}
    for l in w01 + w2:
        p = l.split("|")
        if p[0] == "arm":
            byarm.setdefault(p[10], []).append(p)
    assert len(byarm["C34"]) == 1 and len(byarm["C12"]) == 1 and len(byarm["ALL34"]) == 2
    a = {p[2]: p[9] for p in byarm["ALL34"]}
    assert "--q0_jitter 0.0124" in a[FM] and "--width 2048" in a[FM] and "--steps 72000" in a[FM] and "--sample_steps 100" in a[FM]
    assert "--width 1024" in a[MP] and "--steps 72000" in a[MP] and "--sample_steps 20" in a[MP]
    assert "--q0_jitter 0.0324" in byarm["R1"][0][9] and "--q0_jitter 0.0124" in byarm["A1"][0][9]
    assert "--width 2048" in {p[2]: p[9] for p in byarm["W34"]}[FM] and "--width 1024" in {p[2]: p[9] for p in byarm["W34"]}[MP]


def test_check_tag_accepts_synthetic_and_flags_problems(tab):
    rows = make_rows("W34", FM, tab)
    assert AR.check_tag("dg34_W34_FlowMatching", SHA, rows=rows)[0] == []
    bad = copy.deepcopy(rows); bad[0]["width"] = 512
    assert AR.check_tag("dg34_W34_FlowMatching", SHA, rows=bad)[0]
    bad = copy.deepcopy(rows); bad[0]["expert_success"] = 0.9
    assert AR.check_tag("dg34_W34_FlowMatching", SHA, rows=bad)[0] and AR.check_tag("dg34_W34_FlowMatching", SHA, rows=bad, expert=False)[0] == []


def test_cost_matches_plan_numbers():
    c = AR.base_cost()
    e = {a: AR.arm_cost_secs(a, c)[0] / 3600 for a in AR.ARMS}
    u = {a: AR.arm_cost_secs(a, c)[1] / 3600 for a in AR.ARMS}
    assert round(e["A1"], 2) == 0.42 and round(e["R1"], 2) == 0.44 and round(e["C34"], 2) == 0.36 and round(e["W34"], 2) == 0.79 and round(e["S34"], 2) == 1.17
    assert round(u["W34"], 2) == 1.54 and round(e["ALL34"], 2) == 2.45 and round(u["ALL34"], 2) == 4.73
    assert round(e["A1v"] + e["R1v"], 2) == 0.36


def test_job_script_syntax():
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts/diag34_job.sh")]).returncode == 0


def test_job_script_never_prints_runner_stdout():
    txt = (ROOT / "scripts/diag34_job.sh").read_text()
    assert '> /dev/null 2> "$LOGDIR/$tag.err"' in txt
    assert "exit 75" in txt and "exit 76" in txt and "-ge 8" in txt and "19800" in txt


def test_moved_scripts_exist_and_not_in_scratch():
    for n in ("calib", "baseline_noise", "cost"):
        assert (ROOT / f"scripts/diag34_{n}.py").exists()
        assert not (ROOT / f".scratch/diag34_{n}.py").exists()


def test_fixed_protocol_constants():
    assert AR.SIG_A1 == 0.0124 and AR.SIG_R1 == 0.0324 and AR.WAVE2_ORDER == ["ALL34", "C12", "W12", "S12", "WS34"]
    assert A.K1 == 2.4 and A.K2 == 4.0 and A.BOOT == 2000 and A.GAMMA_FIXED == 0.3925


# ================================================================ review r2 (docs/ANALYSIS_PLAN_diag34.md s5 after the r2 fixes)
# ---------------------------------------------------------------- independent oracle (tests/oracle_diag34.py is written from the plan text)
def rand_world(rnd):
    R = {}
    for a in A.RULE_ARMS:
        fam = AR.ARMS[a]["family"]
        k = rnd.choice(["run"] * 6 + ["NR", "void4", "void6", "n2"] + (["n5"] if fam == "C" else []))
        z = rnd.choice(A.ZONES)
        zf = z if fam == "C" else rnd.choice(A.ZONES)
        zm = None if fam == "C" else rnd.choice(A.ZONES)
        if k == "NR":
            R[a] = A.synth_record(a, run=False)
            continue
        kw = {}
        if k == "void4": kw["void4"] = True
        if k == "void6": kw["void6"] = "x"
        if k == "n2": kw["n2"] = True
        if k == "n5": kw["n5"] = 2
        R[a] = A.synth_record(a, z, zF=zf, zM=zm, **kw)
    return R


def oracle_mismatches(evaluate_fn, n, seed=11):
    rnd = random.Random(seed)
    bad, seen = [], collections.Counter()
    for _ in range(n):
        R = rand_world(rnd)
        got = collections.Counter(x["id"] for x in evaluate_fn(R))
        exp = ORA.expected(R)
        seen.update(exp.keys())
        assert "UNCOVERED" not in got
        if got != exp:
            bad.append(({k: (got[k], exp[k]) for k in set(got) | set(exp) if got[k] != exp[k]}, {a: ORA.state(R[a]) for a in A.RULE_ARMS}))
        for grp in ORA.EXCLUSIVE:
            assert sum(got[k] > 0 for k in grp) <= 1, (grp, got)
    return bad, seen


def test_oracle_matches_evaluate_on_random_worlds():
    bad, seen = oracle_mismatches(A.evaluate, 6000)
    assert not bad, bad[:3]
    assert set(A.TEMPLATES) - set(seen) - {"N3"} == set(), set(A.TEMPLATES) - set(seen)


def test_oracle_does_not_import_the_analysis():
    import ast
    tree = ast.parse((ROOT / "tests/oracle_diag34.py").read_text())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert mods == {"collections"}, mods


@pytest.mark.parametrize("name,mutant", [
    ("W34 Z1 up gets no K7", lambda out, R: [x for x in out if not (x["id"] == "K7" and x["arms"][0] == "W34")]),
    ("K1 and K2 swapped", lambda out, R: [dict(x, id={"K1": "K2", "K2": "K1"}.get(x["id"], x["id"])) for x in out]),
    ("X1 also fires when ALL34 is Z1 up", lambda out, R: [dict(x, id="X1") if x["id"] == "X7" else x for x in out]),
    ("N2 does not suppress J1 (J7 becomes J1)", lambda out, R: [dict(x, id="J1") if x["id"] == "J7" else x for x in out]),
    ("M7 reported as M1", lambda out, R: [dict(x, id="M1") if x["id"] == "M7" else x for x in out]),
])
def test_oracle_catches_wrapper_mutants(name, mutant):
    """the oracle must see changes the old 'covered / fired' enumeration could not (review r2 R3): wrap evaluate() with a mutation and require mismatches"""
    bad, _ = oracle_mismatches(lambda R: mutant(A.evaluate(R), R), 3000)
    assert bad, name


# ---------------------------------------------------------------- M3 / M5: X2, X7, X9, X1
def test_M3_X2_requires_all_four_singles_informative_no_X2_X9_pair(tab):
    res, dec = run(tab, {("A1", FM): 0.2, ("ALL34", FM): 0.25}, {("A1", FM): dict(expert=0.9)})             # A1 void (raw +0.2), ALL34 Z2 up
    i = ids(res)
    assert res["recs"]["ALL34"]["zP"] == "2+" and A.eff_state(res["recs"]["A1"]) == "VOID"
    assert "X9" in i and "X5" in i and "X2" not in i and "X1" not in i and "X7" not in i


def test_M5_X7_when_ALL34_is_Z1_up(tab):
    res, _ = run(tab, {("ALL34", FM): 0.10})                                                              # Z1 up (tau_hi(G,34)=0.122)
    assert res["recs"]["ALL34"]["zP"] == "1+"
    i = ids(res)
    assert "X7" in i and "X1" not in i and "X2" not in i and "X9" not in i
    txt = [x["text"] for x in res["sentences"] if x["id"] == "X7"][0]
    assert "不得寫『差的來源不在這三類因子內』" in txt and "φ＝+0.25" in txt
    one = lambda n, s: 1.6 if s == 0 else 0.0                                                             # +0.2 driven by one seed: Z1 by the CI
    res2, _ = run(tab, {("ALL34", FM): one})
    assert res2["recs"]["ALL34"]["zP"] == "1+" and "X7" in ids(res2) and "X1" not in ids(res2)


def test_X1_states_corrected_wording_and_power_note(tab):
    res, _ = run(tab)
    t = [x["text"] for x in res["sentences"] if x["id"] == "X1"][0]
    assert "校正門檻（Z2）" in t and "Z0 不等於無效" in t and "檢定力不足" in t


# ---------------------------------------------------------------- M4: no end attribution for a Z0 difference
def _arm_sentences(res, arm, prefixes):
    return [x for x in res["sentences"] if x["arms"] and x["arms"][0] == arm and x["id"][:1] in prefixes]


def test_M4_primary_Z0_one_end_gives_M7_not_M1(tab):
    res, _ = run(tab, {("A1", FM): 0.065})                                                                # Delta_FM Z1, Delta G Z0
    r = res["recs"]["A1"]
    assert r["zP"] == "0" and r["zF"] == "1+" and r["zM"] == "0"
    i = ids(res)
    assert "M7" in i and "M1" not in i and "N1" in i and "J4" in i
    j4 = [x["text"] for x in res["sentences"] if x["id"] == "J4"][0]
    assert "**差 G**" in j4 and "兩端各自的反應見 M 句" in j4 and "不是本診斷能看見的因子" not in j4


def test_M4_MIP_end_only_is_not_blamed_on_MIP(tab):
    res, _ = run(tab, {("A1", MP): 0.08, ("A1", FM): 0.03})
    r = res["recs"]["A1"]
    assert r["zP"] == "0" and r["zM"] == "1+" and r["zF"] == "0"
    i = ids(res)
    assert "M7" in i and "M2" not in i and "M5" not in i


def test_M4_both_ends_move_G_flat_still_M3_and_J4_says_G(tab):
    res, _ = run(tab, {("A1", FM): 0.15, ("A1", MP): 0.15})
    r = res["recs"]["A1"]
    assert r["zP"] == "0" and r["zF"] == "2+" and r["zM"] == "2+"
    i = ids(res)
    assert "M3" in i and "M5" in i and "J4" in i and "M7" not in i
    assert "**差 G**" in [x["text"] for x in res["sentences"] if x["id"] == "J4"][0]


def test_M4_primary_nonzero_keeps_M1_M2(tab):
    r1, _ = run(tab, {("A1", FM): 0.2})
    assert "M1" in ids(r1) and "M7" not in [x["id"] for x in r1["sentences"] if x["arms"] == ["A1"]]
    r2, _ = run(tab, {("A1", MP): -0.15})
    assert "M2" in ids(r2) and "M5" in ids(r2)


# ---------------------------------------------------------------- M6: N2 needs 2 per-n SE on a Z0 arm
def _st(zP, d200, d800, D=34):
    return dict(zP=zP, D=D, per_n={200: d200, 800: d800})


def test_M6_N2_two_SE_on_Z0_arms_one_SE_otherwise(bs):
    se2, se8 = bs["pern_se"][(34, 200)], bs["pern_se"][(34, 800)]
    assert not A.n2_flag(_st("0", -1.2 * se2, 1.2 * se8), bs)                  # Z0 arm, 1.2 SE each way: not N2 (null noise)
    assert A.n2_flag(_st("0", -2.1 * se2, 2.1 * se8), bs)
    assert not A.n2_flag(_st("0", -2.1 * se2, 1.9 * se8), bs)                  # both must reach 2 SE
    assert A.n2_flag(_st("1+", -1.2 * se2, 1.2 * se8), bs)                     # Z>=1 arm keeps 1 SE (review r1 M2-2 example)
    assert not A.n2_flag(_st("1+", 1.5 * se2, 1.5 * se8), bs)                  # same sign
    ex = _st("2+", -0.05, 0.30)
    assert A.n2_flag(ex, bs)                                                   # r1 example: n=200 -0.05, n=800 +0.30 on a Z2 arm


def test_M6_plan_says_k_is_2_for_Z0_arms():
    txt = A.plan_text()
    assert "k＝2（該臂主量為 Z0）" in txt and "2 個 per-n SE" in txt


# ---------------------------------------------------------------- S34 branches (review r2 R3: only W34 had end-to-end cases)
def test_S34_branches(tab):
    r, _ = run(tab, {("S34", FM): 0.15})
    k1 = [x["text"] for x in r["sentences"] if x["id"] == "K1"]
    assert k1 and "訓練量（步數）" in k1[0] and "K2" not in ids(r)
    r, _ = run(tab, {("S34", FM): 0.15, ("S12", FM): 0.09, ("S12", MP): 0.05})
    assert "K2" in ids(r) and "K1" not in ids(r)
    r, _ = run(tab, {("S34", FM): 0.15, ("S12", FM): -0.09})
    assert "K8" in ids(r)
    r, _ = run(tab, {("S34", FM): 0.15, ("S12", FM): 0.09, ("S12", MP): 0.12})
    assert "K9" in ids(r)
    r, _ = run(tab, {("S34", FM): 0.15}, {("S12", FM): dict(expert=0.9)})
    assert "K10" in ids(r) and "N4" in ids(r)
    r, _ = run(tab, {("S34", FM): 0.09})
    assert "K7" in ids(r) and "K6" in ids(r)
    r, _ = run(tab, {("S34", FM): -0.15})
    assert "K5" in ids(r)


# ---------------------------------------------------------------- R2 / R6: report text
def test_R2_report_names_the_arm_on_every_sentence_line(tab, bs):
    res, _ = run(tab, {("W34", FM): 0.15, ("S34", FM): 0.09})
    txt = A.report(res, bs, SHA, NB, [("x", True, "")])
    k6 = [l for l in txt.splitlines() if l.startswith("- **K6**")]
    assert len(k6) >= 2 and any("（W34）" in l for l in k6) and any("（S34）" in l for l in k6) and len(set(k6)) == len(k6)


def test_R6_J7_prints_effective_state_and_A_section_is_honest(tab, bs):
    res, _ = run(tab, {("A1", FM): 0.2}, {("A1", FM): dict(expert=0.9)})                                  # A1 void; raw zone would be Z2 up
    j7 = [x["text"] for x in res["sentences"] if x["id"] == "J7"][0]
    assert "有效狀態：作廢" in j7 and "Z2 上升" not in j7.split("R1：")[0]
    txt = A.report(res, bs, SHA, NB, [("x", True, "")])
    assert "專家成功率" in txt and "expert 檢查通過" not in txt


# ---------------------------------------------------------------- R5: wave2_done.json
def test_R5_interim_and_reasons(tab, bs):
    data, dec = full_data(tab, {("W34", FM): 0.2})
    assert dec["W12"]["status"] == "RUN"
    ok = A.analyze(data, tab, SHA, NB, w2done=done_for(dec))
    assert ok["stop"] is None and not ok["interim"] and ok["recs"]["W12"]["run"]
    assert "w2 已完成" in A.report(ok, bs, SHA, NB, [("x", True, "")])
    interim = A.analyze(data, tab, SHA, NB, w2done=None)                                            # file missing: still analyses, flagged
    assert interim["stop"] is None and interim["interim"]
    assert "w2 未完成，本報告為中間版" in A.report(interim, bs, SHA, NB, [("x", True, "")])
    gone = {k: v for k, v in data.items() if "W12" not in k}
    r = A.analyze(gone, tab, SHA, NB, w2done=None)["recs"]["W12"]
    assert not r["run"] and "wave2_done.json 缺" in r["nr_reason"]
    r = A.analyze(gone, tab, SHA, NB, w2done=dict(ran=[], skipped=["W12"], sha=SHA))["recs"]["W12"]
    assert not r["run"] and "SKIP" in r["nr_reason"]
    for bad in (dict(ran=["W12"], skipped=[], sha=SHA), dict(ran=[], skipped=[], sha=SHA)):          # contradicts the (missing) rows
        assert A.analyze(gone, tab, SHA, NB, w2done=bad)["stop"]
    assert A.analyze(data, tab, SHA, NB, w2done=dict(ran=[], skipped=["W12"], sha=SHA))["stop"]       # recorded as skipped but rows exist
    assert A.analyze(data, tab, SHA, NB, w2done=dict(ran=["W12"], skipped=[], sha="d" * 40))["stop"]   # other sha
    assert A.analyze(data, tab, SHA, NB, w2done=dict(ran=["W12", "WS34"], skipped=[], sha=SHA))["stop"]   # claims an arm the gate did not approve


def test_R5_done_file_cli_and_whitelisted_reader(tmp_path):
    out = tmp_path / "wave2_done.json"
    assert AR.main(["done", "--ran", "ALL34,C12", "--skipped", "W12", "--sha", "abc", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == dict(ran=["ALL34", "C12"], skipped=["W12"], sha="abc", finished=True)
    assert AR.WAVE2_DONE.parent == AR.DG and AR.WAVE2_DONE.name == "wave2_done.json"
    with pytest.raises(AR.PathError):
        AR.read_rows(AR.DG / "wave2_done.json")                                                       # rows reader still refuses every non-jsonl file


# ---------------------------------------------------------------- R7: torch_version, w2-start reproduction cell
def test_R7_check_tag_flags_torch_version(tab):
    rows = make_rows("W34", FM, tab)
    assert AR.check_tag("dg34_W34_FlowMatching", SHA, rows=rows)[0] == []
    bad = copy.deepcopy(rows); bad[2]["torch_version"] = "2.13.0+cu128"
    assert any("torch_version" in p for p in AR.check_tag("dg34_W34_FlowMatching", SHA, rows=bad)[0])
    bad = copy.deepcopy(rows); bad[2].pop("torch_version")
    assert AR.check_tag("dg34_W34_FlowMatching", SHA, rows=bad)[0]


def test_R7_w2_start_reproduction_cell(tab):
    row = copy.deepcopy(tab[(FM, 34, 200, 0)]); row.update(git_sha=SHA, git_dirty=False, argv=["x"], torch_version=AR.TORCH_VERSION)
    assert RC.compare2([row]) == ([], [])
    assert AR.check_tag(AR.REPRO2_TAG, SHA, rows=[row])[0] == []
    bad = dict(row, final_loss=row["final_loss"] + 1e-6)
    probs, d = RC.compare2([bad])
    assert probs and d == ["final_loss"]
    assert RC.compare2([])[0]
    data, _ = full_data(tab)
    assert A.analyze({**data, AR.REPRO2_TAG: [bad]}, tab, SHA, NB)["stop"]                            # N3
    assert A.analyze({**data, AR.REPRO2_TAG: [row]}, tab, SHA, NB, w2done=done_for(_)) ["stop"] is None
    assert AR.REPRO2_TAG in AR.TAGSPEC and not [f for f in A.unexpected_files()]


# ---------------------------------------------------------------- M2: scripts must equal the tag
def _tmp_repo(tmp_path):
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True, capture_output=True)
    g("init", "-q")
    for f in AR.PINNED + ["docs/ANALYSIS_PLAN_diag34.md", "PROGRESS.md"]:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x\n")
    g("add", "-A"); g("commit", "-q", "-m", "x")
    return g


def test_M2_pinned_diff_detects_script_changes_after_tag(tmp_path):
    g = _tmp_repo(tmp_path)
    assert AR.pinned_diff(tmp_path) == []                                                        # no tag yet: nothing to compare
    g("tag", AR.PLAN_TAG)
    assert AR.pinned_diff(tmp_path) == []
    (tmp_path / "PROGRESS.md").write_text("later\n")                                              # unpinned file: allowed
    (tmp_path / "docs/ANALYSIS_PLAN_diag34.md").write_text("section 13 filled in\n")              # the plan is NOT in the analysis / gate list (s13 is filled in later)
    assert AR.pinned_diff(tmp_path) == []
    (tmp_path / "scripts/diag34_arms.py").write_text("changed\n")
    assert AR.pinned_diff(tmp_path) == ["scripts/diag34_arms.py"]
    assert "docs/ANALYSIS_PLAN_diag34.md" not in AR.PINNED


def test_M2_analysis_and_gate_report_N3_for_changed_scripts(tab):
    data, _ = full_data(tab)
    assert A.analyze(data, tab, SHA, NB, tree_diff=[])["stop"] is None
    r = A.analyze(data, tab, SHA, NB, tree_diff=["scripts/diag34_arms.py"])
    assert r["stop"] and "腳本與 tag 不同" in r["stop"][0]
    txt = A.report(r, r["bs"], SHA, NB, [("x", True, "")])
    assert "腳本與 tag 不同" in txt and "本診斷不產生判讀" in txt and "## D." not in txt
    probs, dec = G.decide(data, tab, SHA, NB, tree_diff=["scripts/diag34_arms.py"])
    assert probs and dec is None
    assert G.decide(data, tab, SHA, NB)[0] is None


def test_M2_job_pinned_list_equals_arms_list_and_plan_mentions_it():
    job = (ROOT / "scripts/diag34_job.sh").read_text()
    m = re.search(r'^PINNED="([^"]+)"', job, re.M)
    assert m and m.group(1).split() == AR.PINNED
    assert "git diff --quiet \"$TAGSHA\" -- $PINNED docs/ANALYSIS_PLAN_diag34.md" in job


# ---------------------------------------------------------------- job script in a throw-away sandbox (fake runner; never touches the repo's results/ or tags)
def make_sandbox(tmp_path, name="sb"):
    sb = tmp_path / name
    (sb / "docs").mkdir(parents=True)
    shutil.copytree(ROOT / "scripts", sb / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "docs/ANALYSIS_PLAN_diag34.md", sb / "docs")
    (sb / "results").mkdir()
    (sb / "results/s1").symlink_to(ROOT / "results/s1")
    (sb / ".scratch").mkdir()
    (sb / ".scratch/diag34_calib.json").write_text(json.dumps({"solved": {"D34_to_D12": {"sigma_rounded": AR.SIG_A1}, "D12_to_D34": {"sigma_rounded": AR.SIG_R1}}}))
    (sb / ".gitignore").write_text("results/\n.scratch/\n.claude/\n__pycache__/\n")
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=sb, check=True, capture_output=True)
    g("init", "-q"); g("add", "-A"); g("commit", "-q", "-m", "x"); g("tag", AR.PLAN_TAG)
    g("worktree", "add", "-q", ".claude/worktrees/diag34", "-b", "diag34", AR.PLAN_TAG)
    shim = sb / "shim"; shim.mkdir()
    (shim / "nvidia-smi").write_text('#!/bin/bash\ncase "$*" in *query-compute-apps*) ;; *memory.used*) echo 1234;; esac\n')
    (shim / "free").write_text('#!/bin/bash\necho "              total        used        free      shared  buff/cache   available"\n'
                               'echo "Mem:             30          10          10           1          10          20"\n')
    fakepy = shim / "fakepy"
    fakepy.write_text(f'#!/bin/bash\nexec {sys.executable} {ROOT}/tests/diag34_fake_runner.py "$@"\n')
    for f in shim.iterdir():
        f.chmod(0o755)
    return sb


def job_env(sb, **kw):
    env = dict(os.environ)
    env.update(PATH=f"{sb}/shim:{env['PATH']}", PY=f"{sb}/shim/fakepy", APY=sys.executable, SB=str(sb), DG34_POLL="0.2", FAKE_DELAY="0.0", PYTHONPATH=str(ROOT))
    env.update(kw)
    return env


def run_job(sb, job, *args, timeout=600, **envkw):
    return subprocess.run(["bash", str(sb / "scripts/diag34_job.sh"), job, *args], env=job_env(sb, **envkw), capture_output=True, text=True, timeout=timeout)


def sandbox_procs(sb):
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit() and int(d) != os.getpid():
            try:
                cmd = Path(f"/proc/{d}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if str(sb) in cmd:
                out.append((d, cmd[:110]))
    return out


def wait_until(cond, secs):
    t0 = time.time()
    while time.time() - t0 < secs:
        if cond():
            return True
        time.sleep(0.2)
    return False


def tag_keys(f):
    return [(r["n_links"], r["n_demos"], r["seed_idx"]) for r in map(json.loads, f.read_text().splitlines())]


def test_job_dry_run_and_gate_cli_in_sandbox(tmp_path):
    sb = make_sandbox(tmp_path)
    assert not (sb / "results/diag34").exists()                                                 # independent of the repo's results/diag34
    r = run_job(sb, "w01", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("DRY: [arm]") == 11 and r.stdout.count("DRY: [repro]") == 2 and r.stdout.count("DRY: [health]") == 2
    assert "preflight FAIL" not in r.stdout and "success" not in r.stdout.lower().replace("no result was printed", "")
    r2 = run_job(sb, "w2", "--dry-run", "--arms", "ALL34,C12")
    assert r2.returncode == 0 and r2.stdout.count("DRY: [arm]") == 3 and r2.stdout.count("DRY: [repro]") == 1 and "repro_check.py --w2" in r2.stdout
    assert run_job(sb, "w01", "--arms", "A1").returncode == 2                                    # --arms refused outside dry-run
    g = subprocess.run([sys.executable, str(sb / "scripts/diag34_gate.py")], capture_output=True, text=True, cwd=sb, env=job_env(sb))
    assert g.returncode == 2 and g.stdout == ""                                                 # no data: N3
    assert not (sb / "results/diag34").exists()


def test_M1_gpujob_kill_leaves_no_orphan_and_resubmit_has_no_duplicates(tmp_path):
    """tsp -k sends SIGTERM to the job's process group only; `timeout` runs in its own group (review r2 M1).  Emulate: SIGTERM to the job's group."""
    sb = make_sandbox(tmp_path)
    job = str(sb / "scripts/diag34_job.sh")
    p = subprocess.Popen(["bash", job, "w01"], env=job_env(sb, FAKE_DELAY="0.5"), start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    f = sb / "results/diag34/dg34_repro_FlowMatching.jsonl"
    assert wait_until(lambda: f.exists() and f.read_text().count("\n") >= 1, 90), "runner never wrote a row"
    assert sandbox_procs(sb), "expected the fake runner to be alive"
    os.killpg(p.pid, signal.SIGTERM)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 143, out[-400:]
    assert wait_until(lambda: not sandbox_procs(sb), 10), sandbox_procs(sb)                    # no orphan runner / worker
    log = (sb / ".scratch/diag34_logs/job_w01.log").read_text()
    assert "TERM/INT: runner stopped" in log
    # re-submit: resumes, finishes, no duplicate rows
    r = run_job(sb, "w01")
    assert r.returncode == 0, r.stdout[-600:]
    assert not sandbox_procs(sb)
    total = 0
    for pl in AR.plan("w01"):
        tag = pl.split("|")[1]; want = int(pl.split("|")[8])
        fn = sb / ("results/diag34/health" if pl.startswith("health") else "results/diag34") / f"{tag}.jsonl"
        keys = tag_keys(fn)
        assert len(keys) == len(set(keys)) == want, (tag, len(keys), want)
        total += want
    assert total == 186 - 2 + 2 and "norm_success" not in r.stdout + out                      # the job never prints a success rate
    log = (sb / ".scratch/diag34_logs/job_w01.log").read_text()
    assert "gpu memory.used peak over the job: 1234 MiB" in log and "gpu_mem_peak=" in log      # R8
    # ---- gate + w2 + analysis, then M2 (scripts changed after the tag)
    g = subprocess.run([sys.executable, str(sb / "scripts/diag34_gate.py")], capture_output=True, text=True, cwd=sb, env=job_env(sb))
    assert g.returncode == 0 and g.stdout.splitlines()[0] == "RUN ALL34", g.stdout + g.stderr
    r = run_job(sb, "w2")
    assert r.returncode == 0, r.stdout[-600:]
    done = json.loads((sb / "results/diag34/wave2_done.json").read_text())
    assert done["ran"] == ["ALL34"] and done["skipped"] == [] and done["finished"]
    assert len(tag_keys(sb / "results/diag34/dg34_repro2_FlowMatching.jsonl")) == 1
    assert "already finished" in run_job(sb, "w2").stdout                                       # nothing is re-run
    a = subprocess.run([sys.executable, str(sb / "scripts/analyze_diag34.py"), "--boot", "200"], capture_output=True, text=True, cwd=sb, env=job_env(sb))
    assert a.returncode == 0, a.stdout[-500:] + a.stderr[-500:]
    rep = (sb / "results/diag34/diag34_report.md").read_text()
    assert "w2 已完成" in rep and "中間版" not in rep and "**X1**" in rep
    arms = sb / "scripts/diag34_arms.py"                                                       # M2: change S34 steps after the tag
    src = arms.read_text()
    assert 'steps 24000 -> 72000 (D=34)' in src
    arms.write_text(src.replace('_methods(steps=72000), "K", "steps 24000 -> 72000 (D=34)"', '_methods(steps=36000), "K", "steps 24000 -> 72000 (D=34)"'))
    pf = run_job(sb, "w01")
    assert pf.returncode == 2 and "preflight FAIL: main tree scripts + plan == tag" in pf.stdout
    g = subprocess.run([sys.executable, str(sb / "scripts/diag34_gate.py")], capture_output=True, text=True, cwd=sb, env=job_env(sb))
    assert g.returncode == 2 and g.stdout == ""
    a = subprocess.run([sys.executable, str(sb / "scripts/analyze_diag34.py"), "--boot", "200"], capture_output=True, text=True, cwd=sb, env=job_env(sb))
    assert a.returncode == 2
    rep = (sb / "results/diag34/diag34_report.md").read_text()
    assert "腳本與 tag 不同" in rep and "scripts/diag34_arms.py" in rep and "本診斷不產生判讀" in rep and "## D." not in rep
    arms.write_text(src)                                                                       # restored: back to normal
    assert subprocess.run([sys.executable, str(sb / "scripts/diag34_gate.py")], capture_output=True, text=True, cwd=sb, env=job_env(sb)).returncode == 0


def test_R1_resubmit_does_not_skip_the_health_check(tmp_path):
    sb = make_sandbox(tmp_path)
    r = run_job(sb, "w01", FAKE_LOSS="3")                                                       # health cell with 3x loss: exit 43
    assert r.returncode == 43, r.stdout[-500:]
    r = run_job(sb, "w01")                                                                      # re-submit: the tag is 'complete' but must still fail its check
    assert r.returncode == 43 and "skip dg34_health_W" in r.stdout and "ABORT health cell failed dg34_health_W" in r.stdout
    assert not sandbox_procs(sb)


def test_R11_watchdog_stops_a_hanging_runner(tmp_path):
    sb = make_sandbox(tmp_path)
    r = run_job(sb, "w01", FAKE_HANG_AFTER="1", DG34_WD_FACTOR="0.001", DG34_WD_MIN="2", timeout=300)
    assert r.returncode == 44, r.stdout[-600:]
    assert "ABORT watchdog dg34_repro_FlowMatching" in r.stdout
    assert wait_until(lambda: not sandbox_procs(sb), 10), sandbox_procs(sb)
    assert len(tag_keys(sb / "results/diag34/dg34_repro_FlowMatching.jsonl")) == 1
    # defaults are the plan's: factor 3, floor 10 min, poll 30 s
    job = (ROOT / "scripts/diag34_job.sh").read_text()
    assert "DG34_WD_FACTOR:-3" in job and "DG34_WD_MIN:-600" in job and "DG34_POLL:-30" in job
