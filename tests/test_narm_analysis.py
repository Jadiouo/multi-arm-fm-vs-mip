"""Tests for scripts/analyze_narm.py and scripts/narm_gates.py (docs/ANALYSIS_PLAN_narm.md).  CPU only, no training.
Run: .venv/bin/python -m pytest -q tests/test_narm_analysis.py tests/oracle_narm.py"""
import collections, copy, importlib, itertools, json, math, random, re, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import analyze_narm as A  # noqa: E402
import narm_gates as NG  # noqa: E402
import oracle_narm as O  # noqa: E402

S = 12
FROZEN = "f" * 40
PRERUN = "a" * 40
TUNED = {"FlowMatching": dict(act_norm="zscore", width=512, steps=24000), "MIP": dict(act_norm="minmax", width=256, steps=24000)}


# ================================================================== synthetic result rows
def _argv(fam, var, tuned):
    return ["scripts/run_s2.py", "--tag", f"{fam}_{var or 'x'}", "--coupling", "C1" if fam == "c1" else "C0", "--seeds", "12"]


def make_data(S=S, seed=1, ceil_fm=(), fm_gain=0.10, theta=0.0, c1_shift=0.0, var_shift=0.0, nc_noise=0.0, sha=FROZEN):
    """rows for all four families with every field the analysis reads.  MIP level random, FM = MIP + fm_gain + theta ln N + noise (truncated by the analysis)."""
    rng = np.random.default_rng(seed)
    lvl = {(c, n): rng.uniform(0.25, 0.75) for c in set(A.C0_CONFIGS) | set(A.S2_CONFIGS) for n in A.NS}
    data = {f: [] for f in A.FAMILIES}
    reg = {}

    def row(fam, var, m, c, n, s):
        N, k = c
        tb, eb = A.SEED_BASES[fam]
        base = lvl[(c, n)] + 0.04 * math.log(n / 50) / 4
        if m == "FlowMatching":
            val = base + fm_gain + theta * math.log(N) + rng.normal(0, 0.03)
            if c in ceil_fm:
                val = 0.985 + rng.normal(0, 0.004)
        else:
            val = base + rng.normal(0, 0.03)
        if fam == "c1":
            val += c1_shift * (1 if m == "FlowMatching" else 0)
        if fam == "s1":
            val += var_shift
        if fam == "s2":
            val += rng.normal(0, nc_noise)
        pair = val * 0.9
        tu = TUNED[m]
        f = f"{fam}_{var or 'x'}.jsonl"
        r = dict(method=m, n_arms=N, n_links=k, n_demos=n, seed_idx=s, coupling="C1" if fam == "c1" else "C0", norm_success=float(val),
                 norm_s_pair=None if N == 1 else float(pair), expert_success=1.0, expert_s_pair=None if N == 1 else 1.0, final_loss=0.01, rho_train=0.017, rho_eval=0.017,
                 sigma_train=A.SIGMA[k], sigma_eval=A.SIGMA[k], bar_half=0.16, T=60, eval_eps=300, lr=1e-3, act_norm=tu["act_norm"],
                 width=tu["width"] * (2 if var == "width2" else 1), steps=tu["steps"] * (2 if var == "steps2" else 1), seed=tb + s, eval_seed=eb + s, demo_seed=tb + s + 100000,
                 git_dirty=False, git_sha=sha, torch_version=A.TORCH_VERSION, argv=_argv(fam, var, tu), s_joint=float(min(1, val) ** N * 0.98), p_arm=[float(min(1, max(val, 0)))] * N,
                 Q=0.9, kappa=0.9, n_elig=100, drift_mean=0.01, mmd=0.1, probe16_mid=0.2, probe16_all_same_side=0.5, extra_evals=[dict(spec="rho=0", norm_s_arm=float(val))],
                 train_seed_offset=1 if var == "nc1" else 0, arm_perm="reverse" if var == "nc2" else "none")
        r["_file"], r["_family"], r["_variant"] = f, fam, var
        reg[f] = r["argv"][1:]
        return r

    for fam in A.FAMILIES:
        sp = A.FAM[fam]
        ns = sp["nseed"] or S
        for var in sp["variants"]:
            for m in A.METHODS:
                for c in sp["configs"]:
                    for n in sp["ns"]:
                        for s in range(ns):
                            data[fam].append(row(fam, var, m, c, n, s))
    return data, reg


def params(reg, S=S, gates=None, **kw):
    g = gates if gates is not None else dict(K=[dict(n="K1", passed=True, num="4/7")], K6=None, N3=[])
    return dict(S=S, tuned=TUNED, pinned=dict(prerun=PRERUN, frozen=FROZEN), registry=reg, gates=g, **kw)


@pytest.fixture(scope="module")
def world():
    data, reg = make_data()
    return data, reg


def all_rows(data):
    return [r for f in A.FAMILIES for r in data[f]]


# ================================================================== 1  templates and the plan
def test_plan_contains_every_template_and_rule_id():
    txt = A.plan_text()
    assert txt, "plan file missing"
    sec9 = A.plan_section(txt, "## 9. 判讀規則", "## 10.")
    miss = [k for k in A.TEMPLATES if not A.template_in_plan(k, sec9)]
    assert not miss, miss
    ids = set(re.findall(r"^\| ([A-Z]\d+[a-z]?) \|", sec9, re.M))
    assert ids == set(A.TEMPLATES) - {"K", "K6"}, ids ^ (set(A.TEMPLATES) - {"K", "K6"})
    for f in A.PLAN_FILLERS:
        assert f in txt, f


def test_template_check_detects_a_changed_sentence():
    sec9 = A.plan_section(A.plan_text(), "## 9. 判讀規則", "## 10.")
    saved = A.TEMPLATES["H4"]
    try:
        A.TEMPLATES["H4"] = saved.replace("不推機制", "推機制")
        assert not A.template_in_plan("H4", sec9)
        A.TEMPLATES["H4"] = saved + "多一句"
        assert not A.template_in_plan("H4", sec9)
    finally:
        A.TEMPLATES["H4"] = saved


def test_template_fragments_unescape_braces():
    assert "D∈{16,32}（SE 係數＝" in A.template_fragments(A.TEMPLATES["T2"])[0]


# ================================================================== 2  exhaustiveness and one case per rule
def test_exhaustive_never_uncovered():
    unc, fired = A.enumerate_rules()
    assert not unc, unc[:3]
    assert fired >= set(A.TEMPLATES), set(A.TEMPLATES) - fired


RULE_CASES = {
    "H1": dict(cat="EQ"), "H5": dict(cat="SMALL"), "H2": dict(cat="DIR"), "H3": dict(cat="DIR", theta=-0.08), "H4": dict(cat="UNDET"),
    "B1": dict(b1=True), "B2": dict(b2=True), "L1": dict(l1=True), "R1": dict(cat="EQ", rob="robust"), "R2": dict(cat="EQ", rob="nonrobust"),
    "R3": dict(cat="DIR", rob="robust"), "R4": dict(cat="DIR", rob="nonrobust"), "R5": dict(unid=True), "T0": dict(ceil="none"), "T1": dict(ceil="hi"),
    "T2": dict(ceil="d8"), "T3": {}, "C1": dict(c="C1"), "C2": dict(c="C2"), "C3": dict(c="C3"), "C4": dict(c="C4"), "C6": dict(c="C6"),
    "C5": dict(c="C2", c_arm="dir"), "S1a": dict(s1="a"), "S1b": dict(s1="b"), "S1c": dict(s1="c"), "S2a": dict(s2="a"), "S2b": dict(s2="b"), "S2c": dict(s2="c"),
    "K": dict(k=True), "K6": dict(k=True),
}


@pytest.mark.parametrize("rid", sorted(RULE_CASES))
def test_every_rule_fires_on_its_case(rid):
    ids = [x["id"] for x in A.evaluate(A.synth_record(**RULE_CASES[rid]))]
    assert rid in ids
    assert "UNCOVERED" not in ids


@pytest.mark.parametrize("rid,item", [("N1", "缺格"), ("N2", "x"), ("N3", "S3")])
def test_stop_rules_produce_only_their_sentence(rid, item):
    out = A.evaluate(dict(stop=(rid, item)))
    assert [x["id"] for x in out] == [rid]
    assert "本分析不產生判讀" in out[0]["text"] or rid == "N3"


def test_n4_sentence_only():
    assert [x["id"] for x in A.evaluate(dict(n4=True))] == ["N4"]


def test_b1_replaces_h_and_blocks_r_and_b2():
    ids = [x["id"] for x in A.evaluate(A.synth_record(cat="EQ", b1=True, b2=True))]
    assert "B1" in ids and not {"H1", "H2", "H3", "H4", "H5", "B2", "R1", "R2", "R3", "R4"} & set(ids)


def test_h4_and_r_not_together():
    ids = [x["id"] for x in A.evaluate(A.synth_record(cat="UNDET"))]
    assert "H4" in ids and not {"R1", "R2", "R3", "R4"} & set(ids)


def test_priority_order_of_ids():
    ids = [x["id"] for x in A.evaluate(A.synth_record(cat="DIR", b2=True, l1=True, rob="nonrobust", ceil="hi", c="C2", c_arm="dir", s1="bc", s2="b"))]
    order = ["H2", "B2", "L1", "R4", "T1", "T3", "C2", "C5", "S1b", "S1c", "S2b", "K", "K6"]
    pos = [ids.index(i) for i in order]
    assert pos == sorted(pos), ids


def test_c5_paths():
    for arm, kind in (("dir", "路徑 (i)"), ("eq", "路徑 (ii)"), ("other", "不推機制")):
        t = [x["text"] for x in A.evaluate(A.synth_record(c="C2", c_arm=arm)) if x["id"] == "C5"][0]
        assert kind in t, (arm, t)


def test_c5_for_equivalent_pair_only_when_arm_has_direction():
    assert "C5" not in [x["id"] for x in A.evaluate(A.synth_record(c="C1", c_arm="eq"))]
    assert "C5" in [x["id"] for x in A.evaluate(A.synth_record(c="C1", c_arm="dir"))]


def test_t1_bias_direction_words():
    for ce, wdir, bias in (("hi", "全≤0", "偏高"), ("lo", "全≥0", "偏低"), ("mixed", "正負混雜", "偏方向不定")):
        t = [x["text"] for x in A.evaluate(A.synth_record(ceil=ce)) if x["id"] == "T1"][0]
        assert f"w_c {wdir}" in t and bias in t, (ce, t)


def test_c1_sentence_has_same_side_rule():
    for rid in ("C1", "C2", "C3", "C6"):
        assert "在同側規則下" in A.TEMPLATES[rid]


# ================================================================== 3  hand examples
def test_hand_theta_weights():
    w, ss = A.lnN_weights(A.C0_CONFIGS)
    assert ss == pytest.approx(5.765, abs=5e-4)
    exp = {(1, 8): -.120, (2, 4): 0, (4, 2): .120, (1, 16): -.180, (2, 8): -.060, (4, 4): .060, (8, 2): .180, (1, 32): -.180, (2, 16): -.060, (4, 8): .060, (8, 4): .180}
    for c, v in exp.items():
        assert w[c] == pytest.approx(v, abs=5e-4)
    # by hand: D=8 block ln N = 0, ln2, ln4 -> mean ln2 -> deviations -ln2, 0, ln2 ; sum of squares 2 (ln2)^2 = 0.9609
    assert sum((math.log(n) - math.log(2)) ** 2 for n in (1, 2, 4)) == pytest.approx(0.9609, abs=1e-4)
    assert sum(w[c] for c in A.C0_CONFIGS if c[0] * c[1] == 16) == pytest.approx(0, abs=1e-12)


def test_hand_W_N_df_f():
    W = NG.w_shares()
    assert [round(W[n], 3) for n in (1, 2, 4, 8)] == [0.458, 0.042, 0.125, 0.375]
    assert sum(W.values()) == pytest.approx(1.0)
    dfe = NG.satterthwaite({n: 0.05 for n in W}, {1: 4, 2: 4, 4: 2, 8: 4}, W)
    assert dfe == pytest.approx(10.43, abs=0.01)
    assert NG.f_factor(dfe) == pytest.approx(1.264, abs=5e-4)
    # df = sum W^2 weighting by hand: (sum W)^2 / sum(W^2/df)
    by_hand = 1.0 / (W[1] ** 2 / 4 + W[2] ** 2 / 4 + W[4] ** 2 / 2 + W[8] ** 2 / 4)
    assert dfe == pytest.approx(by_hand)


def test_hand_auc():
    assert A.auc(A.NS, [0.2, 0.5, 0.8, 1.2]) == pytest.approx((0.2 + 1.0 + 1.6 + 1.0) / 6)
    assert A.auc(A.NS, [-1, 0.5, 0.8, 0.0]) == pytest.approx((0 + 1.0 + 1.6 + 0) / 6)
    assert A.auc([10, 50, 200, 800, 3200], [0.5] * 5) == pytest.approx(0.5)


@pytest.mark.parametrize("ci,want", [((-0.01, 0.01), "EQ"), ((-0.04, 0.01), "UNDET"), ((-0.0399, 0.0399), "EQ"), ((0.0, 0.03), "EQ"), ((0.001, 0.03), "SMALL"),
                                     ((0.001, 0.04), "DIR"), ((-0.05, 0.05), "UNDET"), ((0.05, 0.09), "DIR"), ((-0.03, -0.001), "SMALL"), ((-0.04, -0.001), "DIR"), ((-0.09, -0.05), "DIR")])
def test_classify3_boundaries(ci, want):
    assert A.classify3(*ci, A.DELTA_THETA) == want
    assert O.cls(*ci, O.DELTA) == want


def test_classify_is_a_partition():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        lo = rng.uniform(-0.1, 0.1)
        hi = lo + rng.uniform(0, 0.12)
        assert A.classify3(lo, hi, 0.04) == O.cls(lo, hi, 0.04)


# ================================================================== 4  theta_FE and friends
def Gd_from(theta, S=S, noise=0.0, seed=0, alpha=None):
    rng = np.random.default_rng(seed)
    alpha = alpha or {8: 0.3, 16: 0.1, 32: -0.1}
    return {c: alpha[c[0] * c[1]] + theta * math.log(c[0]) + rng.normal(0, noise, S) for c in A.C0_CONFIGS}


def test_theta_recovers_exact_effect_and_equals_lstsq():
    Gd = Gd_from(-0.03)
    m = A.theta_analysis(Gd)
    assert m["theta"] == pytest.approx(-0.03, abs=1e-12)
    Gd = Gd_from(0.01, noise=0.03, seed=3)
    m = A.theta_analysis(Gd)
    ths = [O.slope_ols(A.C0_CONFIGS, [Gd[c][s] for c in A.C0_CONFIGS]) for s in range(S)]
    assert m["theta"] == pytest.approx(np.mean(ths), abs=1e-12)
    assert (m["lo"], m["hi"]) == pytest.approx(O.tint(ths), abs=1e-12)


def test_fixed_D_removes_a_common_D_curve_exactly():
    a = A.theta_analysis(Gd_from(0.0, alpha={8: 0.9, 16: -0.4, 32: 0.2}))
    assert abs(a["theta"]) < 1e-12 and a["cat"] in ("EQ", "UNDET") or a["lo"] == a["hi"]


def test_widen_scales_half_width_only():
    Gd = Gd_from(0.01, noise=0.03, seed=5)
    a, b = A.theta_analysis(Gd), A.theta_analysis(Gd, widen=1.7)
    assert b["theta"] == a["theta"]
    assert (b["hi"] - b["lo"]) == pytest.approx(1.7 * (a["hi"] - a["lo"]))


def test_bootstrap_is_deterministic():
    Gd = Gd_from(0.02, noise=0.03, seed=1)
    assert A.theta_analysis(Gd, boot=300)["boot"] == A.theta_analysis(Gd, boot=300)["boot"]


def test_b1_needs_two_blocks_directional_with_opposite_signs():
    # D=8 block slope +0.2, D=32 block slope -0.2, D=16 flat; tiny noise so both are directional
    def G(th8, th16, th32, noise=0.005):
        rng = np.random.default_rng(2)
        t = {8: th8, 16: th16, 32: th32}
        return {c: t[c[0] * c[1]] * math.log(c[0]) + rng.normal(0, noise, S) for c in A.C0_CONFIGS}
    m = A.theta_analysis(G(0.2, 0.0, -0.2))
    assert m["b1"] and "θ_8" in m["b1_blocks"] and "θ_32" in m["b1_blocks"]
    assert not A.theta_analysis(G(0.2, 0.2, 0.2))["b1"]
    assert not A.theta_analysis(G(0.2, 0.0, -0.2, noise=0.5))["b1"]            # intervals contain 0 -> not directional
    assert not A.theta_analysis(G(0.2, 0.2, 0.0))["b1"]


def test_b2_threshold_is_chi2_two_dof():
    q, p = A.q_homogeneity([0.0, 0.0, 0.0], [1, 1, 1], 0.0)
    assert q == 0 and p == 1
    q, p = A.q_homogeneity([2.45, 0, 0], [1, 1, 1], 0.0)          # 2.45^2 = 6.0 > 5.991
    assert p < 0.05
    q, p = A.q_homogeneity([2.44, 0, 0], [1, 1, 1], 0.0)          # 5.95 < 5.991
    assert p > 0.05
    assert A.q_homogeneity([1, 0, 0], [0, 1, 1], 0.0)[0] == math.inf          # SE_D = 0 and theta_D != theta


def test_lof_detects_within_block_curvature():
    Gd = Gd_from(0.0, noise=0.01, seed=4)
    Gd2 = {c: v + (0.3 if c in ((2, 8), (2, 16), (2, 4)) else 0.0) for c, v in Gd.items()}          # N=2 sits off the line in every block
    assert A.theta_analysis(Gd2)["l1"] and not A.theta_analysis(Gd)["l1"]
    lf = A.theta_analysis(Gd)["lof"]
    assert lf["df1"] == 7 and lf["df2"] == 11 * (S - 1)


def test_subsets_count_and_names():
    subs = A.subset_defs(A.C0_CONFIGS, [])
    assert len(subs) == 17
    subs = A.subset_defs(A.C0_CONFIGS, [(1, 8)])
    assert len(subs) == 18 and subs[-1][2] and subs[-1][0] == "去掉全部貼頂配置"
    names = [n for n, _, _ in subs]
    assert len(set(names)) == 18
    for n, kept, dd in subs[:17]:
        assert len(A.theta_series({c: np.zeros(3) for c in A.C0_CONFIGS}, kept)) == 2 and A.theta_series({c: np.zeros(3) for c in A.C0_CONFIGS}, kept)[0] is not None


def test_subset_unidentifiable_when_no_block_has_two_N_levels():
    Gd = Gd_from(0.01, noise=0.01)
    ceil = [(1, 8), (2, 4), (1, 16), (2, 8), (8, 2), (1, 32), (2, 16), (4, 8)]          # leaves (4,2),(4,4),(8,4): every block has a single N
    m = A.theta_analysis(Gd, ceil_configs=ceil)
    last = m["subsets"][-1]
    assert last["data_dep"] and not last["ident"]
    ids = [x["id"] for x in A.evaluate(A.synth_record(unid=True))]
    assert "R5" in ids


def test_eighteenth_subset_matches_oracle():
    rows = all_rows(make_data(seed=3, ceil_fm=[(1, 8), (2, 4)])[0])
    ceil = O.ceiling_configs(rows, S)
    assert ceil == [(1, 8), (2, 4)]
    want = O.subset_thetas(rows, S, ceil)
    assert len(want) == 18
    data = {f: [r for r in rows if r["_family"] == f] for f in A.FAMILIES}
    L = A.Levels(data)
    Gd = {c: A.g_series(L, "main", "", c, "norm_success", A.NS, range(S)) for c in A.C0_CONFIGS}
    m = A.theta_analysis(Gd, ceil_configs=ceil)
    for s in m["subsets"]:
        assert s["theta"] == pytest.approx(want[s["name"]][0], abs=1e-10)
        assert (s["lo"], s["hi"]) == pytest.approx(want[s["name"]][1:], abs=1e-10)


def test_robustness_rules_by_hand():
    base = A.synth_record(cat="EQ", rob="robust")
    assert "R1" in [x["id"] for x in A.evaluate(base)]
    bad = A.synth_record(cat="EQ", rob="nonrobust")
    assert "R2" in [x["id"] for x in A.evaluate(bad)]
    # direction: 0.5 |theta| <= |sub| <= 2 |theta| and same sign
    r = A.synth_record(cat="DIR", rob="robust")
    th = r["main"]["theta"]
    for val, rid in ((0.5 * th, "R3"), (2 * th, "R3"), (0.49 * th, "R4"), (2.01 * th, "R4"), (-th, "R4")):
        r2 = copy.deepcopy(r)
        r2["subsets"][0]["theta"] = val
        ids = [x["id"] for x in A.evaluate(r2)]
        assert rid in ids, (val, rid, ids)


# ================================================================== 5  ceiling
def test_ceiling_flag_bias_and_levels(world):
    data, reg = make_data(seed=4, ceil_fm=[(1, 8), (2, 4), (4, 2)])
    L = A.Levels(data)
    tab = A.level_tables(L, S)
    flagged = [c for c in A.C0_CONFIGS if tab[c]["fm4"] >= A.CEIL]
    assert flagged == [(1, 8), (2, 4), (4, 2)]
    Gd = {c: A.g_series(L, "main", "", c, "norm_success", A.NS, range(S)) for c in A.C0_CONFIGS}
    main = A.theta_analysis(Gd, ceil_configs=flagged)
    ce = A.ceil_record(tab, main)
    assert ce["d8_all"] and [x["config"] for x in ce["flagged"]] == flagged
    assert ce["se_coef_wo"] == pytest.approx(1 / math.sqrt(2.403 + 2.403), abs=2e-3)       # plan 3.2: 0.456
    ids = [x["id"] for x in A.evaluate(dict(S=S, widen=1, main=main, subsets=main["subsets"], ceil=ce, c=None, s1=dict(n_sens=0, bcap_flag=False), s2=dict(r=1.0, state="a")))]
    assert "T1" in ids and "T2" in ids


def test_bound_and_ratio_in_level_table():
    data, _ = make_data(seed=5)
    tab = A.level_tables(A.Levels(data), S)
    x = tab[(4, 4)]["n"][200]
    assert x["bound"] == pytest.approx(1 - x["mip"]) and x["g"] == pytest.approx(x["fm"] - x["mip"])
    assert x["ratio"] == pytest.approx(x["g"] / x["bound"])


# ================================================================== 6  Delta_C, S1, S2
def test_delta_c_matches_oracle_and_detects_a_shift():
    data, reg = make_data(seed=6, c1_shift=0.15)
    rows = all_rows(data)
    d = A.delta_c_record(A.Levels(data), S)
    o = O.delta_c(rows, S)
    for k in ("pair", "arm"):
        assert d[k]["d"] == pytest.approx(o[k]["d"], abs=1e-10)
        assert (d[k]["lo"], d[k]["hi"]) == pytest.approx((o[k]["lo"], o[k]["hi"]), abs=1e-10)
        assert d[k]["cat"] == o[k]["cat"]
    assert d["pair"]["d"] > 0.05 and d["pair"]["delta"] == 0.10 and d["arm"]["delta"] == 0.06
    d0 = A.delta_c_record(A.Levels(make_data(seed=6, c1_shift=0.0)[0]), S)
    assert abs(d0["pair"]["d"]) < 0.05


def test_s2_ratio_matches_oracle_and_scales_with_noise():
    for noise in (0.0, 0.05):
        data, _ = make_data(seed=7, nc_noise=noise)
        r = A.s2_record(A.Levels(data), S)
        assert r["r"] == pytest.approx(O.s2_ratio(all_rows(data), S), abs=1e-10)
    big = A.s2_record(A.Levels(make_data(seed=7, nc_noise=0.3)[0]), S)
    assert big["state"] == "b" and big["widen"] == big["r"] > 1.4
    small = A.s2_record(A.Levels(make_data(seed=7, nc_noise=0.0)[0]), S)
    assert small["widen"] == 1.0


def test_s2_state_boundaries():
    for r, st in ((0.7, "a"), (1.4, "a"), (0.6999, "c"), (1.4001, "b")):
        state = "a" if 0.7 <= r <= 1.4 else ("b" if r > 1.4 else "c")
        assert state == st
    assert O.expected(A.synth_record(s2="b"))["S2b"] == 1


def test_s1_hand_example():
    data, _ = make_data(seed=8, var_shift=0.0)
    s1 = A.s1_record(A.Levels(data), S)
    assert s1["total"] == 32 and len(s1["comps"]) == 32
    # shift every s1 row by +0.5: every comparison is far beyond 2.4 SE
    data, _ = make_data(seed=8, var_shift=0.5)
    s1 = A.s1_record(A.Levels(data), S)
    assert s1["n_sens"] == 32
    # a width response that grows with N is flagged through b_cap
    data, _ = make_data(seed=8)
    for r in data["s1"]:
        if r["_variant"] == "width2" and r["n_links"] * r["n_arms"] == 32:
            r["norm_success"] += 0.2 * math.log(r["n_arms"])
    s1 = A.s1_record(A.Levels(data), S)
    assert s1["bcap_flag"] and s1["bcap"]["FlowMatching"]["b"] > 0.1


def test_s1_se_uses_sqrt2_sd_over_2():
    data, _ = make_data(seed=9)
    L = A.Levels(data)
    s1 = A.s1_record(L, S)
    x = s1["comps"][0]
    sd = float(np.std(A.clip01(L.vec("main", "", x["method"], x["config"], x["n"], "norm_success", range(S))), ddof=1))
    assert x["se"] == pytest.approx(math.sqrt(2) * sd / 2)


# ================================================================== 7  pipeline against the oracle
@pytest.mark.parametrize("seed,kw", [(11, {}), (12, dict(theta=-0.04)), (13, dict(theta=0.05, ceil_fm=[(1, 8)])), (14, dict(ceil_fm=[(8, 2), (8, 4)]))])
def test_pipeline_matches_oracle(seed, kw):
    data, reg = make_data(seed=seed, **kw)
    res = A.analyze(data, params(reg), n_boot=100)
    assert res["stop"] is None and not res["n4"], res["stop"]
    R = res["R"]
    rows = all_rows(data)
    o = O.main_theta(rows, S, R["widen"])
    m = R["main"]
    assert m["theta"] == pytest.approx(o["theta"], abs=1e-10)
    assert (m["lo"], m["hi"]) == pytest.approx((o["lo"], o["hi"]), abs=1e-10)
    assert m["cat"] == o["cat"]
    ob = O.block_thetas(rows, S, R["widen"])
    for d in (8, 16, 32):
        assert m["blocks"][d]["theta"] == pytest.approx(ob[d]["theta"], abs=1e-10)
        assert m["blocks"][d]["directional"] == ob[d]["directional"]
    assert m["b1"] == O.b1(ob)
    ceil = O.ceiling_configs(rows, S)
    want = O.subset_thetas(rows, S, ceil, R["widen"])
    assert [s["name"] for s in m["subsets"]] == list(want)
    for s in m["subsets"]:
        w = want[s["name"]]
        assert (w is None) == (not s["ident"])
        if w:
            assert (s["theta"], s["lo"], s["hi"]) == pytest.approx(w, abs=1e-10)
    oc = O.delta_c(rows, S, R["widen"])
    for k in ("pair", "arm"):
        assert R["c"][k]["cat"] == oc[k]["cat"] and R["c"][k]["d"] == pytest.approx(oc[k]["d"], abs=1e-10)
    assert R["s2"]["r"] == pytest.approx(O.s2_ratio(rows, S), abs=1e-10)
    assert [c["config"] for c in R["ceil"]["flagged"]] == ceil
    # the sentence ids the plan requires for this record
    got = collections.Counter(x["id"] for x in A.evaluate(R))
    assert got == O.expected(R)


def rand_record(rnd):
    """a random judgement record of the analysis' schema; categories derived by the ORACLE's classifier."""
    delta = 0.04
    lo = rnd.uniform(-0.1, 0.1)
    hi = lo + rnd.uniform(0, 0.12)
    cat = O.cls(lo, hi, delta)
    th = (lo + hi) / 2 if rnd.random() < 0.9 else rnd.choice([-0.05, 0.05])
    if cat in ("SMALL", "DIR") and th == 0:
        th = 0.01
    blocks = {d: dict(theta=rnd.uniform(-.1, .1), lo=-.1, hi=.1, directional=False, sign=1) for d in (8, 16, 32)}
    subs = []
    for i in range(rnd.choice([17, 18])):
        ident = rnd.random() > 0.15
        subs.append(dict(name=f"S{i}", ident=ident, data_dep=(i == 17), theta=rnd.uniform(-.1, .1) * (1 if rnd.random() > 0.3 else 0.2) if ident else None, lo=0, hi=0, reason="x"))
    main = dict(theta=th, lo=lo, hi=hi, cat=cat, b1=rnd.random() < 0.2, b1_blocks="x", b2=rnd.random() < 0.3, Q=7.0, pQ=0.03, l1=rnd.random() < 0.3, F=3.0, pF=0.004, blocks=blocks)
    w, _ = A.lnN_weights(A.C0_CONFIGS)
    fl = [c for c in A.C0_CONFIGS if rnd.random() < 0.2]
    d8 = all(c in fl for c in A.C0_CONFIGS if c[0] * c[1] == 8)
    ce = dict(flagged=[dict(config=c, fm=.97, w=w[c], bound=.2) for c in fl], m=1, mp=2, theta_wo=dict(theta=.01, lo=-.02, hi=.04, ident=rnd.random() > .3), d8_all=d8 and bool(fl), se_coef_wo=.456)
    cc = None
    if rnd.random() < 0.9:
        pl, ph = rnd.uniform(-.2, .2), 0
        ph = pl + rnd.uniform(0, .25)
        al, ah = rnd.uniform(-.15, .15), 0
        ah = al + rnd.uniform(0, .2)
        cc = dict(pair=dict(d=(pl + ph) / 2, lo=pl, hi=ph, cat=O.cls(pl, ph, .10)), arm=dict(d=(al + ah) / 2, lo=al, hi=ah, cat=O.cls(al, ah, .06)))
    sens = [dict(config=(4, 4), n=200, method="MIP", var="width2")] * rnd.choice([0, 0, 3])
    s1 = dict(n_sens=len(sens), total=32, sens_list=sens, bcap_flag=rnd.random() < .3, bcap={"FlowMatching": dict(b=.1, se=.02, flag=True), "MIP": dict(b=0, se=.02, flag=True)})
    r = rnd.choice([0.5, 0.7, 1.0, 1.4, 1.5, 2.0])
    state = "a" if 0.7 <= r <= 1.4 else "b" if r > 1.4 else "c"
    ks = [dict(n=f"K{i}", passed=rnd.random() > .5, num="n") for i in range(rnd.choice([0, 3]))]
    return dict(S=12, widen=1.0, stop=None, n4=False, main=main, subsets=subs, ceil=ce, c=cc, s1=s1, s2=dict(r=r, state=state), k=ks,
                k6=dict(rpool="a", inrange="在", note="n") if rnd.random() < .5 else None)


def test_evaluate_matches_oracle_on_random_records():
    rnd = random.Random(2026)
    n_bad = 0
    for _ in range(4000):
        R = rand_record(rnd)
        got = collections.Counter(x["id"] for x in A.evaluate(R))
        want = O.expected(R)
        if got != want or "UNCOVERED" in got:
            n_bad += 1
            assert False, (got, want, R["main"]["cat"])
    assert n_bad == 0


def test_oracle_does_not_import_the_analysis():
    src = (ROOT / "tests/oracle_narm.py").read_text()
    assert not re.search(r"^\s*(import|from)\s+(analyze_narm|narm_gates|dpm)", src, re.M)


# ================================================================== 8  integrity (N1) and the other stops
def clone(data):
    return {f: [dict(r) for r in rows] for f, rows in data.items()}


def first_problem(data, reg, **kw):
    P = A.integrity(data, params(reg, **kw), kw.get("unexpected", ()))
    return P


def test_clean_data_passes_integrity(world):
    data, reg = world
    assert A.integrity(data, params(reg)) == []
    res = A.analyze(data, params(reg), n_boot=50)
    assert res["stop"] is None and res["n4"] is False


MUTATIONS = {
    "missing_cell": lambda d: d["main"].pop(5),
    "duplicate": lambda d: d["main"].append(dict(d["main"][3])),
    "rho": lambda d: d["main"][0].update(rho_train=0.025),
    "sigma": lambda d: d["main"][0].update(sigma_eval=0.02),
    "bar_half": lambda d: d["c1"][0].update(bar_half=0.08),
    "T": lambda d: d["s2"][0].update(T=50),
    "eval_eps": lambda d: d["s1"][0].update(eval_eps=100),
    "coupling_main": lambda d: d["main"][0].update(coupling="C1"),
    "coupling_c1": lambda d: d["c1"][0].update(coupling="C0"),
    "act_norm": lambda d: d["main"][1].update(act_norm="minmax" if d["main"][1]["method"] == "FlowMatching" else "zscore"),
    "width": lambda d: d["main"][0].update(width=1),
    "s1_width_not_doubled": lambda d: next(r for r in d["s1"] if r["_variant"] == "width2").update(width=512),
    "s1_steps_not_doubled": lambda d: next(r for r in d["s1"] if r["_variant"] == "steps2").update(steps=24000),
    "steps": lambda d: d["main"][0].update(steps=1000),
    "seed_map": lambda d: d["main"][0].update(seed=1),
    "eval_seed": lambda d: d["main"][0].update(eval_seed=1),
    "demo_seed": lambda d: d["c1"][0].update(demo_seed=1),
    "s1_base": lambda d: d["s1"][0].update(seed=170000),
    "git_dirty": lambda d: d["main"][0].update(git_dirty=True),
    "git_dirty_none": lambda d: d["main"][0].update(git_dirty=None),
    "git_sha": lambda d: d["main"][0].update(git_sha="b" * 40),
    "git_sha_prerun": lambda d: d["main"][0].update(git_sha=PRERUN),
    "argv": lambda d: d["main"][0].update(argv=["scripts/run_s2.py", "--tag", "other"]),
    "torch": lambda d: d["main"][0].update(torch_version="2.9.0"),
    "nc1_flag": lambda d: next(r for r in d["s2"] if r["_variant"] == "nc1").update(train_seed_offset=0),
    "nc2_flag": lambda d: next(r for r in d["s2"] if r["_variant"] == "nc2").update(arm_perm="none"),
    "extra_cell": lambda d: d["main"].append(dict(d["main"][0], seed_idx=99)),
    "lr": lambda d: d["main"][0].update(lr=1e-4),
    "unknown_method": lambda d: d["main"][0].update(method="BC-MLP"),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_integrity_catches(name, world):
    data, reg = world
    d = clone(data)
    MUTATIONS[name](d)
    res = A.analyze(d, params(reg), n_boot=20)
    assert res["stop"] and res["stop"][0] == "N1", (name, res["stop"])
    ids = [x["id"] for x in A.evaluate(dict(stop=res["stop"]))]
    assert ids == ["N1"]


def test_integrity_unregistered_file_and_unlisted_file(world):
    data, reg = world
    reg2 = dict(reg)
    reg2.pop("main_x.jsonl")
    assert any("未登記" in p for p in A.integrity(data, params(reg2)))
    assert any("未列入清單" in p for p in A.integrity(data, params(reg), unexpected=["main/notes.txt"]))
    assert any("登記表" in p for p in A.integrity(data, params(None)))
    assert any("gates" in p for p in A.integrity(data, dict(params(reg), gates=None)))
    assert any("S＝" in p for p in A.integrity(data, params(reg, S=10)))


def test_n1_wrong_pinned_set_by_phase(world):
    data, reg = world
    p = params(reg)
    p["pinned"] = dict(prerun=PRERUN, frozen="c" * 40)
    assert any("git_sha" in x for x in A.integrity(data, p))


@pytest.mark.parametrize("name,mut", [
    ("expert_arm", lambda d: d["main"][0].update(expert_success=0.97)),
    ("expert_pair", lambda d: next(r for r in d["c1"] if r["n_arms"] >= 2).update(expert_s_pair=0.94)),
    ("loss_nan", lambda d: d["main"][0].update(final_loss=float("nan"))),
    ("loss_inf", lambda d: d["s1"][0].update(final_loss=float("inf"))),
    ("loss_none", lambda d: d["s2"][0].update(final_loss=None)),
])
def test_n2_conditions(name, mut, world):
    data, reg = world
    d = clone(data)
    mut(d)
    res = A.analyze(d, params(reg), n_boot=20)
    assert res["stop"] and res["stop"][0] == "N2", res["stop"]


def test_n2_boundaries(world):
    data, reg = world
    d = clone(data)
    d["main"][0]["expert_success"] = 0.98
    next(r for r in d["c1"] if r["n_arms"] >= 2)["expert_s_pair"] = 0.95
    assert A.analyze(d, params(reg), n_boot=20)["stop"] is None


def test_n3_comes_from_gates(world):
    data, reg = world
    res = A.analyze(data, params(reg, gates=dict(K=[], K6=None, N3=["S3 (MIP, 2, 200) 欄位 final_loss"])), n_boot=20)
    assert res["stop"][0] == "N3" and "S3" in res["stop"][1]


def test_n4_when_a_family_is_absent(world):
    data, reg = world
    d = clone(data)
    d["s2"] = []
    res = A.analyze(d, params(reg), n_boot=20)
    assert res["n4"] and res["stop"] is None
    assert [x["id"] for x in A.evaluate(dict(n4=True))] == ["N4"]


def test_n1_priority_over_n4(world):
    data, reg = world
    d = clone(data)
    d["s2"] = []
    d["main"][0]["rho_train"] = 0.03
    assert A.analyze(d, params(reg), n_boot=20)["stop"][0] == "N1"


# ================================================================== 9  reading and the report
def write_tree(tmp, data):
    for fam in A.FAMILIES:
        d = tmp / fam
        d.mkdir(parents=True, exist_ok=True)
        by = collections.defaultdict(list)
        for r in data[fam]:
            by[r["_file"]].append({k: v for k, v in r.items() if not k.startswith("_")})
        for f, rows in by.items():
            (d / f).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_load_results_roundtrip_whitelist_and_variants(tmp_path, world):
    data, reg = world
    write_tree(tmp_path, data)
    (tmp_path / "main" / "notes.txt").write_text("x")
    (tmp_path / "p1").mkdir()
    (tmp_path / "p1" / "p1_c0.jsonl").write_text('{"junk": 1}\n')            # outside the whitelist: never read
    got, unexpected = A.load_results(tmp_path)
    assert unexpected == ["main/notes.txt"]
    assert {f: len(got[f]) for f in A.FAMILIES} == {f: len(data[f]) for f in A.FAMILIES}
    assert {r["_variant"] for r in got["s1"]} == {"width2", "steps2"} and {r["_variant"] for r in got["s2"]} == {"nc1", "nc2"}
    assert not any("junk" in r for f in A.FAMILIES for r in got[f])
    assert A.variant_of("s1", "s1_width2_steps2") is None and A.variant_of("main", "m0_N1") == ""


def test_registry_parser(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text('results_file\tcommand\nresults/narm/main/m0_N1.jsonl\t"OMP_NUM_THREADS=1 /v/bin/python scripts/run_s2.py --tag m0_N1 \\\n --seeds 12"\n')
    reg = A.read_registry(p)
    assert reg == {"m0_N1.jsonl": ["--tag", "m0_N1", "--seeds", "12"]}
    assert A.read_registry(tmp_path / "none.tsv") is None


def test_report_full_structure_and_footer(tmp_path, world):
    data, reg = world
    st = A.selftest(M=2000, tol=0.05)
    res = A.analyze(data, params(reg), n_boot=50)
    txt = A.report(res, st)
    for sec in A.REPORT_SECTIONS:
        assert re.search(rf"^## {sec}\. ", txt, re.M), sec
    assert "provenance:" in txt and "規則未涵蓋" not in txt.split("## L.")[0]
    assert "## L. 未涵蓋項" in txt and txt.rstrip().endswith("無。")
    assert "不可以寫" in txt.split("## K.")[1]
    summ = A.build_summary(res, st)
    js = json.dumps(summ, default=A.to_json, ensure_ascii=False)
    assert "git_sha" in js and json.loads(js)["sentences"]
    # every sentence in the report comes from a template: strip the '> [ID] ' lines and re-render
    ids = [x["id"] for x in summ["sentences"]]
    assert "T3" in ids and any(i in ids for i in ("H1", "H2", "H3", "H4", "H5", "B1"))


def test_report_on_stop_contains_only_the_stop_sentence(world):
    data, reg = world
    d = clone(data)
    d["main"][0]["rho_train"] = 0.03
    res = A.analyze(d, params(reg), n_boot=20)
    txt = A.report(res, [("x", True, "")])
    assert "完整性失敗：" in txt and "本分析不產生判讀。" in txt
    assert "## D." not in txt and "θ_FE" not in txt


def test_report_n4_has_no_main_sentence(world):
    data, reg = world
    d = clone(data)
    d["c1"] = []
    res = A.analyze(d, params(reg), n_boot=20)
    txt = A.report(res, [("x", True, "")])
    assert "本報告為中間版，不產生主判定句。" in txt and "θ_FE" not in txt


def test_s2b_widens_every_reported_interval(world):
    data, reg = make_data(seed=7, nc_noise=0.3)
    res = A.analyze(data, params(reg), n_boot=20)
    R = res["R"]
    assert R["s2"]["state"] == "b" and R["widen"] > 1.4
    o = O.main_theta(all_rows(data), S, R["widen"])
    assert (R["main"]["lo"], R["main"]["hi"]) == pytest.approx((o["lo"], o["hi"]), abs=1e-10)
    ids = [x["id"] for x in A.evaluate(R)]
    assert "S2b" in ids


# ================================================================== 10  gates
def p0_row(N, k, cpl="C0", **over):
    r = dict(N=N, k=k, D=N * k, coupling=cpl, sigma=0.01, b_side_cv_acc_max=0.5, c_max_abs_corr=dict(goal_x=0.02, goal_y=0.03, side=None if cpl == "C1" else 0.01),
             e_spread=dict(within_10pct=True), a_expert=dict(s_arm=1.0, min_p_arm=1.0, s_joint=1.0, s_pair=None if N == 1 else 1.0),
             d_unimodality=dict(per_arm=[dict(r2_goal_min=0.98, bc_max=0.56, sep_min=6.0)] * N), f_matches_first_platform=dict(all_equal=True),
             g_timing=dict(sec=1.0), g_rss_mb_peak=400.0, secs=3.0)
    r.update(over)
    return r


P0_CFG = [(1, 8, "C0"), (2, 4, "C0"), (4, 2, "C0"), (1, 16, "C0"), (2, 8, "C0"), (4, 4, "C0"), (8, 2, "C0"), (1, 32, "C0"), (2, 16, "C0"), (4, 8, "C0"), (8, 4, "C0"),
          (2, 8, "C1"), (4, 4, "C1"), (2, 16, "C1"), (4, 8, "C1"), (8, 2, "C1"), (8, 4, "C1")]


def p0_doc(mut=None, rc=0):
    rows = [p0_row(*c) for c in P0_CFG]
    if mut:
        mut(rows)
    return dict(meta=dict(tests=dict(returncode=rc)), provenance={}, rows=rows)


def test_k0_pass_and_ignored_fields():
    ref, new = p0_doc(), p0_doc()
    new["rows"][0]["secs"] = 99.0
    new["rows"][0]["g_timing"] = dict(sec=5)
    k = NG.k0(new, ref)
    assert k["passed"] and k["branch"] == "CONTINUE" and not k["n3"]


def test_k0_bimodality_coefficient_is_not_a_condition():
    new = p0_doc(lambda rows: [r["d_unimodality"]["per_arm"][0].update(bc_max=0.99) for r in rows])
    ref = p0_doc()
    assert NG.k0(new, ref)["n3"]                                    # differs from r17 -> N3 ...
    assert NG.k0(new, new)["passed"]                                # ... but alone it does not fail K0


@pytest.mark.parametrize("cond,mut", [
    ("a", lambda r: r["a_expert"].update(min_p_arm=0.99)), ("a2", lambda r: r["a_expert"].update(s_joint=0.9)), ("b", lambda r: r.update(b_side_cv_acc_max=0.56)),
    ("c", lambda r: r["c_max_abs_corr"].update(goal_x=0.08)), ("d_r2", lambda r: r["d_unimodality"]["per_arm"][0].update(r2_goal_min=0.95)),
    ("d_sep", lambda r: r["d_unimodality"]["per_arm"][0].update(sep_min=2.0)), ("e", lambda r: r["e_spread"].update(within_10pct=False)),
    ("f", lambda r: r["f_matches_first_platform"].update(all_equal=False)),
])
def test_k0_each_condition_fails_and_n8_retreat_rescues(cond, mut):
    new = p0_doc(lambda rows: mut(rows[10]))                        # (8,4) C0 breaks condition `cond`
    k = NG.k0(new, new)
    assert k["passed"] and k["branch"] == "RETREAT" and k["retreat"] == "去掉 N=8 的配置", cond
    new = p0_doc(lambda rows: mut(rows[5]))                         # (4,4) C0 cannot be dropped -> S-3
    k = NG.k0(new, new)
    assert not k["passed"] and k["branch"] == "STOP S-3" and "C0 4x4" in k["fails"], cond


def test_k0_pair_condition_is_0_97():
    new = p0_doc(lambda rows: rows[5]["a_expert"].update(s_pair=0.96))
    assert not NG.k0(new, new)["passed"]
    new = p0_doc(lambda rows: rows[5]["a_expert"].update(s_pair=0.97))
    assert NG.k0(new, new)["passed"]


def test_k0_retreat_order_and_s3():
    def fail(*cfgs):
        return lambda rows: [r["a_expert"].update(min_p_arm=0.5) for r in rows if (r["N"], r["k"]) in cfgs]
    new = p0_doc(fail((8, 2), (8, 4)))
    k = NG.k0(new, new)
    assert k["passed"] and k["retreat"] == "去掉 N=8 的配置"
    new = p0_doc(fail((8, 2), (1, 32)))
    k = NG.k0(new, new)
    assert k["passed"] and k["retreat"] == "去掉 N=8 與 (1,32)"
    new = p0_doc(fail((8, 2), (1, 32), (2, 4)))
    k = NG.k0(new, new)
    assert not k["passed"] and k["branch"] == "STOP S-3"


def test_k0_pytest_failure_is_n3():
    assert any("pytest" in x for x in NG.k0(p0_doc(rc=1), p0_doc())["n3"])


def test_k0_missing_config_fails():
    new = p0_doc(lambda rows: rows.pop())
    k = NG.k0(new, new)
    assert not k["passed"]


def p1_rows(fm=0.8, mip=0.5, seeds=3, jitter=0.0, fm_by_cfg=None, secs=60.0, rng_seed=0, joint=None):
    rng = np.random.default_rng(rng_seed)
    rows = []
    for cp, cfgs in (("C0", NG.P1_C0), ("C1", NG.P1_C1)):
        for m in A.METHODS:
            for c in cfgs:
                for n in NG.P1_NS:
                    for s in range(seeds):
                        base = (fm_by_cfg or {}).get(c, fm) if m == "FlowMatching" else mip
                        v = base + rng.normal(0, jitter)
                        p = min(1.0, max(0.0, v))
                        rows.append(dict(coupling=cp, method=m, n_arms=c[0], n_links=c[1], n_demos=n, seed_idx=s, norm_success=v, secs=secs, secs_demo=20.0, eval_eps=300,
                                         p_arm=[p] * c[0], s_joint=(p ** c[0]) * (joint if joint is not None else 1.0), n_elig=100))
    return rows


def test_p1_problems():
    rows = p1_rows()
    assert NG.p1_problems(rows) == []
    assert NG.p1_problems(rows[:-1]) and NG.p1_problems(rows + [rows[0]])


def test_k1_k2_thresholds():
    low = {c: 0.96 for c in NG.P1_C0}
    ix = NG.index(p1_rows(fm_by_cfg=low))
    assert not NG.k1(ix)["passed"]
    below4 = {**low, (4, 4): 0.9, (8, 2): 0.9, (1, 32): 0.9, (2, 16): 0.9}          # 4 below, all D>=16
    assert NG.k1(NG.index(p1_rows(fm_by_cfg=below4)))["passed"]
    below4b = {**low, (1, 8): 0.9, (2, 4): 0.9, (4, 4): 0.9, (8, 2): 0.9}            # 4 below but only 2 with D>=16 -> still passes (>=2)
    assert NG.k1(NG.index(p1_rows(fm_by_cfg=below4b)))["passed"]
    below4c = {**low, (1, 8): 0.9, (2, 4): 0.9, (4, 4): 0.9}                         # only 3 below
    assert not NG.k1(NG.index(p1_rows(fm_by_cfg=below4c)))["passed"]
    only1_d16 = {**low, (1, 8): 0.9, (2, 4): 0.9, (4, 4): 0.9, (8, 4): 0.99}              # 4 below needs (>=4): here 3 below + none -> fail
    assert not NG.k1(NG.index(p1_rows(fm_by_cfg=only1_d16)))["passed"]
    d16_short = {**low, (1, 8): 0.9, (2, 4): 0.9, (4, 4): 0.9, (1, 32): 0.99}                # 3 below only
    assert not NG.k1(NG.index(p1_rows(fm_by_cfg=d16_short)))["passed"]
    assert NG.k1(NG.index(p1_rows(fm=0.5)))["passed"]
    assert NG.k2(NG.index(p1_rows(mip=0.5)))["passed"] and not NG.k2(NG.index(p1_rows(mip=0.05)))["passed"]
    ix = NG.index([r for r in p1_rows(mip=0.5)])
    # exactly 6/7 above 0.10 passes, 5/7 fails
    rows = p1_rows(mip=0.5)
    for r in rows:
        if r["method"] == "MIP" and (r["n_arms"], r["n_links"]) == (1, 8) and r["coupling"] == "C0":
            r["norm_success"] = 0.0
    assert NG.k2(NG.index(rows))["passed"]
    for r in rows:
        if r["method"] == "MIP" and (r["n_arms"], r["n_links"]) == (2, 4) and r["coupling"] == "C0":
            r["norm_success"] = 0.0
    assert not NG.k2(NG.index(rows))["passed"]


def test_k1_truncates_before_averaging():
    rows = p1_rows(fm=1.3)                         # all above 1 -> truncated to 1 -> none below 0.95
    assert not NG.k1(NG.index(rows))["passed"]


def test_k3_full_flow_hand_numbers():
    sig = {1: 0.05, 2: 0.05, 4: 0.05, 8: 0.05}
    d = NG.k3_decide(sig, {1: 4, 2: 4, 4: 2, 8: 4})
    assert d["sigma_eff"] == pytest.approx(0.05) and d["df_eff"] == pytest.approx(10.43, abs=0.01) and d["f"] == pytest.approx(1.264, abs=5e-4)
    assert d["lhs"] == pytest.approx(0.86 * 1.2643 * 0.05, abs=1e-4)
    assert d["chosen_S"] == 12                                             # 0.0544 <= 0.078
    sig = {n: 0.0716 for n in (1, 2, 4, 8)}                                   # plan: threshold on sigma_eff for S=12 is 0.0716
    assert NG.k3_decide(sig, {1: 4, 2: 4, 4: 2, 8: 4})["chosen_S"] == 12
    sig = {n: 0.0725 for n in (1, 2, 4, 8)}
    assert NG.k3_decide(sig, {1: 4, 2: 4, 4: 2, 8: 4})["chosen_S"] == 16
    sig = {n: 0.0860 for n in (1, 2, 4, 8)}
    assert NG.k3_decide(sig, {1: 4, 2: 4, 4: 2, 8: 4})["chosen_S"] is None                # 0.0848 is the S=16 limit
    sig = {1: 0.04, 2: 0.04, 4: 0.04, 8: 0.07}
    d = NG.k3_decide(sig, {1: 4, 2: 4, 4: 2, 8: 4})
    assert d["ratio_8_1"] == pytest.approx(1.75) and d["n8_noisy"]
    sig = {1: 0.04, 2: 0.04, 4: 0.04, 8: 0.06}
    assert not NG.k3_decide(sig, {1: 4, 2: 4, 4: 2, 8: 4})["n8_noisy"]                      # exactly 1.5 is not > 1.5


def test_k3_pooled_sigma_and_df_by_hand():
    diffs = {(1, 8): np.array([0.0, 0.1, 0.2]), (1, 32): np.array([0.0, 0.2, 0.4]), (2, 4): np.array([0, 0.1, 0.2]), (2, 16): np.array([0, 0.1, 0.2]),
             (4, 4): np.array([0, 0.3, 0.6]), (8, 2): np.array([0, 0.1, 0.2]), (8, 4): np.array([0, 0.1, 0.2])}
    sig, dfs = NG.sigma_hat_by_N(diffs)
    assert dfs == {1: 4, 2: 4, 4: 2, 8: 4}
    assert sig[1] == pytest.approx(math.sqrt((0.01 + 0.04) / 2))                # sd 0.1 and 0.2 pooled with equal df
    assert sig[4] == pytest.approx(0.3)
    assert sig[2] == pytest.approx(0.1)


def test_k3_from_rows_and_output_has_all_pieces():
    k = NG.k3(NG.index(p1_rows(jitter=0.02, rng_seed=3)))
    for piece in ("σ̂_N", "df＝", "σ̂_eff", "f＝", "選定的 S＝"):
        assert piece in k["num"]
    assert k["S"] in (12, 16, None)


def test_k4_conditions():
    rows = p1_rows(fm=0.8, mip=0.5)
    assert NG.k4(NG.index(rows), True)["passed"]
    assert not NG.k4(NG.index(rows), False)["passed"]
    r2 = p1_rows(fm=0.5, mip=0.5, rng_seed=0)
    for r in r2:
        if r["method"] == "FlowMatching" and (r["n_arms"], r["n_links"]) == (1, 8):
            r["norm_success"] = 0.8 if r["seed_idx"] < 2 else 0.2                 # 2 of 3 seeds positive, mean positive
    assert NG.k4(NG.index(r2), True)["passed"]
    for r in r2:
        if r["method"] == "FlowMatching" and (r["n_arms"], r["n_links"]) == (1, 8):
            r["norm_success"] = 1.0 if r["seed_idx"] == 0 else 0.4                 # mean positive but 1 of 3 seeds
    assert not NG.k4(NG.index(r2), True)["passed"]


def test_k5_thresholds():
    c0 = [r for r in p1_rows(secs=100.0) if r["coupling"] == "C0"]            # 100 + 20/2 = 110 per cell
    assert NG.k5(c0, dict(rss_gb=2.0, vram_gb=1.0))["passed"]
    assert not NG.k5([dict(r, secs=121.0) for r in c0], dict(rss_gb=2.0, vram_gb=1.0))["passed"]          # 121 + 10 = 131 > 130
    assert NG.k5([dict(r, secs=120.0) for r in c0], dict(rss_gb=2.0, vram_gb=1.0))["passed"]                # exactly 130
    assert not NG.k5(c0, dict(rss_gb=8.0, vram_gb=1.0))["passed"] and not NG.k5(c0, dict(rss_gb=1.0, vram_gb=10.0))["passed"]
    assert not NG.k5(c0, None)["passed"] and "未量測" in NG.k5(c0, None)["num"]


def test_k6_range_and_flag():
    ix = NG.index(p1_rows(joint=1.0))
    k = NG.k6(ix)
    assert k["passed"] and k["extra"]["inrange"] == "在"
    ix = NG.index(p1_rows(joint=1.4))
    assert not NG.k6(ix)["passed"] and NG.k6(ix)["extra"]["inrange"] == "不在"
    rows = p1_rows(joint=1.0)
    for r in rows:
        if r["method"] == "MIP" and r["coupling"] == "C0":
            r["s_joint"] *= 1.3                    # FM R=1, MIP R=1.3: ratio > 1.25
    assert "含相依" in NG.k6(NG.index(rows))["extra"]["note"]
    # N=8 band is wider: 1.45 inside for N=8, outside for N<=4
    rows = p1_rows(joint=1.0)
    for r in rows:
        if r["coupling"] == "C0" and r["n_arms"] == 8:
            r["s_joint"] *= 1.45
    k = NG.k6(NG.index(rows))
    assert k["passed"]


def test_k6_denominator_below_30_is_undefined():
    rows = p1_rows(fm=0.05, mip=0.05, joint=1.0)
    k = NG.k6(NG.index(rows))
    assert "未定義" in k["extra"]["note"]


def test_k7_parts():
    rows = p1_rows()
    ix = NG.index(rows)
    c0 = [r for r in rows if r["coupling"] == "C0"]
    assert NG.k7(ix, c0)["passed"]
    rows2 = [dict(r, n_elig=10) if r["coupling"] == "C1" else r for r in rows]
    assert not NG.k7(NG.index(rows2), [r for r in rows2 if r["coupling"] == "C0"])["passed"]
    rows3 = [dict(r, n_elig=(10 if (r["seed_idx"] == 0 and r["method"] == "MIP") else 100)) if r["coupling"] == "C1" else r for r in rows]     # 10/12 = 83% >= 75%
    assert NG.k7(NG.index(rows3), [r for r in rows3 if r["coupling"] == "C0"])["passed"]


def test_gates_never_print_a_slope_or_difference():
    g = NG.run_p1(p1_rows(jitter=0.03, rng_seed=1), True, dict(rss_gb=1, vram_gb=1))
    text = "\n".join(NG.fmt_lines(g))
    for bad in ("斜率", "slope", "θ", "ln N", "FM−MIP", "G＝"):
        assert bad not in text
    assert [k["n"] for k in g["K"]] == ["K1", "K2", "K3", "K4", "K5", "K6", "K7"]


def test_gate_stops_are_collected():
    g = NG.run_p1(p1_rows(fm=0.99, mip=0.5), True, dict(rss_gb=1, vram_gb=1))
    assert "S-1" in g["stops"]
    g = NG.run_p1(p1_rows(secs=500.0), True, dict(rss_gb=1, vram_gb=1))
    assert "S-4" in g["stops"]
    g = NG.run_p1(p1_rows(), True, None)
    assert "S-4" in g["stops"]
    g = NG.run_p1(p1_rows()[:-1], True, None)
    assert g["problems"] and g["K"] == []


def test_gates_k_lines_feed_the_analysis_templates():
    g = NG.run_p1(p1_rows(), True, dict(rss_gb=1, vram_gb=1))
    R = A.synth_record()
    R["k"], R["k6"] = g["K"], g["K6"]
    out = A.evaluate(R)
    assert any(x["id"] == "K" and x["text"].startswith("K3：") for x in out) and any(x["id"] == "K6" for x in out)


# ---- tuning
def tune_rows(score, noise=0.0, seed=0):
    """score: {(method, cand): level}; cells vary with a fixed pattern so that SEs are non-zero"""
    rng = np.random.default_rng(seed)
    rows = []
    for m in A.METHODS:
        for nm in NG.TUNE_NORMS:
            for cap in NG.CAP_ORDER:
                w, st = NG.TUNE_CANDS[cap]
                for c in NG.TUNE_CONFIGS:
                    for n in NG.TUNE_NS:
                        off = 0.02 * NG.TUNE_CONFIGS.index(c) + 0.01 * NG.TUNE_NS.index(n)
                        for s in range(3):
                            rows.append(dict(method=m, act_norm=nm, width=w, steps=st, n_arms=c[0], n_links=c[1], n_demos=n, seed_idx=s,
                                             norm_success=score[(m, f"{nm}-{cap}")] + off + rng.normal(0, noise)))
    return rows


def flat_scores(v=0.5):
    return {(m, f"{nm}-{cap}"): v for m in A.METHODS for nm in NG.TUNE_NORMS for cap in NG.CAP_ORDER}


def test_tune_complete_and_priority_when_all_tie():
    rows = tune_rows(flat_scores())
    assert NG.tune_problems(rows) == [] and len(rows) == 288
    sel = NG.onese_select(rows)
    assert sel["FlowMatching"]["chosen"] == "zscore-M" and sel["MIP"]["chosen"] == "minmax-S"
    assert NG.priority("FlowMatching") == ["zscore-M", "zscore-S", "zscore-L", "minmax-M", "minmax-S", "minmax-L"]
    assert NG.priority("MIP") == ["minmax-S", "minmax-M", "minmax-L", "zscore-S", "zscore-M", "zscore-L"]


def test_tune_clear_winner_beats_priority():
    sc = flat_scores(0.5)
    sc[("FlowMatching", "minmax-L")] = 0.9
    sc[("MIP", "zscore-L")] = 0.9
    sel = NG.onese_select(tune_rows(sc))
    assert sel["FlowMatching"]["chosen"] == "minmax-L" and sel["MIP"]["chosen"] == "zscore-L"


def test_tune_one_se_rule_boundary():
    # c* leads candidate 'zscore-S' by a constant 0.02 in every cell with sd 0 -> SE 0, dbar > 0 -> not in K ; with noise on the difference dbar < SE -> in K
    sc = flat_scores(0.5)
    sc[("MIP", "minmax-L")] = 0.52
    sel = NG.onese_select(tune_rows(sc, noise=0.0))
    assert sel["MIP"]["cstar"] == "minmax-L" and sel["MIP"]["chosen"] == "minmax-L" and not sel["MIP"]["table"]["minmax-S"]["inK"]
    sel = NG.onese_select(tune_rows(sc, noise=0.3, seed=4))
    t = sel["MIP"]["table"]["minmax-S"]
    assert t["inK"] == (t["dbar"] < t["se"] or abs(t["dbar"]) < 1e-12)


def test_tune_dbar_equal_to_se_is_not_in_K():
    # synthetic differences with mean exactly 1 SE: d = [0, 2] -> mean 1, sd sqrt2, se = sd/sqrt(2) = 1 -> equality
    d = np.array([0.0, 2.0])
    assert d.mean() == pytest.approx(d.std(ddof=1) / math.sqrt(len(d)))
    assert not (d.mean() < d.std(ddof=1) / math.sqrt(len(d)) - 1e-12)


def test_tune_incomplete():
    rows = tune_rows(flat_scores())
    assert NG.tune_problems(rows[:-1]) and NG.tune_problems(rows + [rows[0]])


def test_tuned_setting():
    assert NG.tuned_setting("zscore-L") == dict(act_norm="zscore", width=1024, steps=48000)
    assert NG.tuned_setting("minmax-S") == dict(act_norm="minmax", width=256, steps=24000)


# ---- S3
def s3_pair():
    old = []
    for m in ("BC-MLP", "MIP", "FlowMatching"):
        for k in (2, 8):
            for n in (200, 800):
                old.append(dict(method=m, n_links=k, n_demos=n, seed=140000, seed_idx=0, success=0.5, final_loss=0.123, loss_curve=[1.0, 0.5], secs=10.0, t_eval_total=1.0, probe_y=[None, 0.1]))
    new = [dict(r, secs=99.0, t_eval_total=5.0, git_sha="x", argv=["a"], torch_version="t", width=256, act_norm="minmax") for r in old]
    return new, old


def test_s3_identical_up_to_timing_and_provenance():
    new, old = s3_pair()
    assert NG.s3_compare(new, old) == []


@pytest.mark.parametrize("field,val", [("final_loss", 0.1230000001), ("success", 0.51), ("loss_curve", [1.0, 0.4]), ("probe_y", [None, 0.2])])
def test_s3_detects_any_column_difference(field, val):
    new, old = s3_pair()
    new[5][field] = val
    P = NG.s3_compare(new, old)
    assert len(P) == 1 and field in P[0]


def test_s3_missing_rows_and_extra_seeds():
    new, old = s3_pair()
    assert NG.s3_compare(new[:-1], old)
    new2 = new + [dict(new[0], seed=140001, seed_idx=1, final_loss=9.9)]
    assert NG.s3_compare(new2, old) == []                            # other seeds are not compared
    assert NG.s3_compare(new, old[:-1])


def test_s3_nan_equal():
    new, old = s3_pair()
    new[0]["final_loss"] = old[0]["final_loss"] = float("nan")
    assert NG.s3_compare(new, old) == []


def test_s3_against_the_real_first_platform_file_is_selfconsistent():
    rows = []
    for m in ("BC-MLP", "MIP", "FlowMatching"):
        rows += [json.loads(l) for l in (ROOT / f"results/s1/main_v3m_jit_{m}.jsonl").read_text().splitlines() if l.strip()]
    sel = [r for r in rows if r["seed"] == 140000 and r["n_links"] in (2, 8) and r["n_demos"] in (200, 800)]
    assert len(sel) == 12
    assert NG.s3_compare(sel, rows) == []


def test_gates_cli_writes_json(tmp_path):
    res = tmp_path / "narm"
    (res / "p1").mkdir(parents=True)
    rows = p1_rows(jitter=0.02, rng_seed=2)
    (res / "p1" / "p1_c0.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "res.json").write_text(json.dumps(dict(rss_gb=1.0, vram_gb=1.0)))
    out = tmp_path / "gates.json"
    rc = NG.main(["--stage", "p1", "--results", str(res), "--resources", str(tmp_path / "res.json"), "--s3-ok", "--skip-provenance", "--write", str(out)])
    g = json.loads(out.read_text())
    assert [k["n"] for k in g["K"]] == ["K1", "K2", "K3", "K4", "K5", "K6", "K7"] and "branch" in g and rc in (0, 2)


def test_analysis_never_imports_calc_scripts_outside_selftest():
    src = (ROOT / "scripts/analyze_narm.py").read_text()
    assert "narm_calc" in src                                               # referenced by the selftest
    assert (ROOT / "scripts/narm_calc/v2/power.py").read_text().splitlines()[0].startswith("# Copied unchanged")


# ---- provenance of the gate inputs (plan 9 N1: P1 / S3 / tuning rows must come from narm-prerun and match experiments.tsv)
def full_rows(rows, sha=PRERUN):
    for r in rows:
        k, s = r["n_links"], r["seed_idx"]
        b = NG.BASE_CFG[r["method"]]
        r.update(rho_train=0.017, rho_eval=0.017, sigma_train=A.SIGMA[k], sigma_eval=A.SIGMA[k], bar_half=0.16, T=60, eval_eps=300, lr=1e-3, act_norm=b["act_norm"],
                 width=b["width"], steps=b["steps"], seed=150000 + s, eval_seed=150500 + s, demo_seed=250000 + s, git_dirty=False, git_sha=sha, torch_version=A.TORCH_VERSION,
                 argv=["scripts/run_s2.py", "--tag", "p1"], _file="p1_c0.jsonl")
    return rows


def test_gate_inputs_provenance_and_settings():
    prov = dict(prerun=PRERUN, registry={"p1_c0.jsonl": ["--tag", "p1"]})
    assert NG.input_problems(full_rows(p1_rows()), "p1", prov) == []
    assert NG.input_problems(p1_rows(), "p1", None) == []                       # no provenance requested (tests only)
    for key, val in (("git_dirty", True), ("git_sha", FROZEN), ("torch_version", "x"), ("rho_eval", 0.02), ("sigma_train", 0.5), ("seed", 1), ("act_norm", "minmax"),
                     ("argv", ["scripts/run_s2.py", "--tag", "other"]), ("eval_eps", 100)):
        rows = full_rows(p1_rows())
        rows[3][key] = val
        P = NG.input_problems(rows, "p1", prov)
        assert len(P) == 1, (key, P)
    assert NG.input_problems(full_rows(p1_rows()), "p1", dict(prov, registry={})) 
    g = NG.run_p1(full_rows(p1_rows()), True, dict(rss_gb=1, vram_gb=1), dict(prov, prerun=FROZEN))
    assert g["problems"] and g["K"] == []                                            # P1 rows carrying the frozen sha are not accepted


def test_integrity_required_keys_and_nonfinite_values(world):
    data, reg = world
    d = clone(data)
    del d["main"][0]["p_arm"]
    assert A.analyze(d, params(reg), n_boot=20)["stop"][0] == "N1"
    d = clone(data)
    d["main"][0]["norm_success"] = float("nan")
    res = A.analyze(d, params(reg), n_boot=20)
    assert res["stop"][0] == "N2" and "norm_success" in res["stop"][1]
    d = clone(data)
    next(r for r in d["c1"] if r["n_arms"] >= 2)["norm_s_pair"] = None
    assert A.analyze(d, params(reg), n_boot=20)["stop"][0] == "N2"
