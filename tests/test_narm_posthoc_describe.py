"""Tests for scripts/narm_posthoc_describe.py.  T1-T3 read the real results (skipped when absent) and never print a derived quantity in a
failure message; T4-T5 use synthetic data.  Nothing here writes into results/."""
import hashlib, json, math, random, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_narm as a
import narm_posthoc_describe as d

REAL = ROOT / "results" / "narm"
SHA = "5b1642d" + "0" * 33
T11 = 2.2009851                       # t_{0.975, df=11}
FORBIDDEN = ("顯著", "有方向", "等價", "equivalent", "directional", "undetermined", "significant", "優於", "劣於")


def lab(c):
    return f"{c[0]}x{c[1]}"


def close(x, y, what, tol=1e-9):
    if not (abs(x - y) < tol):
        pytest.fail(f"mismatch: {what}")


# ------------------------------------------------------------------ real data (T1-T3)
@pytest.fixture(scope="module")
def real():
    if not ((REAL / "main").is_dir() and (REAL / "c1").is_dir() and (REAL / "narm_summary.json").exists()):
        pytest.skip("results/narm not available")
    data, unexpected = d.load_slim(REAL)
    fails = d.check_integrity(data, unexpected)
    if fails:
        pytest.fail(f"integrity check of the real data failed ({len(fails)} items)")
    return dict(data=data, out=d.compute(data), L=a.Levels(data), summ=json.loads((REAL / "narm_summary.json").read_text()))


def test_T1_reproduces_registered_levels(real):
    lv, pc = real["summ"]["levels"], real["out"]["per_config"]
    assert set(lv) == set(pc) and len(pc) == 11
    for key in lv:
        close(pc[key]["G"]["mean"], lv[key]["g"], f"G {key}")
        close(pc[key]["auc_fm"]["mean"], lv[key]["auc_fm"], f"auc_fm {key}")
        close(pc[key]["auc_mip"]["mean"], lv[key]["auc_mip"], f"auc_mip {key}")
    mine = {k for k, v in pc.items() if v["ceil"]}
    reg = {lab(f["config"]) for f in real["summ"]["R"]["ceil"]["flagged"]}
    if mine != reg:
        pytest.fail("ceiling flag set differs from R.ceil.flagged")


def test_T2_slope_function_matches_frozen_theta(real):
    Gd = d.g_by_config(real["L"])
    R = real["summ"]["R"]["main"]
    for D in a.BLOCKS:
        cs = [c for c in a.C0_CONFIGS if a.block_of(c) == D]
        close(float(d.slope_series(Gd, cs).mean()), R["blocks"][str(D)]["theta"], f"block theta D={D}")
    close(float(d.slope_series(Gd, a.C0_CONFIGS).mean()), R["theta"], "pooled theta")


def test_T3_delta_c_check_matches_registered(real):
    R = real["summ"]["R"]["c"]
    cp = real["out"]["coupling"]
    close(cp["pair"]["delta_c_check"], R["pair"]["d"], "delta_c pair")
    close(cp["arm"]["delta_c_check"], R["arm"]["d"], "delta_c arm")


# ------------------------------------------------------------------ synthetic data
CFG = {c: i for i, c in enumerate(a.C0_CONFIGS)}
F0 = {c: 0.30 + 0.02 * i for c, i in CFG.items()}          # FM level, constant over n
M0 = {c: 0.10 + 0.01 * i for c, i in CFG.items()}          # MIP level
F0[(1, 8)] = 0.96                                           # ceiling config (FM >= 0.95)
DFM = {(2, 8): 0.05, (4, 4): -0.03, (2, 16): 0.02, (4, 8): 0.04}       # c1 - c0 shifts, arm
DMP = {(2, 8): 0.10, (4, 4): 0.08, (2, 16): 0.12, (4, 8): 0.06}
PAIR0 = 0.05                                                # pair = arm + PAIR0 under independent demos
DPF = {(2, 8): 0.02, (4, 4): 0.01, (2, 16): -0.01, (4, 8): 0.03}       # extra c1 shift for pair
DPM = {(2, 8): 0.15, (4, 4): 0.12, (2, 16): 0.10, (4, 8): 0.11}


def e(s):
    return 0.002 * s


def vals(fam, m, c, s):
    """(norm_success, norm_s_pair) of one row."""
    if m == a.METHODS[0]:
        arm = F0[c] + e(s) * c[0]
        if fam == "c1":
            arm += DFM[c] + 0.001 * s
    else:
        arm = M0[c]
        if fam == "c1":
            arm += DMP[c]
    pair = arm + PAIR0
    if fam == "c1":
        pair += (DPF if m == a.METHODS[0] else DPM)[c]
    return arm, pair


def make_rows(fn=vals):
    out = {"main": [], "c1": []}
    for fam, cfgs in (("main", a.C0_CONFIGS), ("c1", a.C1_CONFIGS)):
        for m in a.METHODS:
            for c in cfgs:
                for n in a.NS:
                    for s in range(12):
                        arm, pair = fn(fam, m, c, s)
                        out[fam].append(dict(method=m, n_arms=c[0], n_links=c[1], n_demos=n, seed_idx=s, norm_success=arm, norm_s_pair=pair,
                                             git_sha=SHA, git_dirty=False))
    return out


def write_rows(root, rows):
    for fam, rs in rows.items():
        p = Path(root) / fam / f"{fam}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rs) + "\n")


def tci(v):
    v = np.asarray(v, float)
    m, se = v.mean(), v.std(ddof=1) / math.sqrt(len(v))
    return m, m - T11 * se, m + T11 * se, se


def check_ci(got, v, what):
    m, lo, hi, se = tci(v)
    for k, x in (("mean", m), ("lo", lo), ("hi", hi), ("se", se)):
        assert got[k] == pytest.approx(x, abs=1e-6), f"{what}.{k}"


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    write_rows(root, make_rows())
    out = d.build(root)
    return root, out


def per_seed_G(c):
    return np.array([F0[c] + e(s) * c[0] - M0[c] for s in range(12)])


def test_T4_integrity_clear_and_g_matches_frozen_g_series(synth):
    root, out = synth
    assert out["integrity_failures"] == []
    data, _ = d.load_slim(root)
    L = a.Levels(data)
    for c in a.C0_CONFIGS:
        np.testing.assert_allclose(d.g_by_config(L)[c], per_seed_G(c), atol=1e-12)
        got = out["per_config"][lab(c)]
        check_ci(got["G"], per_seed_G(c), f"G {c}")
        np.testing.assert_allclose(got["auc_fm"]["mean"], F0[c] + 0.011 * c[0], atol=1e-12)
        np.testing.assert_allclose(got["auc_mip"]["mean"], M0[c], atol=1e-12)


def test_T4_ceil_flag(synth):
    _, out = synth
    flagged = {k for k, v in out["per_config"].items() if v["ceil"]}
    assert flagged == {"1x8"}
    assert out["shape"]["8"]["ceil_note"]["configs"] == ["1x8"]
    assert out["shape"]["16"]["ceil_note"]["configs"] == [] and out["shape"]["32"]["ceil_note"]["configs"] == []
    assert out["shape"]["pooled"]["ceil_note"]["configs"] == ["1x8"]


def test_T4_step_and_slope_by_hand(synth):
    _, out = synth
    steps = {}
    for D in (8, 16, 32):
        c1, c2 = (1, D), (2, D // 2)
        steps[D] = per_seed_G(c2) - per_seed_G(c1)
        sh = out["shape"][str(D)]
        check_ci(sh["step_1to2"], steps[D], f"step D={D}")
        check_ci(sh["step_1to2_fm"], np.array([e(s) * 2 + F0[c2] for s in range(12)]) - np.array([e(s) + F0[c1] for s in range(12)]), f"step fm D={D}")
        check_ci(sh["step_1to2_mip"], np.full(12, M0[c2] - M0[c1]), f"step mip D={D}")
    check_ci(out["shape"]["pooled"]["step_1to2"], np.mean([steps[D] for D in steps], axis=0), "pooled step")
    # two-point block D=8: slope = (G4 - G2) / ln 2
    two = (per_seed_G((4, 2)) - per_seed_G((2, 4))) / math.log(2)
    check_ci(out["shape"]["8"]["slope_ge2"], two, "slope D=8")
    assert out["shape"]["8"]["slope_configs"] == ["2x4", "4x2"]
    # three-point blocks: per-seed OLS slope on ln N
    for D in (16, 32):
        cs = [c for c in a.C0_CONFIGS if c[0] * c[1] == D and c[0] >= 2]
        x = np.log([c[0] for c in cs])
        sl = [np.polyfit(x, [per_seed_G(c)[s] for c in cs], 1)[0] for s in range(12)]
        check_ci(out["shape"][str(D)]["slope_ge2"], sl, f"slope D={D}")
    # pooled: one intercept per D, common slope, over the 8 N>=2 configs
    cs = [c for c in a.C0_CONFIGS if c[0] >= 2]
    xs, blk = np.log([c[0] for c in cs]), np.array([c[0] * c[1] for c in cs])
    xd = xs - np.array([xs[blk == b].mean() for b in blk])
    pooled = []
    for s in range(12):
        y = np.array([per_seed_G(c)[s] for c in cs])
        yd = y - np.array([y[blk == b].mean() for b in blk])
        pooled.append((xd * yd).sum() / (xd ** 2).sum())
    check_ci(out["shape"]["pooled"]["slope_ge2"], pooled, "pooled slope")


def test_T4_coupling_by_hand(synth):
    _, out = synth
    cfgs = a.C1_CONFIGS
    cp = out["coupling"]
    ramp = np.array([0.001 * s for s in range(12)])
    exp = {("arm", "FlowMatching"): np.mean([DFM[c] for c in cfgs]) + ramp,
           ("arm", "MIP"): np.full(12, np.mean([DMP[c] for c in cfgs])),
           ("pair", "FlowMatching"): np.mean([DFM[c] + DPF[c] for c in cfgs]) + ramp,
           ("pair", "MIP"): np.full(12, np.mean([DMP[c] + DPM[c] for c in cfgs]))}
    for (key, m), diff in exp.items():
        check_ci(cp[key][m]["diff"], diff, f"{key} {m} diff")
        mean_c0 = np.mean([(F0[c] + 0.011 * c[0]) if m == "FlowMatching" else M0[c] for c in cfgs]) + (PAIR0 if key == "pair" else 0)
        assert cp[key][m]["auc_c0"]["mean"] == pytest.approx(mean_c0, abs=1e-9)
        assert cp[key][m]["auc_c1"]["mean"] == pytest.approx(mean_c0 + diff.mean(), abs=1e-9)
        for c in cfgs:
            pcd = {"FlowMatching": (DFM if key == "arm" else {k: DFM[k] + DPF[k] for k in cfgs}),
                   "MIP": (DMP if key == "arm" else {k: DMP[k] + DPM[k] for k in cfgs})}[m][c]
            add = 0.001 * 5.5 if m == "FlowMatching" else 0.0
            assert cp[key][m]["per_config"][lab(c)]["diff"]["mean"] == pytest.approx(pcd + add, abs=1e-9)
    assert cp["arm"]["delta_c_check"] == pytest.approx(exp[("arm", "FlowMatching")].mean() - exp[("arm", "MIP")].mean(), abs=1e-9)
    assert cp["pair"]["delta_c_check"] == pytest.approx(exp[("pair", "FlowMatching")].mean() - exp[("pair", "MIP")].mean(), abs=1e-9)
    assert "不是同一把尺" in cp["note_pair"] and cp["pair"]["note_pair"] == cp["note_pair"]


def test_T4_t_interval_constant():
    v = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    c = d.ci4(v)
    se = np.std(v, ddof=1) / math.sqrt(12)
    assert c["mean"] == pytest.approx(5.5) and c["se"] == pytest.approx(se)
    assert c["hi"] - c["mean"] == pytest.approx(T11 * se, abs=1e-6) and c["mean"] - c["lo"] == pytest.approx(T11 * se, abs=1e-6)


def test_ok_path_markdown_and_json(synth, tmp_path):
    root, _ = synth
    out = tmp_path / "o" / "posthoc_describe.md"
    assert d.main(["--results", str(root), "--out", str(out)]) == 0
    md, js = out.read_text(), json.loads(out.with_suffix(".json").read_text())
    assert md.startswith("# narm 事後描述") and "provenance:" in md and "事後描述（post hoc）" in md and "不產生任何類別或判定" in md
    assert "★" in md and "(1,8)★" in md and "不是同一把尺" in md and "不讀成 FM 優勢的變化" in md
    for bad in FORBIDDEN:
        assert bad not in md
    assert js["integrity_failures"] == [] and len(js["per_config"]) == 11 and set(js["shape"]) == {"8", "16", "32", "pooled"}
    assert js["provenance"]["argv"] is not None
    assert set(js["coupling"]) >= {"arm", "pair", "note_pair"}


# ------------------------------------------------------------------ T5 integrity
def mut_drop(rows):
    rows["main"].pop()


def mut_extra_seed(rows):
    r = dict(rows["main"][0])
    r["seed_idx"] = 12
    rows["main"].append(r)


def mut_dup_seed(rows):
    rows["c1"][11]["seed_idx"] = 0


def mut_dirty(rows):
    rows["main"][5]["git_dirty"] = True


def mut_dirty_missing(rows):
    del rows["c1"][3]["git_dirty"]


def mut_sha(rows):
    rows["c1"][7]["git_sha"] = "deadbee" + "0" * 33


def mut_nan(rows):
    rows["main"][9]["norm_success"] = float("nan")


def mut_nan_pair(rows):
    rows["c1"][2]["norm_s_pair"] = float("nan")


def mut_none(rows):
    rows["main"][4]["norm_success"] = None


@pytest.mark.parametrize("mut", [mut_drop, mut_extra_seed, mut_dup_seed, mut_dirty, mut_dirty_missing, mut_sha, mut_nan, mut_nan_pair, mut_none])
def test_T5_integrity_failure_writes_no_table(tmp_path, mut):
    rows = make_rows()
    mut(rows)
    root = tmp_path / "r"
    write_rows(root, rows)
    out = tmp_path / "o.md"
    assert d.main(["--results", str(root), "--out", str(out)]) == 1
    md, js = out.read_text(), json.loads(out.with_suffix(".json").read_text())
    assert md.startswith("完整性失敗：") and "（未印任何表）" in md
    assert "| 配置" not in md and "|---" not in md and "## A" not in md and "## B" not in md and "## C" not in md
    assert js["integrity_failures"] and js["per_config"] is None and js["shape"] is None and js["coupling"] is None


def test_T5_missing_family_fails(tmp_path):
    rows = make_rows()
    rows["c1"] = []
    root = tmp_path / "r"
    write_rows(root, rows)
    assert d.main(["--results", str(root), "--out", str(tmp_path / "o.md")]) == 1


# ------------------------------------------------------------------ T5 extra integrity cases (files, main-side pair, git_dirty)
def run_fail(tmp_path, rows, extra=None):
    root = tmp_path / "r"
    write_rows(root, rows)
    if extra:
        extra(root)
    out = tmp_path / "o.md"
    assert d.main(["--results", str(root), "--out", str(out)]) == 1
    md, js = out.read_text(), json.loads(out.with_suffix(".json").read_text())
    assert md.startswith("完整性失敗：") and "（未印任何表）" in md and "|---" not in md
    assert js["integrity_failures"] and js["per_config"] is None and js["shape"] is None and js["coupling"] is None
    return js


@pytest.mark.parametrize("where, make", [("main", lambda p: (p / "main" / "notes.txt").write_text("x")),
                                         ("c1", lambda p: (p / "c1" / "notes.txt").write_text("x")),
                                         ("c1", lambda p: (p / "c1" / "sub").mkdir())])
def test_T5_extra_file_in_results_dir_fails(tmp_path, where, make):
    js = run_fail(tmp_path, make_rows(), make)
    assert any("未列入清單的檔案" in f and f.split("/")[0].endswith(where) for f in js["integrity_failures"])


def test_T5_main_side_pair_nan_on_matched_config_fails(tmp_path):
    rows = make_rows()
    i = next(i for i, r in enumerate(rows["main"]) if (r["n_arms"], r["n_links"]) == (2, 8))
    rows["main"][i]["norm_s_pair"] = float("nan")
    run_fail(tmp_path, rows)


def test_T5_main_side_pair_not_needed_outside_matched_configs(tmp_path):
    rows = make_rows()
    i = next(i for i, r in enumerate(rows["main"]) if (r["n_arms"], r["n_links"]) == (1, 8))
    rows["main"][i]["norm_s_pair"] = float("nan")
    root = tmp_path / "r"
    write_rows(root, rows)
    assert d.build(root)["integrity_failures"] == []


@pytest.mark.parametrize("bad", [None, "False", "false", True])
def test_T5_git_dirty_must_be_exactly_False(tmp_path, bad):
    rows = make_rows()
    rows["c1"][6]["git_dirty"] = bad
    run_fail(tmp_path, rows)


# ------------------------------------------------------------------ ceiling boundary (>=)
def ceil_rows(v):
    def fn(fam, m, c, s):
        if fam == "main" and c == (1, 8) and m == a.METHODS[0]:
            return v, v
        return vals(fam, m, c, s)
    return make_rows(fn)


def ceil_flag(tmp_path, v):
    root = tmp_path / "r"
    write_rows(root, ceil_rows(v))
    data, _ = d.load_slim(root)
    fm4 = a.level_tables(a.Levels(data), 12)[(1, 8)]["fm4"]
    return d.build(root)["per_config"]["1x8"]["ceil"], fm4


def test_ceil_flag_is_ge_at_exact_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "CEIL", 0.9375)          # dyadic: a constant 0.9375 gives a four-n mean of exactly 0.9375 in floating point
    flag, fm4 = ceil_flag(tmp_path / "eq", 0.9375)
    assert fm4 == 0.9375 and flag is True
    flag, fm4 = ceil_flag(tmp_path / "lo", 0.9375 - 1e-9)
    assert fm4 < 0.9375 and flag is False


def test_ceil_flag_at_registered_threshold_0p95(tmp_path):
    assert d.CEIL == 0.95
    assert ceil_flag(tmp_path / "hi", 0.95 + 1e-9)[0] is True
    assert ceil_flag(tmp_path / "lo", 0.95 - 1e-9)[0] is False


# ------------------------------------------------------------------ random synthetic data vs an independent implementation
def random_rows(seed):
    rng = np.random.default_rng(seed)
    rows = {"main": [], "c1": []}
    for fam, cfgs in (("main", a.C0_CONFIGS), ("c1", a.C1_CONFIGS)):
        for m in a.METHODS:
            for c in cfgs:
                hi = fam == "main" and c == (1, 8) and m == a.METHODS[0]      # one config pushed near the ceiling
                for n in a.NS:
                    for s in range(12):
                        arm, pair = (rng.uniform(0.9, 1.3), rng.uniform(-0.2, 1.3)) if hi else rng.uniform(-0.2, 1.3, 2)
                        rows[fam].append(dict(method=m, n_arms=c[0], n_links=c[1], n_demos=n, seed_idx=s, norm_success=float(arm),
                                              norm_s_pair=float(pair), git_sha=SHA, git_dirty=False))
        random.Random(seed).shuffle(rows[fam])
    return rows


def indep_check(rows, out):
    """everything below uses only numpy lstsq / scipy and the raw rows; no function of the script is called."""
    from scipy import stats
    assert tuple(a.NS) == (50, 200, 800, 3200)
    tcrit = stats.t.ppf(0.975, 11)
    W = np.array([1, 2, 2, 1]) / 6.0                 # trapezoid over ln n (equal log spacing) normalised to [0, 1]
    FM, MIP = a.METHODS
    cnt = [0]

    def arr(fam, m, c, field):
        A = np.full((4, 12), np.nan)
        for r in rows[fam]:
            if r["method"] == m and (r["n_arms"], r["n_links"]) == c:
                A[a.NS.index(r["n_demos"]), r["seed_idx"]] = r[field]
        assert not np.isnan(A).any()
        return A

    def AUC(A):
        return W @ np.clip(A, 0.0, 1.0)

    def cmp(got, v, what, se=True):
        v = np.asarray(v, float)
        m, sd = v.mean(), v.std(ddof=1) / math.sqrt(12)
        exp = dict(mean=m, lo=m - tcrit * sd, hi=m + tcrit * sd)
        if se:
            exp["se"] = sd
        assert set(got) == set(exp), what
        for k, x in exp.items():
            assert abs(got[k] - x) < 1e-10, f"{what}.{k}"
            cnt[0] += 1

    def slope(cfgs, Gd):
        Ds = sorted({c[0] * c[1] for c in cfgs})
        X = np.array([[math.log(c[0])] + [1.0 if c[0] * c[1] == D else 0.0 for D in Ds] for c in cfgs])
        return np.array([np.linalg.lstsq(X, np.array([Gd[c][s] for c in cfgs]), rcond=None)[0][0] for s in range(12)])

    AF = {c: AUC(arr("main", FM, c, "norm_success")) for c in a.C0_CONFIGS}
    AM = {c: AUC(arr("main", MIP, c, "norm_success")) for c in a.C0_CONFIGS}
    G = {c: AF[c] - AM[c] for c in a.C0_CONFIGS}
    for c in a.C0_CONFIGS:
        p = out["per_config"][lab(c)]
        cmp(p["G"], G[c], f"G{c}"); cmp(p["auc_fm"], AF[c], f"AF{c}"); cmp(p["auc_mip"], AM[c], f"AM{c}")
        fm4 = np.mean([np.clip(arr("main", FM, c, "norm_success")[i], 0, 1).mean() for i in range(4)])
        assert p["ceil"] == bool(fm4 >= 0.95), f"ceil{c}"
    assert out["per_config"]["1x8"]["ceil"] is True
    for D in (8, 16, 32):
        sh = out["shape"][str(D)]
        c1_, c2_ = (1, D), (2, D // 2)
        cmp(sh["step_1to2"], G[c2_] - G[c1_], f"step{D}")
        cmp(sh["step_1to2_fm"], AF[c2_] - AF[c1_], f"stepfm{D}")
        cmp(sh["step_1to2_mip"], AM[c2_] - AM[c1_], f"stepmip{D}")
        ge2 = [c for c in a.C0_CONFIGS if c[0] * c[1] == D and c[0] >= 2]
        cmp(sh["slope_ge2"], slope(ge2, G), f"slope{D}")
    cmp(out["shape"]["8"]["slope_ge2"], (G[(4, 2)] - G[(2, 4)]) / math.log(2), "slope8 closed form")
    ge2_all = [c for c in a.C0_CONFIGS if c[0] >= 2]
    assert len(ge2_all) == 8
    cmp(out["shape"]["pooled"]["step_1to2"], np.mean([G[(2, D // 2)] - G[(1, D)] for D in (8, 16, 32)], axis=0), "pooled step")
    cmp(out["shape"]["pooled"]["slope_ge2"], slope(ge2_all, G), "pooled slope")
    for key, field in (("arm", "norm_success"), ("pair", "norm_s_pair")):
        dd = {}
        for m in a.METHODS:
            x0 = {c: AUC(arr("main", m, c, field)) for c in a.C1_CONFIGS}
            x1 = {c: AUC(arr("c1", m, c, field)) for c in a.C1_CONFIGS}
            m0, m1 = np.mean(list(x0.values()), axis=0), np.mean(list(x1.values()), axis=0)
            r = out["coupling"][key][m]
            cmp(r["auc_c0"], m0, f"{key}{m}c0", se=False); cmp(r["auc_c1"], m1, f"{key}{m}c1", se=False); cmp(r["diff"], m1 - m0, f"{key}{m}diff")
            dd[m] = m1 - m0
            for c in a.C1_CONFIGS:
                pc = r["per_config"][lab(c)]
                cmp(pc["auc_c0"], x0[c], f"{key}{m}{c}c0", se=False); cmp(pc["auc_c1"], x1[c], f"{key}{m}{c}c1", se=False)
                cmp(pc["diff"], x1[c] - x0[c], f"{key}{m}{c}diff", se=False)
        assert abs(out["coupling"][key]["delta_c_check"] - float(np.mean(dd[FM] - dd[MIP]))) < 1e-10
        cnt[0] += 1
    return cnt[0]


@pytest.mark.parametrize("seed", [0, 1, 2024])
def test_random_synthetic_matches_independent_implementation(tmp_path, seed):
    rows = random_rows(seed)
    root = tmp_path / "r"
    write_rows(root, rows)
    out = d.build(root)
    assert out["integrity_failures"] == []
    assert indep_check(rows, out) > 200


# ------------------------------------------------------------------ B1 stale outputs removed first; B2 inputs in json
def test_stale_outputs_removed_even_when_reading_raises(tmp_path):
    rows = make_rows()
    root = tmp_path / "r"
    write_rows(root, rows)
    with open(root / "main" / "main.jsonl", "a") as fh:
        fh.write("{bad\n")
    out = tmp_path / "o.md"
    out.write_text("# narm OLD")
    out.with_suffix(".json").write_text("{}")
    with pytest.raises(json.JSONDecodeError):
        d.main(["--results", str(root), "--out", str(out)])
    assert not out.exists() and not out.with_suffix(".json").exists()


def test_inputs_listed_in_json_with_path_rows_sha256(tmp_path):
    rows = make_rows()
    root = tmp_path / "r"
    write_rows(root, rows)
    half = rows["c1"][:100], rows["c1"][100:]                 # split c1 into two files; the plain write_rows file is replaced
    (root / "c1" / "c1.jsonl").unlink()
    for i, part in enumerate(half):
        (root / "c1" / f"part{i}.jsonl").write_text("\n".join(json.dumps(r) for r in part) + "\n\n")
    out = tmp_path / "o.md"
    assert d.main(["--results", str(root), "--out", str(out)]) == 0
    got = json.loads(out.with_suffix(".json").read_text())["inputs"]
    want = [dict(path="main/main.jsonl", rows=1056, sha256=hashlib.sha256((root / "main" / "main.jsonl").read_bytes()).hexdigest()),
            dict(path="c1/part0.jsonl", rows=100, sha256=hashlib.sha256((root / "c1" / "part0.jsonl").read_bytes()).hexdigest()),
            dict(path="c1/part1.jsonl", rows=284, sha256=hashlib.sha256((root / "c1" / "part1.jsonl").read_bytes()).hexdigest())]
    assert got == want
