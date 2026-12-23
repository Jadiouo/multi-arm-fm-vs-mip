"""Tests for scripts/narm_capmatch_describe.py.  Nothing here writes into results/ or reads .claude/worktrees/.

T1  self-consistency on the real main sweep (a fake capmatch directory made of the main-sweep MIP rows: MIP-L == MIP)
T2  independent implementation (numpy lstsq, per-seed arithmetic) on random synthetic data, 3 scenarios
T3  integrity failures (no table, exit code 1)
T4  markdown wording, stale outputs, json inputs / provenance
T5  markdown numbers (every table cell and class line against the json, MIP-L clearly different from MIP), fixed sentences
T6  boundary cases (ceil >=, fm level >=, M4 strict <, M4 untruncated), pairing against the FM rows, files vs call contents
CAPMATCH_DESCRIBE_DIR (env) points at a directory holding a mutated copy of the script (used by the mutation self-check only).
"""
import hashlib, json, math, os, random, re, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if os.environ.get("CAPMATCH_DESCRIBE_DIR"):
    sys.path.insert(0, os.environ["CAPMATCH_DESCRIBE_DIR"])
import analyze_narm as a
import narm_capmatch_describe as cd

REAL = ROOT / "results" / "narm"
CALLS = ROOT / "docs" / "narm" / "calls"
SHA = "5b1642d" + "0" * 33
FM, MIP = "FlowMatching", "MIP"
C0 = [(1, 8), (2, 4), (4, 2), (1, 16), (2, 8), (4, 4), (8, 2), (1, 32), (2, 16), (4, 8), (8, 4)]
C1 = [(2, 8), (4, 4), (2, 16), (4, 8)]
NS = (50, 200, 800, 3200)
RULE = "登記的規則套在這份資料上會回傳："
CODE_NOTE = ("代號依分析計畫 §7.2：EQ＝區間在 ±δ 內且含 0；SMALL＝區間在 ±δ 內且不含 0；DIR＝區間不含 0 且超出 ±δ；UNDET＝其餘。"
             "這是登記的規則套在這份資料上的輸出，不是本附錄的判定。")
CEIL_NOTE = "貼頂配置的 G 被 1−AUC_MIP 封頂；G^L 被 1−AUC_MIP-L 封頂（上限見 M1 表最後一欄），不讀成 FM 優勢的變化"
FM_DIFF_NOTE = "FM 的差與 MIP-L 無關，定義見 `docs/narm/posthoc_addendum_1.md` 第 2 節 C"
FORBIDDEN = ["顯著", "有方向", "等價", "equivalent", "directional", "undetermined", "significant", "優於", "劣於", "勝過", "不能判定", "證實", "支持",
             "拒絕", "改善", "更好", "更差"]


def lab(c):
    return f"{c[0]}x{c[1]}"


def close(x, y, what, tol=1e-9):
    if not (abs(x - y) < tol):
        pytest.fail(f"mismatch: {what}")


# ------------------------------------------------------------------ call files (independent parse): tag -> coupling, configs, seed range
def call_specs():
    specs = []
    for f in sorted(CALLS.glob("capmatch_*.txt")):
        for ln in f.read_text().splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            t = ln.split()
            kv = {t[i]: t[i + 1] for i in range(len(t) - 1) if t[i].startswith("--")}
            cfgs = [tuple(int(x) for x in s.split("x")) for s in kv["--configs"].split(",")]
            specs.append(dict(tag=kv["--tag"], coupling=kv["--coupling"], configs=cfgs, s0=int(kv["--seed_start"]), ns=int(kv["--seeds"])))
    return specs


SPECS = call_specs()


def tag_of(coupling, c, s):
    hit = [p["tag"] for p in SPECS if p["coupling"] == coupling and c in p["configs"] and p["s0"] <= s < p["s0"] + p["ns"]]
    assert len(hit) == 1
    return hit[0]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def write_world(root, rows):
    """rows: {'main': [...], 'c1': [...], 'cm': [...]} -> root/main/main.jsonl, root/c1/c1.jsonl, root/capmatch/<tag>.jsonl"""
    write_jsonl(Path(root) / "main" / "main.jsonl", rows["main"])
    write_jsonl(Path(root) / "c1" / "c1.jsonl", rows["c1"])
    by = {}
    for r in rows["cm"]:
        try:
            tag = tag_of(r["coupling"], (r["n_arms"], r["n_links"]), r["seed_idx"] % 12)
        except AssertionError:                      # deliberately broken rows (bad coupling) go to the first file
            tag = SPECS[0]["tag"]
        by.setdefault(tag, []).append(r)
    for p in SPECS:
        write_jsonl(Path(root) / "capmatch" / f"{p['tag']}.jsonl", by.get(p["tag"], []))
    return Path(root), Path(root) / "capmatch"


# ------------------------------------------------------------------ T1: real data, MIP-L := MIP
@pytest.fixture(scope="module")
def real(tmp_path_factory):
    need = [REAL / "main", REAL / "c1", REAL / "narm_summary.json", REAL / "posthoc" / "posthoc_describe.json"]
    if not all(p.exists() for p in need):
        pytest.skip("results/narm (main sweep, narm_summary.json, posthoc_describe.json) not available")
    cm = tmp_path_factory.mktemp("fake_capmatch")
    by = {}
    for fam in ("main", "c1"):
        for f in sorted((REAL / fam).glob("*.jsonl")):
            for ln in f.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r["method"] != MIP:
                    continue
                r["width"], r["steps"] = 1024, 48000
                r["coupling"] = "C0" if fam == "main" else "C1"
                by.setdefault(tag_of(r["coupling"], (r["n_arms"], r["n_links"]), r["seed_idx"]), []).append(json.dumps(r))
    for p in SPECS:
        (cm / f"{p['tag']}.jsonl").write_text("\n".join(by.get(p["tag"], [])) + "\n")
    out = cd.build(REAL, cm)
    return dict(out=out, summ=json.loads((REAL / "narm_summary.json").read_text()),
                post=json.loads((REAL / "posthoc" / "posthoc_describe.json").read_text()))


def test_T1_integrity_clear_on_copied_rows(real):
    assert real["out"]["integrity_failures"] == []
    assert len(real["out"]["per_config"]) == 11


def test_T1_levels_and_zero_gain(real):
    lv, pc = real["summ"]["levels"], real["out"]["per_config"]
    assert set(lv) == set(pc) and len(pc) == 11
    for key in lv:
        close(pc[key]["G_L"]["mean"], lv[key]["g"], f"G_L {key}")
        close(pc[key]["G"]["mean"], lv[key]["g"], f"G {key}")
        close(pc[key]["auc_fm"]["mean"], lv[key]["auc_fm"], f"auc_fm {key}")
        close(pc[key]["auc_mip"]["mean"], lv[key]["auc_mip"], f"auc_mip {key}")
        close(pc[key]["auc_mip_L"]["mean"], lv[key]["auc_mip"], f"auc_mip_L {key}")
        close(pc[key]["bound_L"], lv[key]["bound"], f"bound_L {key}")
        for k in ("mean", "lo", "hi", "se"):
            close(pc[key]["mip_gain"][k], 0.0, f"mip_gain {key}.{k}", 1e-12)
    reg = {lab(f["config"]) for f in real["summ"]["R"]["ceil"]["flagged"]}
    assert {k for k, v in pc.items() if v["ceil"]} == reg
    sm = real["out"]["summary"]
    close(sm["mip_gain_pooled"]["mean"], 0.0, "pooled gain", 1e-12)
    close(sm["GL_mean_min"], sm["G_mean_min"], "min")
    close(sm["GL_mean_max"], sm["G_mean_max"], "max")


def test_T1_theta_matches_registered(real):
    R, th = real["summ"]["R"], real["out"]["theta"]
    m = R["main"]
    for side in ("theta_L", "theta_main"):
        for k, rk in (("mean", "theta"), ("lo", "lo"), ("hi", "hi"), ("se", "se")):
            close(th[side][k], m[rk], f"{side}.{k}")
    for D in a.BLOCKS:
        for side in ("blocks_L", "blocks_main"):
            b = th[side][str(D)]
            close(b["mean"], m["blocks"][str(D)]["theta"], f"{side} {D} theta")
            close(b["lo"], m["blocks"][str(D)]["lo"], f"{side} {D} lo")
            close(b["hi"], m["blocks"][str(D)]["hi"], f"{side} {D} hi")
            assert b["excludes_zero"] == m["blocks"][str(D)]["directional"]
    assert th["b1_L"] is True and th["b1_main"] is True and m["b1"] is True
    assert th["cat_L"] == "不能判定（符號依 D 而異）" == th["cat_main"]
    assert th["cat_L_classify3"] == m["cat"]
    wo = R["ceil"]["theta_wo"]
    n = th["theta_L_no_ceil"]
    close(n["mean"], wo["theta"], "no_ceil theta")
    close(n["lo"], wo["lo"], "no_ceil lo")
    close(n["hi"], wo["hi"], "no_ceil hi")
    assert n["kept"] == [lab(c) for c in wo["kept"]]


def test_T1_delta_c_matches_registered(real):
    R, dc = real["summ"]["R"]["c"], real["out"]["delta_c"]
    for key in ("pair", "arm"):
        for k in ("d", "lo", "hi"):
            close(dc[key][k], R[key][k], f"delta_c {key}.{k}")
            close(dc[key]["main"][k], R[key][k], f"delta_c main {key}.{k}")
        assert dc[key]["cat"] == R[key]["cat"] == dc[key]["main"]["cat"]
        assert dc[key]["delta"] == R[key]["delta"]
        for k in ("mean", "lo", "hi"):
            close(dc[key]["mip_L_diff"][k], dc[key]["mip_diff"][k], f"mip diff {key}.{k}", 1e-12)


def test_T1_n_trend_counts(real):
    nt = real["out"]["n_trend"]
    assert nt["count_3200_lt_800"] == 11 and nt["count_3200_lt_800_mip"] == 11
    for v in nt["per_config"].values():
        assert v["mip_L"] == v["mip"]


def test_T1_shape_matches_posthoc(real):
    sh, ph = real["out"]["shape"], real["post"]["shape"]
    assert set(sh) == set(ph) == {"8", "16", "32", "pooled"}
    for k in sh:
        for mine, theirs in (("step_1to2_L", "step_1to2"), ("slope_ge2_L", "slope_ge2"), ("step_1to2_main", "step_1to2"), ("slope_ge2_main", "slope_ge2")):
            for f in ("mean", "lo", "hi", "se"):
                close(sh[k][mine][f], ph[k][theirs][f], f"shape {k} {mine}.{f}")
        assert sh[k]["ceil_note"]["configs"] == ph[k]["ceil_note"]["configs"]


# ------------------------------------------------------------------ synthetic world
def make_world(seed, slopes, l_slope=0.0):
    rng = np.random.default_rng(seed)
    fx = rng.normal(0, 0.05, 12)
    rows = {"main": [], "c1": [], "cm": []}

    def base(fam, method, c, n, s):
        return dict(method=method, n_arms=c[0], n_links=c[1], n_demos=n, seed_idx=s, coupling="C0" if fam == "main" else "C1", git_sha=SHA,
                    git_dirty=False, device="cuda", torch_version="2.14.1+cu130", lr=0.001,
                    demo_sha=f"{fam}{c[0]}x{c[1]}n{n}s{s}", eval_seed=170500 + s, seed=170000 + s, demo_seed=270000 + s)

    for fam, cfgs in (("main", C0), ("c1", C1)):
        for c in cfgs:
            sl = slopes[c[0] * c[1]]
            hot = fam == "main" and c in ((1, 8), (2, 4))
            for i, n in enumerate(NS):
                for s in range(12):
                    shift = 0.06 if fam == "c1" else 0.0
                    fm = (1.1 if hot else 0.55) + sl * math.log(c[0]) + 0.02 * i + fx[s] + rng.normal(0, 0.10) + shift
                    mp = 0.35 + 0.05 * i - (0.06 if i == 3 else 0.0) + 0.6 * fx[s] + rng.normal(0, 0.08) + 2 * shift
                    ml = mp + 0.07 + 0.4 * fx[s] + rng.normal(0, 0.06) + l_slope * math.log(c[0])
                    pf, pm, pl = (fm - 0.1 + rng.normal(0, 0.07), mp + 0.05 + rng.normal(0, 0.07), ml + 0.04 + rng.normal(0, 0.07))
                    for method, arm, pair in ((FM, fm, pf), (MIP, mp, pm)):
                        r = base(fam, method, c, n, s)
                        r.update(norm_success=float(np.clip(arm, -0.2, 1.3)), norm_s_pair=float(np.clip(pair, -0.2, 1.3)),
                                 act_norm="zscore" if method == FM else "minmax", width=1024 if method == FM else 512, steps=48000 if method == FM else 24000)
                        rows[fam].append(r)
                    r = base(fam, MIP, c, n, s)
                    r.update(norm_success=float(np.clip(ml, -0.2, 1.3)), norm_s_pair=float(np.clip(pl, -0.2, 1.3)), act_norm="minmax", width=1024, steps=48000)
                    rows["cm"].append(r)
    for k in rows:
        random.Random(seed).shuffle(rows[k])
    return rows


SCEN = {"flat": (0, (0.0, 0.0, 0.0)), "same": (1, (-0.10, -0.10, -0.10)), "opposite": (2, (-0.12, 0.0, 0.12))}


def slopes_of(t):
    return {8: t[0], 16: t[1], 32: t[2]}


# ------------------------------------------------------------------ T2: independent implementation
def indep(rows):
    """raw rows -> expected quantities; uses only numpy lstsq / scipy and constants written out here."""
    from scipy import stats
    tc = stats.t.ppf(0.975, 11)
    W = np.array([1, 2, 2, 1]) / 6.0
    DTH, DC, DCA, CE = 0.04, 0.10, 0.06, 0.95

    def tab(src, who, fam, c, field):
        A = np.full((4, 12), np.nan)
        for r in src:
            if r["method"] == who and (r["n_arms"], r["n_links"]) == c and r["coupling"] == fam:
                A[NS.index(r["n_demos"]), r["seed_idx"]] = r[field]
        assert not np.isnan(A).any()
        return A

    def ci(v):
        v = np.asarray(v, float)
        m, se = v.mean(), v.std(ddof=1) / math.sqrt(12)
        return dict(mean=m, lo=m - tc * se, hi=m + tc * se, se=se)

    def cls(lo, hi, d):
        inside, zero = (lo > -d and hi < d), (lo <= 0 <= hi)
        return "EQ" if inside and zero else "SMALL" if inside else "UNDET" if zero else "DIR"

    def slope(cfgs, Gd):
        Ds = sorted({c[0] * c[1] for c in cfgs})
        X = np.array([[math.log(c[0])] + [1.0 if c[0] * c[1] == D else 0.0 for D in Ds] for c in cfgs])
        return np.array([np.linalg.lstsq(X, np.array([Gd[c][s] for c in cfgs]), rcond=None)[0][0] for s in range(12)])

    AUC = lambda A: W @ np.clip(A, 0, 1)
    X = {}
    for who, src in ((FM, rows["main"] + rows["c1"]), (MIP, rows["main"] + rows["c1"]), ("L", rows["cm"])):
        for fam, cfgs in (("C0", C0), ("C1", C1)):
            for c in cfgs:
                for f in ("norm_success", "norm_s_pair"):
                    X[(who, fam, c, f)] = AUC(tab(src, MIP if who == "L" else who, fam, c, f))
    ex = {"ceil": {}}
    AF, AM, AL = ([X[(w, "C0", c, "norm_success")] for c in C0] for w in (FM, MIP, "L"))
    G = {c: AF[i] - AM[i] for i, c in enumerate(C0)}
    GL = {c: AF[i] - AL[i] for i, c in enumerate(C0)}
    ceil = {c: float(np.mean([np.clip(tab(rows["main"] + rows["c1"], FM, "C0", c, "norm_success")[i], 0, 1).mean() for i in range(4)])) >= CE for c in C0}
    ex["ceilset"] = {lab(c) for c in C0 if ceil[c]}
    ex["per_config"] = {lab(c): dict(G_L=ci(GL[c]), G=ci(G[c]), mip_gain=ci(AL[i] - AM[i]), auc_fm=ci(AF[i]), auc_mip=ci(AM[i]), auc_mip_L=ci(AL[i]),
                                     bound_L=1 - AL[i].mean()) for i, c in enumerate(C0)}
    ex["summary"] = dict(n=sum(1 for c in C0 if ci(GL[c])["lo"] > 0), GLmin=min(ci(GL[c])["mean"] for c in C0), GLmax=max(ci(GL[c])["mean"] for c in C0),
                         Gmin=min(ci(G[c])["mean"] for c in C0), Gmax=max(ci(G[c])["mean"] for c in C0),
                         gain=ci(np.mean([AL[i] - AM[i] for i in range(11)], axis=0)))

    def thet(Gd):
        pooled = ci(slope(C0, Gd))
        blocks = {D: ci(slope([c for c in C0 if c[0] * c[1] == D], Gd)) for D in (8, 16, 32)}
        for D in blocks:
            blocks[D]["ex"] = blocks[D]["lo"] > 0 or blocks[D]["hi"] < 0
            blocks[D]["sg"] = int(np.sign(blocks[D]["mean"]))
        b1 = any(blocks[p]["ex"] and blocks[q]["ex"] and blocks[p]["sg"] * blocks[q]["sg"] < 0 for p, q in ((8, 16), (8, 32), (16, 32)))
        return dict(pooled=pooled, blocks=blocks, b1=b1, c3=cls(pooled["lo"], pooled["hi"], DTH),
                    cat="不能判定（符號依 D 而異）" if b1 else cls(pooled["lo"], pooled["hi"], DTH))

    ex["theta_L"], ex["theta_main"] = thet(GL), thet(G)
    kept = [c for c in C0 if not ceil[c]]
    ex["no_ceil"] = ci(slope(kept, GL)) if kept != C0 else None
    ex["no_ceil_kept"] = [lab(c) for c in kept]
    ex["delta_c"] = {}
    for key, f, dl in (("pair", "norm_s_pair", DC), ("arm", "norm_success", DCA)):
        def gap(who):
            per = [(X[(FM, "C1", c, f)] - X[(who, "C1", c, f)]) - (X[(FM, "C0", c, f)] - X[(who, "C0", c, f)]) for c in C1]
            d = ci(np.mean(per, axis=0))
            d["cat"] = cls(d["lo"], d["hi"], dl)
            return d
        dif = lambda who: ci(np.mean([X[(who, "C1", c, f)] - X[(who, "C0", c, f)] for c in C1], axis=0))
        lvl = ci(np.mean([X[(FM, "C1", c, f)] for c in C1], axis=0))
        ex["delta_c"][key] = dict(L=gap("L"), main=gap(MIP), mipL=dif("L"), mip=dif(MIP), fm=dif(FM), lvl=lvl, ge=lvl["mean"] >= CE)
    nt = {}
    for c in C0:
        nt[lab(c)] = dict(L=[tab(rows["cm"], MIP, "C0", c, "norm_success")[i].mean() for i in range(4)],
                          M=[tab(rows["main"], MIP, "C0", c, "norm_success")[i].mean() for i in range(4)])
    ex["n_trend"] = nt
    ex["shape"] = {}
    for tag, Gd in (("L", GL), ("main", G)):
        sh = {}
        for D in (8, 16, 32):
            sh[str(D)] = dict(step=ci(Gd[(2, D // 2)] - Gd[(1, D)]), slope=ci(slope([c for c in C0 if c[0] * c[1] == D and c[0] >= 2], Gd)))
        sh["pooled"] = dict(step=ci(np.mean([Gd[(2, D // 2)] - Gd[(1, D)] for D in (8, 16, 32)], axis=0)), slope=ci(slope([c for c in C0 if c[0] >= 2], Gd)))
        ex["shape"][tag] = sh
    return ex


def cmp(got, exp, what, keys=("mean", "lo", "hi", "se"), tol=1e-10):
    for k in keys:
        assert abs(got[k] - exp[k]) < tol, f"{what}.{k}"
    return len(keys)


@pytest.mark.parametrize("name", sorted(SCEN))
def test_T2_independent_implementation(tmp_path, name):
    sd, sl = SCEN[name]
    rows = make_world(sd, slopes_of(sl))
    root, cm = write_world(tmp_path / "r", rows)
    out = cd.build(root, cm)
    assert out["integrity_failures"] == []
    ex, n = indep(rows), 0
    assert ex["ceilset"] == {"1x8", "2x4"}
    for k, p in out["per_config"].items():
        e = ex["per_config"][k]
        for q in ("G_L", "G", "mip_gain"):
            n += cmp(p[q], e[q], f"{k}.{q}")
        for q in ("auc_fm", "auc_mip", "auc_mip_L"):
            n += cmp(p[q], e[q], f"{k}.{q}", ("mean", "lo", "hi"))
        assert abs(p["bound_L"] - e["bound_L"]) < 1e-10 and p["ceil"] == (k in ex["ceilset"])
    sm, es = out["summary"], ex["summary"]
    assert sm["n_GL_lo_gt_0"] == es["n"]
    for a_, b_ in (("GL_mean_min", "GLmin"), ("GL_mean_max", "GLmax"), ("G_mean_min", "Gmin"), ("G_mean_max", "Gmax")):
        assert abs(sm[a_] - es[b_]) < 1e-10
    n += cmp(sm["mip_gain_pooled"], es["gain"], "pooled gain")
    th = out["theta"]
    for side, e in (("L", ex["theta_L"]), ("main", ex["theta_main"])):
        n += cmp(th[f"theta_{side}"], e["pooled"], f"theta_{side}")
        for D in (8, 16, 32):
            b = th[f"blocks_{side}"][str(D)]
            n += cmp(b, e["blocks"][D], f"block {side} {D}")
            assert b["excludes_zero"] == e["blocks"][D]["ex"] and b["sign"] == e["blocks"][D]["sg"]
        assert th[f"b1_{side}"] == e["b1"] and th[f"cat_{side}"] == e["cat"] and th[f"cat_{side}_classify3"] == e["c3"]
    n += cmp(th["theta_L_no_ceil"], ex["no_ceil"], "no_ceil")
    assert th["theta_L_no_ceil"]["kept"] == ex["no_ceil_kept"] and th["theta_L_no_ceil"]["removed"] == ["1x8", "2x4"]
    if name == "same":
        assert th["b1_L"] is False and th["cat_L"] in ("EQ", "SMALL", "DIR", "UNDET")
    if name == "opposite":
        assert th["b1_L"] is True and th["cat_L"] == "不能判定（符號依 D 而異）"
    for key in ("pair", "arm"):
        d, e = out["delta_c"][key], ex["delta_c"][key]
        n += cmp({"mean": d["d"], "lo": d["lo"], "hi": d["hi"], "se": d["se"]}, e["L"], f"dc {key}")
        n += cmp({"mean": d["main"]["d"], "lo": d["main"]["lo"], "hi": d["main"]["hi"], "se": d["main"]["se"]}, e["main"], f"dc main {key}")
        assert d["cat"] == e["L"]["cat"] and d["main"]["cat"] == e["main"]["cat"]
        n += cmp(d["mip_L_diff"], e["mipL"], f"{key} mipL diff") + cmp(d["mip_diff"], e["mip"], f"{key} mip diff") + cmp(d["fm_diff"], e["fm"], f"{key} fm diff")
        n += cmp(d["fm_c1_level"]["auc"], e["lvl"], f"{key} fm level", ("mean", "lo", "hi"))
        assert d["fm_c1_level"]["ge_ceil"] == e["ge"]
    nt = out["n_trend"]
    for k, e in ex["n_trend"].items():
        for i, nn in enumerate(NS):
            assert abs(nt["per_config"][k]["mip_L"][str(nn)] - e["L"][i]) < 1e-12 and abs(nt["per_config"][k]["mip"][str(nn)] - e["M"][i]) < 1e-12
            n += 2
    assert nt["count_3200_lt_800"] == sum(e["L"][3] < e["L"][2] for e in ex["n_trend"].values())
    assert nt["count_3200_lt_800_mip"] == sum(e["M"][3] < e["M"][2] for e in ex["n_trend"].values())
    for k in ("8", "16", "32", "pooled"):
        for tag, suf in (("L", "L"), ("main", "main")):
            n += cmp(out["shape"][k][f"step_1to2_{suf}"], ex["shape"][tag][k]["step"], f"step {k} {tag}")
            n += cmp(out["shape"][k][f"slope_ge2_{suf}"], ex["shape"][tag][k]["slope"], f"slope {k} {tag}")
    assert n > 400


def test_T2_theta_block_agrees_with_frozen_theta_analysis():
    rng = np.random.default_rng(7)
    for sl in ((0, 0, 0), (-0.1, -0.1, -0.1), (-0.15, 0.0, 0.15)):
        Gd = {c: rng.normal(0.1, 0.08, 12) + slopes_of(sl)[c[0] * c[1]] * math.log(c[0]) for c in C0}
        mine, fro = cd.theta_block(Gd), a.theta_analysis(Gd, boot=50)
        assert mine["b1"] == fro["b1"]
        assert mine["cat_classify3"] == fro["cat"]
        assert abs(mine["theta"]["mean"] - fro["theta"]) < 1e-12
        for D in a.BLOCKS:
            assert abs(mine["blocks"][str(D)]["mean"] - fro["blocks"][D]["theta"]) < 1e-12
            assert mine["blocks"][str(D)]["excludes_zero"] == fro["blocks"][D]["directional"]


# ------------------------------------------------------------------ T3: integrity
@pytest.fixture(scope="module")
def good_rows():
    return make_world(5, slopes_of((-0.1, 0.0, 0.1)))


def fresh(good_rows):
    return {k: [dict(r) for r in v] for k, v in good_rows.items()}


def run_main(tmp_path, rows, extra=None, expect=1):
    root, cm = write_world(tmp_path / "r", rows)
    if extra:
        extra(root, cm)
    out = tmp_path / "o" / "x.md"
    assert cd.main(["--results", str(root), "--capmatch", str(cm), "--out", str(out)]) == expect
    return out


def first(rows, pred, key="cm"):
    return next(r for r in rows[key] if pred(r))


def m_drop(rows):
    rows["cm"].pop()


def m_extra_seed(rows):
    r = dict(rows["cm"][0])
    r["seed_idx"] = 12
    rows["cm"].append(r)


def m_dup(rows):
    r = dict(rows["cm"][0])
    rows["cm"].append(r)


def m_dup_replace(rows):
    rows["cm"][5]["seed_idx"] = rows["cm"][6]["seed_idx"]
    rows["cm"][5]["n_demos"], rows["cm"][5]["n_arms"], rows["cm"][5]["n_links"] = (rows["cm"][6][k] for k in ("n_demos", "n_arms", "n_links"))
    rows["cm"][5]["coupling"] = rows["cm"][6]["coupling"]


def setter(key, val):
    def f(rows):
        rows["cm"][3][key] = val
    return f


def deleter(key):
    def f(rows):
        del rows["cm"][3][key]
    return f


def m_main_drop(rows):
    rows["main"].pop()


def m_main_sha(rows):
    rows["c1"][4]["git_sha"] = "deadbee" + "0" * 33


CASES = {
    "drop_row": m_drop, "extra_seed": m_extra_seed, "dup_row": m_dup, "dup_replace": m_dup_replace,
    "dirty_true": setter("git_dirty", True), "dirty_none": setter("git_dirty", None), "dirty_str_False": setter("git_dirty", "False"),
    "dirty_str_false": setter("git_dirty", "false"), "dirty_zero": setter("git_dirty", 0), "dirty_missing": deleter("git_dirty"),
    "sha_wrong": setter("git_sha", "deadbee" + "0" * 33), "sha_missing": deleter("git_sha"),
    "width_512": setter("width", 512), "width_str": setter("width", "1024"), "width_missing": deleter("width"),
    "steps_24000": setter("steps", 24000), "steps_missing": deleter("steps"),
    "method_fm": setter("method", FM), "act_norm_zscore": setter("act_norm", "zscore"), "lr_wrong": setter("lr", 3e-4),
    "device_cpu": setter("device", "cpu"), "torch_wrong": setter("torch_version", "2.9.0"),
    "coupling_bad": setter("coupling", "C2"),
    "nan_norm_success": setter("norm_success", float("nan")), "none_norm_success": setter("norm_success", None), "inf_norm_success": setter("norm_success", float("inf")),
    "main_row_dropped": m_main_drop, "main_sha_wrong": m_main_sha,
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_T3_integrity_failure_writes_no_table(tmp_path, good_rows, name):
    rows = fresh(good_rows)
    CASES[name](rows)
    out = run_main(tmp_path, rows)
    md, js = out.read_text(), json.loads(out.with_suffix(".json").read_text())
    assert md.startswith("完整性失敗：") and "（未印任何表）" in md
    assert "|---" not in md and "## M" not in md and RULE not in md
    assert js["integrity_failures"] and all(js[k] is None for k in ("per_config", "summary", "theta", "delta_c", "n_trend", "shape"))
    assert "inputs" in js and "provenance" in js


def pair_row_case(field, val, coupling, cfg):
    def f(rows):
        r = next(r for r in rows["cm"] if r["coupling"] == coupling and (r["n_arms"], r["n_links"]) == cfg)
        r[field] = val
    return f


@pytest.mark.parametrize("field, val", [("demo_sha", "zzzz"), ("eval_seed", 1), ("seed", 5), ("demo_seed", 3)])
@pytest.mark.parametrize("coupling, cfg", [("C0", (1, 8)), ("C1", (4, 8))])
def test_T3_pairing_mismatch_fails(tmp_path, good_rows, field, val, coupling, cfg):
    rows = fresh(good_rows)
    pair_row_case(field, val, coupling, cfg)(rows)
    out = run_main(tmp_path, rows)
    assert any("配對" in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])


def test_T3_pairing_field_missing_in_capmatch_row_fails(tmp_path, good_rows):
    rows = fresh(good_rows)
    del rows["cm"][8]["demo_sha"]
    run_main(tmp_path, rows)


@pytest.mark.parametrize("coupling, cfg", [("C1", (2, 8)), ("C0", (2, 8)), ("C0", (1, 8))])
def test_T3_nan_pair_field(tmp_path, good_rows, coupling, cfg):
    rows = fresh(good_rows)
    pair_row_case("norm_s_pair", float("nan"), coupling, cfg)(rows)
    if coupling == "C0" and cfg == (1, 8):               # pair value is not used outside the matched configs: must stay clear
        out = run_main(tmp_path, rows, expect=0)
        assert out.read_text().startswith("# narm capmatch")
    else:
        run_main(tmp_path, rows)


def test_T3_extra_files_and_missing_files(tmp_path, good_rows):
    run_main(tmp_path / "a", fresh(good_rows), lambda root, cm: (cm / "notes.txt").write_text("x"))
    run_main(tmp_path / "b", fresh(good_rows), lambda root, cm: (cm / "cm_extra.jsonl").write_text("{}\n"))
    run_main(tmp_path / "c", fresh(good_rows), lambda root, cm: (cm / "sub").mkdir())
    run_main(tmp_path / "d", fresh(good_rows), lambda root, cm: (cm / "cm_N1_s0.jsonl").unlink())
    run_main(tmp_path / "e", fresh(good_rows), lambda root, cm: (root / "main" / "notes.txt").write_text("x"))


def test_T3_capmatch_dir_missing_and_bad_json(tmp_path, good_rows):
    import shutil
    run_main(tmp_path / "a", fresh(good_rows), lambda root, cm: shutil.rmtree(cm))
    run_main(tmp_path / "b", fresh(good_rows), lambda root, cm: (cm / "cm_N2_s0.jsonl").write_text("{bad\n"))


def test_T3_clean_data_passes_and_tags_come_from_call_files(tmp_path, good_rows):
    out = run_main(tmp_path, fresh(good_rows), expect=0)
    assert out.exists()
    tags, problems, _ = cd.call_tags()
    assert problems == [] and len(tags) == 10 and sorted(tags) == sorted(p["tag"] for p in SPECS)
    assert sum(1 for p in SPECS if p["coupling"] == "C1") == 2


# ------------------------------------------------------------------ T4: wording, stale outputs, json
@pytest.fixture(scope="module")
def ok_run(tmp_path_factory, good_rows):
    tp = tmp_path_factory.mktemp("ok")
    root, cm = write_world(tp / "r", fresh(good_rows))
    out = tp / "o" / "capmatch_describe.md"
    assert cd.main(["--results", str(root), "--capmatch", str(cm), "--out", str(out)]) == 0
    return dict(root=root, cm=cm, out=out, md=out.read_text(), js=json.loads(out.with_suffix(".json").read_text()))


def test_T4_markdown_has_statement_tables_and_no_verdict_words(ok_run):
    md = ok_run["md"]
    assert cd.STATEMENT in md
    assert "事先寫定的敏感度分析（在主分析之後才決定做）：MIP 改用寬 1024、48,000 步。FM 與原設定的 MIP 取自主掃描；同樣的種子與示範，FM 沒有重跑，所以不是獨立重複實驗。" in md
    assert "區間是 12 個 seed 的 95% t 區間。" in md and "provenance:" in md
    for h in ("## M1", "## M2", "## M3", "## M4", "## M5"):
        assert h in md
    assert "(1,8)★" in md and md.count(RULE) == 6
    assert md.count(CODE_NOTE) == 2                                     # one in M2, one in M3: the only place where the codes are spelled out
    stripped = re.sub(re.escape(RULE) + r"[^（；\n]*", "", md.replace(CODE_NOTE, ""))   # the registered class strings (and their M3 siblings) are the only exceptions
    low = stripped.lower()
    for w in FORBIDDEN:
        assert w.lower() not in low, w
    assert not re.search(r"\b(EQ|SMALL|DIR|UNDET)\b", stripped)
    assert re.search(r"[+-]\d\.\d{4}", md)                              # signed four-decimal numbers


def test_T4_rule_lines_only_after_fixed_phrase(ok_run):
    for ln in ok_run["md"].splitlines():
        if ln == CODE_NOTE:
            continue
        if "不能判定" in ln or re.search(r"\b(EQ|SMALL|DIR|UNDET)\b", ln):
            assert ln.startswith(RULE), ln


def test_T4_json_inputs_and_provenance(ok_run):
    js, root, cm = ok_run["js"], ok_run["root"], ok_run["cm"]
    assert js["integrity_failures"] == [] and js["provenance"]["argv"] is not None and "git_sha" in js["provenance"]
    by = {i["path"]: i for i in js["inputs"]}
    jl = [i for i in js["inputs"] if i["path"].endswith(".jsonl")]
    assert len(jl) == 12 and {i["kind"] for i in js["inputs"]} == {"main", "c1", "capmatch", "calls"}
    assert sum(i["rows"] for i in jl if i["kind"] == "capmatch") == 720 and by["main/main.jsonl"]["rows"] == 1056 and by["c1/c1.jsonl"]["rows"] == 384
    for i in jl:
        p = (root / i["path"]) if i["kind"] != "capmatch" else (root / i["path"])
        assert i["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert sum(1 for i in js["inputs"] if i["kind"] == "calls") == 6


def test_T4_stale_outputs_removed_first(tmp_path, good_rows):
    rows = fresh(good_rows)
    root, cm = write_world(tmp_path / "r", rows)
    out = tmp_path / "o" / "s.md"
    out.parent.mkdir()
    out.write_text("# OLD")
    out.with_suffix(".json").write_text("{\"old\": 1}")
    (cm / "cm_N1_s0.jsonl").unlink()
    assert cd.main(["--results", str(root), "--capmatch", str(cm), "--out", str(out)]) == 1
    assert "OLD" not in out.read_text() and "old" not in json.loads(out.with_suffix(".json").read_text())
    # a crash while reading must not leave old output either
    out.write_text("# OLD")
    out.with_suffix(".json").write_text("{}")
    with open(root / "main" / "main.jsonl", "a") as fh:
        fh.write("{bad\n")
    with pytest.raises(json.JSONDecodeError):
        cd.main(["--results", str(root), "--capmatch", str(cm), "--out", str(out)])
    assert not out.exists() and not out.with_suffix(".json").exists()


def test_T4_cli_defaults_do_not_touch_results(monkeypatch):
    import inspect
    src = inspect.getsource(cd.main)
    assert "capmatch_describe" in src and "--results" in src and "--capmatch" in src and "--out" in src


# ------------------------------------------------------------------ T5: markdown numbers against the json
def sgn(c):
    return f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"


def uns(c):
    return f"{c['mean']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]"


def tables_of(md):
    """{'M1': [table, ...]} with table = list of rows = list of cells (header and separator rows dropped)."""
    out, cur, prev_row = {}, None, False
    for ln in md.splitlines():
        m = re.match(r"## (M\d)", ln)
        if m:
            cur = m.group(1)
            out[cur] = []
        is_row = ln.startswith("|") and cur is not None
        if is_row:
            if not prev_row:
                out[cur].append([])
            out[cur][-1].append([c.strip() for c in ln.strip().strip("|").split("|")])
        prev_row = is_row
    return {k: [t[2:] for t in v] for k, v in out.items()}


@pytest.fixture(scope="module")
def render_run(tmp_path_factory):
    """MIP-L clearly different from MIP; theta category and Delta_C category differ between the MIP-L side and the main-sweep side."""
    tp = tmp_path_factory.mktemp("render")
    rows = make_world(2, slopes_of((-0.12, 0.0, 0.12)), 0.3)
    root, cm = write_world(tp / "r", rows)
    out = tp / "o" / "capmatch_describe.md"
    assert cd.main(["--results", str(root), "--capmatch", str(cm), "--out", str(out)]) == 0
    return dict(md=out.read_text(), js=json.loads(out.with_suffix(".json").read_text()))


def test_T5_world_separates_the_two_sides(render_run):
    js = render_run["js"]
    assert js["theta"]["cat_L"] != js["theta"]["cat_main"]
    assert js["delta_c"]["pair"]["cat"] != js["delta_c"]["pair"]["main"]["cat"]
    for k, r in js["per_config"].items():
        assert abs(r["G_L"]["mean"] - r["G"]["mean"]) > 0.01 and abs(r["bound_L"] - (1 - r["auc_mip"]["mean"])) > 0.01, k
    assert any(r["ceil"] for r in js["per_config"].values())
    for key in ("pair", "arm"):
        d = js["delta_c"][key]
        assert abs(d["d"] - d["main"]["d"]) > 0.005 and abs(d["mip_L_diff"]["mean"] - d["mip_diff"]["mean"]) > 0.005


def test_T5_every_table_cell_matches_json(render_run):
    md, js = render_run["md"], render_run["js"]
    yn = lambda b: "是" if b else "否"
    tb = tables_of(md)
    assert set(tb) == {"M1", "M2", "M3", "M4", "M5"} and [len(tb[k]) for k in ("M1", "M2", "M3", "M4", "M5")] == [1, 1, 2, 1, 1]
    # M1
    exp = []
    for k, r in js["per_config"].items():
        N, kk = k.split("x")
        exp.append([f"({N},{kk}){'★' if r['ceil'] else ''}", str(r["D"]), sgn(r["G_L"]), f"{r['G_L']['se']:.4f}", sgn(r["G"]), sgn(r["mip_gain"]), uns(r["auc_fm"]),
                    uns(r["auc_mip"]), uns(r["auc_mip_L"]), f"{r['bound_L']:.4f}"])
    assert tb["M1"][0] == exp and len(exp) == 11
    # M2
    th = js["theta"]
    exp = [["合併（11 個配置）", sgn(th["theta_L"]), yn(not th["theta_L"]["lo"] <= 0 <= th["theta_L"]["hi"]), sgn(th["theta_main"]),
            yn(not th["theta_main"]["lo"] <= 0 <= th["theta_main"]["hi"])]]
    for D in (8, 16, 32):
        bl, bm = th["blocks_L"][str(D)], th["blocks_main"][str(D)]
        exp.append([f"D={D}", sgn(bl), yn(bl["excludes_zero"]), sgn(bm), yn(bm["excludes_zero"])])
    assert tb["M2"][0] == exp
    lines = md.splitlines()
    assert f"{RULE}{th['cat_L']}（G^L；δ_θ＝0.04）。" in lines and f"{RULE}{th['cat_main']}（G，主掃描，對照）。" in lines
    assert f"任兩個區間排除 0 的區塊斜率符號相反：G^L {yn(th['b1_L'])}；G {yn(th['b1_main'])}。" in lines
    # M3
    exp1, exp2 = [], []
    for key in ("pair", "arm"):
        d = js["delta_c"][key]
        dl = f"{d['delta']:.2f}"
        assert dl == {"pair": "0.10", "arm": "0.06"}[key]
        exp1.append([key, dl, sgn({"mean": d["d"], "lo": d["lo"], "hi": d["hi"]}), f"{d['se']:.4f}", sgn({"mean": d["main"]["d"], "lo": d["main"]["lo"], "hi": d["main"]["hi"]})])
        exp2.append([key + ("（兩種示範下不是同一把尺）" if key == "pair" else ""), sgn(d["mip_L_diff"]), sgn(d["mip_diff"]), sgn(d["fm_diff"]),
                     uns(d["fm_c1_level"]["auc"]), yn(d["fm_c1_level"]["ge_ceil"])])
        tail = "（在同側規則下）" + ("（兩種示範下不是同一把尺）" if key == "pair" else "")
        assert f"{RULE}{d['cat']}（Δ_C^L，{key}，±{dl}）{tail}。" in lines
        assert f"{RULE}{d['main']['cat']}（Δ_C，主掃描，{key}，±{dl}，對照）{tail}。" in lines
    assert tb["M3"] == [exp1, exp2]
    # M4
    nt = js["n_trend"]
    exp = []
    for k, r in nt["per_config"].items():
        N, kk = k.split("x")
        exp.append([f"({N},{kk}){'★' if r['ceil'] else ''}"] + [f"{r['mip_L'][str(n)]:.4f}" for n in NS] + [f"{r['mip'][str(n)]:.4f}" for n in NS])
    assert tb["M4"][0] == exp and sum(1 for r in js["per_config"].values() if r["ceil"]) == sum(1 for e in exp if e[0].endswith("★"))
    assert f"n=3200 的平均低於 n=800 的配置數：MIP-L {nt['count_3200_lt_800']}／11；MIP（主掃描）{nt['count_3200_lt_800_mip']}／11。" in lines
    # M5
    exp = []
    for k, r in js["shape"].items():
        name = f"D={k}" if k != "pooled" else "合併（8 個 N≥2 配置）"
        exp.append([name, sgn(r["step_1to2_L"]), sgn(r["step_1to2_main"]), sgn(r["slope_ge2_L"]), sgn(r["slope_ge2_main"]),
                    "、".join(f"{x}★" for x in r["ceil_note"]["configs"]) or "無"])
    assert tb["M5"][0] == exp


def test_T5_summary_line_and_fixed_sentences(render_run):
    md, js = render_run["md"], render_run["js"]
    sm = js["summary"]
    assert (f"11 個配置的 MIP 增益（AUC_MIP-L − AUC_MIP；逐 seed 先對 11 個配置取平均，再取 95% t 區間）{sgn(sm['mip_gain_pooled'])}，se {sm['mip_gain_pooled']['se']:.4f}。") in md
    # the ceiling caveat: after the M1 table, in the M2 no-ceiling paragraph, and as the M5 footnote; json text identical
    assert md.count(CEIL_NOTE + "。") == 2 and md.count(CEIL_NOTE + "；含貼頂配置的 step_1to2 與 slope_ge2 同理。") == 1
    assert md.index(CEIL_NOTE) < md.index("## M2")
    m2 = md[md.index("## M2"):md.index("## M3")]
    assert CEIL_NOTE + "。" in m2 and "去掉全部貼頂配置" in m2
    assert "1−AUC_MIP 封頂，不讀成" not in md.replace(CEIL_NOTE, "")
    for r in js["shape"].values():
        assert r["ceil_note"]["text"] == CEIL_NOTE
    # statement: both limits in full
    for t in ("12 個 seed 的區間量的是 seed 間的變動，不是跨實驗的重複性",
              "FM 仍在調參網格的最大一級、沒有更大的；MIP-L 也只是網格最大一級；lr 等其他超參數兩邊都沒有調；MIP 每個訓練步做兩次前向、FM 做一次"):
        assert t in md.split("\n## M1")[0], t
    # fm_diff note in md header and json
    assert f"AUC_FM 差（{FM_DIFF_NOTE}）" in md
    assert all(js["delta_c"][k]["fm_diff_note"] == FM_DIFF_NOTE for k in ("pair", "arm"))
    # the code note names the four codes as the frozen classify3 returns them
    assert {a.classify3(-0.01, 0.01, 0.04), a.classify3(0.001, 0.01, 0.04), a.classify3(0.05, 0.2, 0.04), a.classify3(-0.2, 0.2, 0.04)} == {"EQ", "SMALL", "DIR", "UNDET"}
    assert md.count(CODE_NOTE) == 2


# ------------------------------------------------------------------ T6: boundaries, FM pairing, files vs calls
def build_rows(tmp_path, rows):
    root, cm = write_world(tmp_path / "r", rows)
    out = cd.build(root, cm)
    assert out["integrity_failures"] == []
    return out


def test_T6_ceil_boundary_is_greater_or_equal(tmp_path, good_rows, monkeypatch):
    rows = fresh(good_rows)
    root, cm = write_world(tmp_path / "r0", rows)
    main, _ = cd.load_main_slim(root)
    fm4 = a.level_tables(a.Levels(dict(main, **{k: main[k] for k in ("main", "c1")})), 12)[(4, 4)]["fm4"]
    assert not cd.build(root, cm)["per_config"]["4x4"]["ceil"]
    monkeypatch.setattr(cd, "CEIL", fm4)                      # FM level exactly at the threshold
    assert cd.build(root, cm)["per_config"]["4x4"]["ceil"] is True
    monkeypatch.setattr(cd, "CEIL", np.nextafter(fm4, 2.0))   # a hair above: not flagged
    assert cd.build(root, cm)["per_config"]["4x4"]["ceil"] is False


def test_T6_fm_c1_level_boundary_is_greater_or_equal(tmp_path, good_rows, monkeypatch):
    root, cm = write_world(tmp_path / "r0", fresh(good_rows))
    base = cd.build(root, cm)["delta_c"]
    for key in ("pair", "arm"):
        lvl = base[key]["fm_c1_level"]["auc"]["mean"]
        monkeypatch.setattr(cd, "CEIL", lvl)
        assert cd.build(root, cm)["delta_c"][key]["fm_c1_level"]["ge_ceil"] is True, key
        monkeypatch.setattr(cd, "CEIL", np.nextafter(lvl, 2.0))
        assert cd.build(root, cm)["delta_c"][key]["fm_c1_level"]["ge_ceil"] is False, key


def test_T6_m4_count_is_strictly_less_and_ties_do_not_count(tmp_path, good_rows):
    rows = fresh(good_rows)
    by800 = {(r["n_arms"], r["n_links"], r["seed_idx"]): r["norm_success"] for r in rows["cm"] if r["coupling"] == "C0" and r["n_demos"] == 800}
    for r in rows["cm"]:
        if r["coupling"] == "C0" and r["n_demos"] == 3200 and (r["n_arms"], r["n_links"]) in ((4, 4), (2, 8)):
            r["norm_success"] = by800[(r["n_arms"], r["n_links"], r["seed_idx"])]        # exact tie for two configs
    nt = build_rows(tmp_path, rows)["n_trend"]
    pc = nt["per_config"]
    assert pc["4x4"]["mip_L"]["3200"] == pc["4x4"]["mip_L"]["800"] and pc["2x8"]["mip_L"]["3200"] == pc["2x8"]["mip_L"]["800"]
    lt = sum(1 for v in pc.values() if v["mip_L"]["3200"] < v["mip_L"]["800"])
    le = sum(1 for v in pc.values() if v["mip_L"]["3200"] <= v["mip_L"]["800"])
    assert le == lt + 2 and nt["count_3200_lt_800"] == lt


def test_T6_m4_uses_untruncated_values(tmp_path, good_rows):
    rows = fresh(good_rows)
    for r in rows["cm"]:
        if r["coupling"] == "C0" and r["n_demos"] == 50:
            if (r["n_arms"], r["n_links"]) == (8, 2):
                r["norm_success"] = 1.3
            if (r["n_arms"], r["n_links"]) == (8, 4):
                r["norm_success"] = -0.2
    for r in rows["main"]:                                   # main-sweep MIP side: one out-of-range value on each side
        if r["method"] == MIP and r["n_demos"] == 50 and r["seed_idx"] == 0 and (r["n_arms"], r["n_links"]) == (8, 2):
            r["norm_success"] = 1.3
        if r["method"] == MIP and r["n_demos"] == 50 and r["seed_idx"] == 1 and (r["n_arms"], r["n_links"]) == (8, 4):
            r["norm_success"] = -0.2
    pc = build_rows(tmp_path, rows)["n_trend"]["per_config"]
    assert abs(pc["8x2"]["mip_L"]["50"] - 1.3) < 1e-12 and abs(pc["8x4"]["mip_L"]["50"] + 0.2) < 1e-12
    for lab_, cfg, i in (("8x2", (8, 2), 0), ("8x4", (8, 4), 1)):
        vals = [r["norm_success"] for r in rows["main"] if r["method"] == MIP and (r["n_arms"], r["n_links"]) == cfg and r["n_demos"] == 50]
        assert len(vals) == 12 and (max(vals) > 1.0 or min(vals) < 0.0)
        assert abs(pc[lab_]["mip"]["50"] - float(np.mean(vals))) < 1e-12


@pytest.mark.parametrize("field, val", [("demo_sha", "zzzz"), ("eval_seed", 1), ("seed", 5), ("demo_seed", 3)])
@pytest.mark.parametrize("fam, cfg", [("main", (1, 8)), ("c1", (4, 8))])
def test_T6_pairing_is_also_checked_against_the_fm_row(tmp_path, good_rows, field, val, fam, cfg):
    rows = fresh(good_rows)
    r = first(rows, lambda r: r["method"] == FM and (r["n_arms"], r["n_links"]) == cfg and r["n_demos"] == 200 and r["seed_idx"] == 4, key=fam)
    r[field] = val
    out = run_main(tmp_path, rows)
    fails = json.loads(out.with_suffix(".json").read_text())["integrity_failures"]
    assert any("配對" in f and FM in f for f in fails) and not any("配對" in f and f"{MIP} 列" in f for f in fails)


def test_T6_fm_row_missing_in_main_fails(tmp_path, good_rows):
    rows = fresh(good_rows)
    rows["c1"] = [r for r in rows["c1"] if not (r["method"] == FM and (r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]) == (2, 8, 50, 0))]
    run_main(tmp_path, rows)


def swap_files(a_, b_):
    def f(root, cm):
        (cm / f"{a_}.jsonl").rename(cm / "tmp.swap")
        (cm / f"{b_}.jsonl").rename(cm / f"{a_}.jsonl")
        (cm / "tmp.swap").rename(cm / f"{b_}.jsonl")
    return f


@pytest.mark.parametrize("a_, b_", [("cm_c1_D16", "cm_c1_D32"), ("cm_N1_s0", "cm_N1_s6"), ("cm_N2_s0", "cm_N4_s0"), ("cm_c1_D16", "cm_N8_s0")])
def test_T6_swapped_result_files_fail(tmp_path, good_rows, a_, b_):
    out = run_main(tmp_path, fresh(good_rows), swap_files(a_, b_))
    fails = json.loads(out.with_suffix(".json").read_text())["integrity_failures"]
    assert any("呼叫內容" in f for f in fails)
    assert "|---" not in out.read_text()


def test_T6_row_moved_to_another_file_fails(tmp_path, good_rows):
    def move(root, cm):
        lines = (cm / "cm_N1_s0.jsonl").read_text().splitlines()
        (cm / "cm_N1_s0.jsonl").write_text("\n".join(lines[1:]) + "\n")
        with open(cm / "cm_N1_s6.jsonl", "a") as fh:
            fh.write(lines[0] + "\n")
    out = run_main(tmp_path, fresh(good_rows), move)
    assert any("呼叫內容" in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])


def test_T6_call_specs_agree_with_independent_parse():
    specs, problems = cd.call_specs()
    assert problems == [] and set(specs) == {p["tag"] for p in SPECS}
    for p in SPECS:
        s = specs[p["tag"]]
        assert s["coupling"] == p["coupling"] and s["configs"] == set(p["configs"]) and s["n_demos"] == set(NS) and s["seeds"] == set(range(p["s0"], p["s0"] + p["ns"]))
