"""Tests for scripts/narm_epoch_describe.py.  Nothing here writes into results/, reads results/narm/capmatch_epoch or reads .claude/worktrees/.

T1  self-consistency on the real main sweep: the main-sweep MIP rows at n=3200 (C0) are fed in as if they were MIP-E -> G^E, theta^E, blocks, class,
    no-ceiling theta^E are identical (1e-9) to G, theta and the registered numbers in results/narm/narm_summary.json; G^E-G is exactly 0
T2  independent implementation (numpy lstsq, per-seed arithmetic) on random synthetic data, 3 scenarios (MIP-E differs from MIP at n=3200)
T3  integrity: missing / extra / duplicated rows, git_sha, git_dirty, torch_version, width, steps, n_demos, coupling, pairing fields, files -> exit 1, no table
T4  markdown wording, stale outputs, json inputs / provenance
T5  markdown numbers against the json; boundary cases (ceil >=, M1 count strict <, untruncated values)
"""
import hashlib, json, math, random, re, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_narm as a
import narm_epoch_describe as ed

REAL = ROOT / "results" / "narm"
CALLS = ROOT / "docs" / "narm" / "calls"
SHA = "5b1642d" + "0" * 33
FM, MIP = "FlowMatching", "MIP"
C0 = [(1, 8), (2, 4), (4, 2), (1, 16), (2, 8), (4, 4), (8, 2), (1, 32), (2, 16), (4, 8), (8, 4)]
C1 = [(2, 8), (4, 4), (2, 16), (4, 8)]
NS = (50, 200, 800, 3200)
RULE = "登記的規則套在這份資料上會回傳："
FORBIDDEN = ["顯著", "有方向", "等價", "equivalent", "directional", "undetermined", "significant", "優於", "劣於", "勝過", "不能判定", "證實", "支持",
             "拒絕", "改善", "更好", "更差", "因為", "欠擬合", "機制"]


def lab(c):
    return f"{c[0]}x{c[1]}"


def close(x, y, what, tol=1e-9):
    if not (abs(x - y) < tol):
        pytest.fail(f"mismatch: {what}: {x} vs {y}")


# ------------------------------------------------------------------ call files (independent parse): tag -> configs
def call_specs():
    specs = []
    for f in sorted(CALLS.glob("epoch_*.txt")):
        for ln in f.read_text().splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            t = ln.split()
            kv = {t[i]: t[i + 1] for i in range(len(t) - 1) if t[i].startswith("--")}
            specs.append(dict(tag=kv["--tag"], coupling=kv["--coupling"], configs=[tuple(int(x) for x in s.split("x")) for s in kv["--configs"].split(",")],
                              s0=int(kv["--seed_start"]), ns=int(kv["--seeds"]), n_demos=kv["--n_demos"], method_cfg=kv["--method_cfg"], out=kv["--out"]))
    return specs


SPECS = call_specs()


def tag_of(c, s):
    hit = [p["tag"] for p in SPECS if c in p["configs"] and p["s0"] <= s < p["s0"] + p["ns"]]
    assert len(hit) == 1
    return hit[0]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def write_world(root, rows):
    """rows: {'main': [...], 'c1': [...], 'ep': [...]} -> root/main/main.jsonl, root/c1/c1.jsonl, root/capmatch_epoch/<tag>.jsonl"""
    write_jsonl(Path(root) / "main" / "main.jsonl", rows["main"])
    write_jsonl(Path(root) / "c1" / "c1.jsonl", rows["c1"])
    by = {}
    for r in rows["ep"]:
        try:
            tag = tag_of((r["n_arms"], r["n_links"]), r["seed_idx"] % 12)
        except AssertionError:                      # deliberately broken rows go to the first file
            tag = SPECS[0]["tag"]
        by.setdefault(tag, []).append(r)
    for p in SPECS:
        write_jsonl(Path(root) / "capmatch_epoch" / f"{p['tag']}.jsonl", by.get(p["tag"], []))
    return Path(root), Path(root) / "capmatch_epoch"


def test_call_files_match_the_design():
    """the call files: 4 calls, one per N, C0, MIP only, n=3200 only, 12 seeds from 0, MIP-E setting, the epoch out directory; 132 rows in total."""
    assert [p["tag"] for p in SPECS] == ["ep_N1", "ep_N2", "ep_N4", "ep_N8"]
    cfgs = [c for p in SPECS for c in p["configs"]]
    assert sorted(cfgs) == sorted(C0) and len(set(cfgs)) == 11
    for p in SPECS:
        assert p["coupling"] == "C0" and p["n_demos"] == "3200" and p["s0"] == 0 and p["ns"] == 12
        assert p["method_cfg"] == "MIP:act_norm=minmax,width=512,steps=96000" and p["out"] == "results/narm/capmatch_epoch"
    assert sum(len(p["configs"]) * p["ns"] for p in SPECS) == ed.EP_ROWS == 132
    assert 96000 == 24000 * 3200 // 800


# ------------------------------------------------------------------ T1: real data, MIP-E := MIP at n=3200
@pytest.fixture(scope="module")
def real(tmp_path_factory):
    need = [REAL / "main", REAL / "c1", REAL / "narm_summary.json"]
    if not all(p.exists() for p in need):
        pytest.skip("results/narm (main sweep, narm_summary.json) not available")
    ep = tmp_path_factory.mktemp("fake_epoch")
    by = {}
    for f in sorted((REAL / "main").glob("*.jsonl")):
        for ln in f.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["method"] != MIP or r["n_demos"] != 3200:
                continue
            r["width"], r["steps"] = 512, 96000
            by.setdefault(tag_of((r["n_arms"], r["n_links"]), r["seed_idx"]), []).append(json.dumps(r))
    for p in SPECS:
        (ep / f"{p['tag']}.jsonl").write_text("\n".join(by.get(p["tag"], [])) + "\n")
    out = ed.build(REAL, ep)
    return dict(out=out, summ=json.loads((REAL / "narm_summary.json").read_text()))


def test_T1_integrity_clear_on_copied_rows(real):
    assert real["out"]["integrity_failures"] == []
    assert len(real["out"]["per_config"]) == 11


def test_T1_G_E_equals_G_and_registered_levels(real):
    lv, pc = real["summ"]["levels"], real["out"]["per_config"]
    assert set(lv) == set(pc) and len(pc) == 11
    for key in lv:
        for k in ("mean", "lo", "hi", "se"):
            close(pc[key]["G_E"][k], pc[key]["G"][k], f"G_E vs G {key}.{k}")
            close(pc[key]["G_E_minus_G"][k], 0.0, f"G_E - G {key}.{k}", 1e-12)
        close(pc[key]["G_E"]["mean"], lv[key]["g"], f"G_E {key}")
        close(pc[key]["auc_fm"]["mean"], lv[key]["auc_fm"], f"auc_fm {key}")
        close(pc[key]["auc_mip"]["mean"], lv[key]["auc_mip"], f"auc_mip {key}")
        close(pc[key]["auc_mip_E"]["mean"], lv[key]["auc_mip"], f"auc_mip_E {key}")
        close(pc[key]["bound_E"], lv[key]["bound"], f"bound_E {key}")
    reg = {lab(f["config"]) for f in real["summ"]["R"]["ceil"]["flagged"]}
    assert {k for k, v in pc.items() if v["ceil"]} == reg
    sm = real["out"]["summary"]
    close(sm["GE_mean_min"], sm["G_mean_min"], "min")
    close(sm["GE_mean_max"], sm["G_mean_max"], "max")


def test_T1_theta_matches_registered(real):
    R, th = real["summ"]["R"], real["out"]["theta"]
    m = R["main"]
    for side in ("theta_E", "theta_main"):
        for k, rk in (("mean", "theta"), ("lo", "lo"), ("hi", "hi"), ("se", "se")):
            close(th[side][k], m[rk], f"{side}.{k}")
    for D in a.BLOCKS:
        for side in ("blocks_E", "blocks_main"):
            b = th[side][str(D)]
            close(b["mean"], m["blocks"][str(D)]["theta"], f"{side} {D} theta")
            close(b["lo"], m["blocks"][str(D)]["lo"], f"{side} {D} lo")
            close(b["hi"], m["blocks"][str(D)]["hi"], f"{side} {D} hi")
            assert b["excludes_zero"] == m["blocks"][str(D)]["directional"]
    assert th["b1_E"] is True and th["b1_main"] is True and m["b1"] is True
    assert th["cat_E"] == "不能判定（符號依 D 而異）" == th["cat_main"]
    assert th["cat_E_classify3"] == m["cat"]
    wo = R["ceil"]["theta_wo"]
    n = th["theta_E_no_ceil"]
    close(n["mean"], wo["theta"], "no_ceil theta")
    close(n["lo"], wo["lo"], "no_ceil lo")
    close(n["hi"], wo["hi"], "no_ceil hi")
    assert n["kept"] == [lab(c) for c in wo["kept"]]


def test_T1_n_trend_is_the_main_sweep(real):
    nt = real["out"]["n_trend"]
    assert nt["count_3200_lt_800_E"] == 11 and nt["count_3200_lt_800_mip"] == 11 and nt["n_configs"] == 11
    for v in nt["per_config"].values():
        assert v["mip_E_3200"] == v["mip_3200"] and v["lt800_E"] and v["lt800_mip"]
        for k in ("mean", "lo", "hi", "se"):
            close(v["diff_E_3200"][k], 0.0, "diff to itself", 1e-12)


# ------------------------------------------------------------------ synthetic world
def make_world(seed, slopes, e_shift=0.10):
    rng = np.random.default_rng(seed)
    fx = rng.normal(0, 0.05, 12)
    rows = {"main": [], "c1": [], "ep": []}

    def base(fam, method, c, n, s):
        return dict(method=method, n_arms=c[0], n_links=c[1], n_demos=n, seed_idx=s, coupling="C0" if fam == "main" else "C1", git_sha=SHA,
                    git_dirty=False, device="cuda", torch_version="2.14.1+cu130", lr=0.001,
                    eval_eps=300, T=60, bar_half=0.16, rho_train=0.017, rho_eval=0.017, n_chunks=3000 * n // 50,
                    demo_sha=f"{fam}{c[0]}x{c[1]}n{n}s{s}", eval_seed=170500 + s, seed=170000 + s, demo_seed=270000 + s)

    for fam, cfgs in (("main", C0), ("c1", C1)):
        for c in cfgs:
            sl = slopes[c[0] * c[1]]
            hot = fam == "main" and c in ((1, 8), (2, 4))
            for i, n in enumerate(NS):
                for s in range(12):
                    fm = (1.1 if hot else 0.55) + sl * math.log(c[0]) + 0.02 * i + fx[s] + rng.normal(0, 0.10)
                    mp = 0.35 + 0.05 * i - (0.06 if i == 3 else 0.0) + 0.6 * fx[s] + rng.normal(0, 0.08)
                    for method, arm in ((FM, fm), (MIP, mp)):
                        r = base(fam, method, c, n, s)
                        r.update(norm_success=float(np.clip(arm, -0.2, 1.3)), norm_s_pair=float(np.clip(arm - 0.05, -0.2, 1.3)),
                                 act_norm="zscore" if method == FM else "minmax", width=1024 if method == FM else 512, steps=48000 if method == FM else 24000)
                        rows[fam].append(r)
                    if fam == "main" and i == 3:
                        r = base(fam, MIP, c, n, s)
                        ev = mp + e_shift + 0.4 * fx[s] + rng.normal(0, 0.06) + 0.05 * math.log(c[0])
                        r.update(norm_success=float(np.clip(ev, -0.2, 1.3)), act_norm="minmax", width=512, steps=96000)
                        rows["ep"].append(r)
    for k in rows:
        random.Random(seed).shuffle(rows[k])
    return rows


SCEN = {"flat": (0, (0.0, 0.0, 0.0)), "same": (1, (-0.10, -0.10, -0.10)), "opposite": (2, (-0.12, 0.0, 0.12))}


def slopes_of(t):
    return {8: t[0], 16: t[1], 32: t[2]}


# ------------------------------------------------------------------ T2: independent implementation
def indep(rows):
    from scipy import stats
    tc = stats.t.ppf(0.975, 11)
    W = np.array([1, 2, 2, 1]) / 6.0
    DTH, CE = 0.04, 0.95

    def tab(src, who, c, n):
        v = np.full(12, np.nan)
        for r in src:
            if r["method"] == who and (r["n_arms"], r["n_links"]) == c and r["coupling"] == "C0" and r["n_demos"] == n:
                v[r["seed_idx"]] = r["norm_success"]
        assert not np.isnan(v).any()
        return v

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

    ex = {}
    AF, AM, AE, ceil, tr, gp = {}, {}, {}, {}, {}, {}
    for c in C0:
        fm = [tab(rows["main"], FM, c, n) for n in NS]
        mp = [tab(rows["main"], MIP, c, n) for n in NS]
        e3200 = tab(rows["ep"], MIP, c, 3200)
        AF[c] = W @ np.clip(np.array(fm), 0, 1)
        AM[c] = W @ np.clip(np.array(mp), 0, 1)
        AE[c] = W @ np.clip(np.array(mp[:3] + [e3200]), 0, 1)
        ceil[c] = float(np.mean([np.clip(f, 0, 1).mean() for f in fm])) >= CE
        tr[lab(c)] = dict(m800=mp[2], m3200=mp[3], e=e3200)
        f3 = np.clip(fm[3], 0, 1)
        gp[c] = dict(E=f3 - np.clip(e3200, 0, 1), M=f3 - np.clip(mp[3], 0, 1))
    G = {c: AF[c] - AM[c] for c in C0}
    GE = {c: AF[c] - AE[c] for c in C0}
    ex["ceilset"] = {lab(c) for c in C0 if ceil[c]}
    ex["gap"] = {lab(c): dict(E=ci(gp[c]["E"]), M=ci(gp[c]["M"]), d=ci(gp[c]["E"] - gp[c]["M"])) for c in C0}
    ex["gap_avg"] = dict(E=ci(np.mean([gp[c]["E"] for c in C0], axis=0)), M=ci(np.mean([gp[c]["M"] for c in C0], axis=0)),
                         d=ci(np.mean([gp[c]["E"] - gp[c]["M"] for c in C0], axis=0)))
    ex["per_config"] = {lab(c): dict(G_E=ci(GE[c]), G=ci(G[c]), dG=ci(GE[c] - G[c]), auc_fm=ci(AF[c]), auc_mip=ci(AM[c]), auc_E=ci(AE[c]), bound=1 - AE[c].mean())
                        for c in C0}
    ex["summary"] = dict(n=sum(1 for c in C0 if ci(GE[c])["lo"] > 0), min=min(ci(GE[c])["mean"] for c in C0), max=max(ci(GE[c])["mean"] for c in C0),
                         gmin=min(ci(G[c])["mean"] for c in C0), gmax=max(ci(G[c])["mean"] for c in C0))

    def thet(Gd):
        pooled = ci(slope(C0, Gd))
        blocks = {D: ci(slope([c for c in C0 if c[0] * c[1] == D], Gd)) for D in (8, 16, 32)}
        for D in blocks:
            blocks[D]["ex"] = blocks[D]["lo"] > 0 or blocks[D]["hi"] < 0
            blocks[D]["sg"] = int(np.sign(blocks[D]["mean"]))
        b1 = any(blocks[p]["ex"] and blocks[q]["ex"] and blocks[p]["sg"] * blocks[q]["sg"] < 0 for p, q in ((8, 16), (8, 32), (16, 32)))
        return dict(pooled=pooled, blocks=blocks, b1=b1, c3=cls(pooled["lo"], pooled["hi"], DTH),
                    cat="不能判定（符號依 D 而異）" if b1 else cls(pooled["lo"], pooled["hi"], DTH))

    ex["theta_E"], ex["theta_main"] = thet(GE), thet(G)
    kept = [c for c in C0 if not ceil[c]]
    ex["no_ceil"] = ci(slope(kept, GE)) if kept != C0 else None
    ex["no_ceil_kept"] = [lab(c) for c in kept]
    ex["trend"] = {k: dict(m800=v["m800"].mean(), m3200=v["m3200"].mean(), e=v["e"].mean(), d800=ci(v["e"] - v["m800"]), d3200=ci(v["e"] - v["m3200"]))
                   for k, v in tr.items()}
    return ex


def cmp(got, exp, what, keys=("mean", "lo", "hi", "se"), tol=1e-10):
    for k in keys:
        assert abs(got[k] - exp[k]) < tol, f"{what}.{k}"
    return len(keys)


@pytest.mark.parametrize("name", sorted(SCEN))
def test_T2_independent_implementation(tmp_path, name):
    sd, sl = SCEN[name]
    rows = make_world(sd, slopes_of(sl))
    root, ep = write_world(tmp_path / "r", rows)
    out = ed.build(root, ep)
    assert out["integrity_failures"] == []
    ex, n = indep(rows), 0
    assert ex["ceilset"] == {"1x8", "2x4"}
    for k, p in out["per_config"].items():
        e = ex["per_config"][k]
        n += cmp(p["G_E"], e["G_E"], f"{k}.G_E") + cmp(p["G"], e["G"], f"{k}.G") + cmp(p["G_E_minus_G"], e["dG"], f"{k}.dG")
        for q, eq in (("auc_fm", "auc_fm"), ("auc_mip", "auc_mip"), ("auc_mip_E", "auc_E")):
            n += cmp(p[q], e[eq], f"{k}.{q}", ("mean", "lo", "hi"))
        assert abs(p["bound_E"] - e["bound"]) < 1e-10 and p["ceil"] == (k in ex["ceilset"])
        assert abs(p["G_E_minus_G"]["mean"] - (p["G_E"]["mean"] - p["G"]["mean"])) < 1e-12
        g = ex["gap"][k]
        n += cmp(p["gap3200_E"], g["E"], f"{k}.gapE") + cmp(p["gap3200"], g["M"], f"{k}.gapM") + cmp(p["gap3200_change"], g["d"], f"{k}.gapd")
        for q in ("mean", "lo", "hi"):                            # G^E - G is exactly 1/6 of the change of the n=3200 gap (the AUC weight)
            assert abs(p["G_E_minus_G"][q] - p["gap3200_change"][q] / 6.0) < 1e-10
    sm, es = out["summary"], ex["summary"]
    for q, e in (("E", "E"), ("main", "M"), ("change", "d")):
        n += cmp(sm["gap3200_avg"][q], ex["gap_avg"][e], f"gap_avg.{q}")
    assert sm["n_GE_lo_gt_0"] == es["n"]
    for a_, b_ in (("GE_mean_min", "min"), ("GE_mean_max", "max"), ("G_mean_min", "gmin"), ("G_mean_max", "gmax")):
        assert abs(sm[a_] - es[b_]) < 1e-10
    th = out["theta"]
    for side, e in (("E", ex["theta_E"]), ("main", ex["theta_main"])):
        n += cmp(th[f"theta_{side}"], e["pooled"], f"theta_{side}")
        for D in (8, 16, 32):
            b = th[f"blocks_{side}"][str(D)]
            n += cmp(b, e["blocks"][D], f"block {side} {D}")
            assert b["excludes_zero"] == e["blocks"][D]["ex"] and b["sign"] == e["blocks"][D]["sg"]
        assert th[f"b1_{side}"] == e["b1"] and th[f"cat_{side}"] == e["cat"] and th[f"cat_{side}_classify3"] == e["c3"]
    n += cmp(th["theta_E_no_ceil"], ex["no_ceil"], "no_ceil")
    assert th["theta_E_no_ceil"]["kept"] == ex["no_ceil_kept"] and th["theta_E_no_ceil"]["removed"] == ["1x8", "2x4"]
    if name == "opposite":
        assert th["b1_main"] is True and th["cat_main"] == "不能判定（符號依 D 而異）"
    nt = out["n_trend"]
    for k, e in ex["trend"].items():
        v = nt["per_config"][k]
        assert abs(v["mip_800"] - e["m800"]) < 1e-12 and abs(v["mip_3200"] - e["m3200"]) < 1e-12 and abs(v["mip_E_3200"] - e["e"]) < 1e-12
        n += cmp(v["diff_E_800"], e["d800"], f"{k}.d800") + cmp(v["diff_E_3200"], e["d3200"], f"{k}.d3200")
        assert v["lt800_E"] == bool(e["e"] < e["m800"]) and v["lt800_mip"] == bool(e["m3200"] < e["m800"])
    assert nt["count_3200_lt_800_E"] == sum(e["e"] < e["m800"] for e in ex["trend"].values())
    assert nt["count_3200_lt_800_mip"] == sum(e["m3200"] < e["m800"] for e in ex["trend"].values())
    assert n > 300
    # MIP-E really enters: with a +0.10 shift at n=3200, G^E differs from G in every config
    assert all(abs(p["G_E_minus_G"]["mean"]) > 1e-3 for p in out["per_config"].values())


def test_T2_theta_block_agrees_with_frozen_theta_analysis():
    rng = np.random.default_rng(7)
    for sl in ((0, 0, 0), (-0.1, -0.1, -0.1), (-0.15, 0.0, 0.15)):
        Gd = {c: rng.normal(0.1, 0.08, 12) + slopes_of(sl)[c[0] * c[1]] * math.log(c[0]) for c in C0}
        mine, fro = ed.theta_block(Gd), a.theta_analysis(Gd, boot=50)
        assert mine["b1"] == fro["b1"] and mine["cat_classify3"] == fro["cat"]
        assert abs(mine["theta"]["mean"] - fro["theta"]) < 1e-12


# ------------------------------------------------------------------ T3: integrity
@pytest.fixture(scope="module")
def good_rows():
    return make_world(5, slopes_of((-0.1, 0.0, 0.1)))


def fresh(good_rows):
    return {k: [dict(r) for r in v] for k, v in good_rows.items()}


def run_main(tmp_path, rows, extra=None, expect=1):
    root, ep = write_world(tmp_path / "r", rows)
    if extra:
        extra(root, ep)
    out = tmp_path / "o" / "x.md"
    assert ed.main(["--results", str(root), "--epoch", str(ep), "--out", str(out)]) == expect
    return out


def m_drop(rows):
    rows["ep"].pop()


def m_extra_seed(rows):
    r = dict(rows["ep"][0])
    r["seed_idx"] = 12
    rows["ep"].append(r)


def m_dup(rows):
    rows["ep"].append(dict(rows["ep"][0]))


def m_dup_replace(rows):
    rows["ep"][5]["seed_idx"] = rows["ep"][6]["seed_idx"]
    rows["ep"][5]["n_arms"], rows["ep"][5]["n_links"] = rows["ep"][6]["n_arms"], rows["ep"][6]["n_links"]


def m_main_drop(rows):
    rows["main"].pop()


def m_main_sha(rows):
    rows["c1"][4]["git_sha"] = "deadbee" + "0" * 33


def setter(key, val):
    def f(rows):
        rows["ep"][3][key] = val
    return f


def deleter(key):
    def f(rows):
        del rows["ep"][3][key]
    return f


CASES = {
    "drop_row": m_drop, "extra_seed": m_extra_seed, "dup_row": m_dup, "dup_replace": m_dup_replace,
    "dirty_true": setter("git_dirty", True), "dirty_none": setter("git_dirty", None), "dirty_str_False": setter("git_dirty", "False"),
    "dirty_zero": setter("git_dirty", 0), "dirty_missing": deleter("git_dirty"),
    "sha_wrong": setter("git_sha", "deadbee" + "0" * 33), "sha_missing": deleter("git_sha"),
    "width_1024": setter("width", 1024), "width_str": setter("width", "512"), "width_missing": deleter("width"),
    "steps_24000": setter("steps", 24000), "steps_48000": setter("steps", 48000), "steps_missing": deleter("steps"),
    "n_demos_800": setter("n_demos", 800), "coupling_c1": setter("coupling", "C1"), "coupling_bad": setter("coupling", "C2"),
    "method_fm": setter("method", FM), "act_norm_zscore": setter("act_norm", "zscore"), "lr_wrong": setter("lr", 3e-4),
    "device_cpu": setter("device", "cpu"), "torch_wrong": setter("torch_version", "2.9.0"), "torch_missing": deleter("torch_version"),
    "nan_norm_success": setter("norm_success", float("nan")), "none_norm_success": setter("norm_success", None), "inf_norm_success": setter("norm_success", float("inf")),
    "demo_sha": setter("demo_sha", "zzzz"), "eval_seed": setter("eval_seed", 1), "seed": setter("seed", 5), "demo_seed": setter("demo_seed", 3),
    "demo_sha_missing": deleter("demo_sha"),
    "eval_eps_wrong": setter("eval_eps", 100), "T_wrong": setter("T", 30), "bar_half_wrong": setter("bar_half", 0.2), "rho_train_wrong": setter("rho_train", 0.0),
    "rho_eval_wrong": setter("rho_eval", 0.034), "n_chunks_wrong": setter("n_chunks", 48000), "n_chunks_missing": deleter("n_chunks"),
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
    assert js["integrity_failures"] and all(js[k] is None for k in ("per_config", "summary", "theta", "n_trend"))
    assert "inputs" in js and "provenance" in js


def test_T3_missing_row_names_the_cell(tmp_path, good_rows):
    rows = fresh(good_rows)
    rows["ep"].pop()
    out = run_main(tmp_path, rows)
    js = json.loads(out.with_suffix(".json").read_text())
    txt = "；".join(js["integrity_failures"])
    assert "列數 131 不等於 132" in txt and "缺 (配置, n=3200, seed) 格 1 個" in txt


def test_T3_pairing_is_also_checked_against_the_fm_row(tmp_path, good_rows):
    rows = fresh(good_rows)
    r = next(r for r in rows["main"] if r["method"] == FM and r["n_demos"] == 3200 and (r["n_arms"], r["n_links"]) == (4, 8) and r["seed_idx"] == 3)
    r["demo_sha"] = "other"
    out = run_main(tmp_path, rows)
    assert any("配對" in f and FM in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])


def test_T3_extra_files_and_missing_files(tmp_path, good_rows):
    out = run_main(tmp_path, fresh(good_rows), extra=lambda root, ep: (ep / "ep_X.jsonl").write_text("{}\n"))
    assert any("白名單" in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])
    out = run_main(tmp_path / "b", fresh(good_rows), extra=lambda root, ep: (ep / "ep_N4.jsonl").unlink())
    assert any("缺檔 ep_N4.jsonl" in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])


def test_T3_epoch_dir_missing_and_bad_json(tmp_path, good_rows):
    import shutil
    out = run_main(tmp_path, fresh(good_rows), extra=lambda root, ep: shutil.rmtree(ep))
    assert any("目錄不存在" in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])
    out = run_main(tmp_path / "b", fresh(good_rows), extra=lambda root, ep: (ep / "ep_N1.jsonl").open("a").write("{bad\n"))
    assert any("不是有效的 JSON" in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])


def test_T3_swapped_files_and_moved_row_fail(tmp_path, good_rows):
    def swap(root, ep):
        x, y = (ep / "ep_N1.jsonl").read_text(), (ep / "ep_N8.jsonl").read_text()
        (ep / "ep_N1.jsonl").write_text(y)
        (ep / "ep_N8.jsonl").write_text(x)
    out = run_main(tmp_path, fresh(good_rows), extra=swap)
    assert any("呼叫內容" in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])

    def move(root, ep):
        ln = (ep / "ep_N1.jsonl").read_text().splitlines()
        (ep / "ep_N1.jsonl").write_text("\n".join(ln[1:]) + "\n")
        with open(ep / "ep_N2.jsonl", "a") as fh:
            fh.write(ln[0] + "\n")
    out = run_main(tmp_path / "b", fresh(good_rows), extra=move)
    assert any("呼叫內容" in f for f in json.loads(out.with_suffix(".json").read_text())["integrity_failures"])


def test_T3_clean_data_passes_and_tags_come_from_call_files(tmp_path, good_rows):
    run_main(tmp_path, fresh(good_rows), expect=0)
    specs, tags, P, files = ed.call_specs()
    assert P == [] and tags == ["ep_N1", "ep_N2", "ep_N4", "ep_N8"] and len(files) == 4 and set(specs) == set(tags)


# ------------------------------------------------------------------ T4: wording, outputs
@pytest.fixture(scope="module")
def ok_run(tmp_path_factory, good_rows):
    tp = tmp_path_factory.mktemp("ok")
    root, ep = write_world(tp / "r", fresh(good_rows))
    out = tp / "o" / "epoch_describe.md"
    assert ed.main(["--results", str(root), "--epoch", str(ep), "--out", str(out)]) == 0
    return dict(root=root, ep=ep, out=out, md=out.read_text(), js=json.loads(out.with_suffix(".json").read_text()))


def test_T4_markdown_has_statement_tables_and_no_verdict_words(ok_run):
    md = ok_run["md"]
    assert ed.STATEMENT in md and "同樣的種子與示範，FM 沒有重跑" in md and "只改 MIP 在 n＝3200 的一個點" in md
    assert "區間是 12 個 seed 的 95% t 區間" in md and "provenance:" in md
    # the statement is imported from the script, so its content is pinned here by literal phrases (limitations 1-3, lr schedule / EMA, naming)
    for ph in ("不是獨立重複實驗", "不是每個 n 都固定 epoch", "也不是兩邊都調到最佳", "n＝3200 的點用了 4 倍的訓練步數", "同側示範（C1）沒有重跑",
               "不是跨實驗的重複性", "學習率餘弦排程隨總步數整段拉長（不是接續訓練）", "批次大小與 EMA 衰減不隨步數縮放",
               "n＝3200 的 MIP 以與 n＝800 相同的 epoch 數重訓，只改這一個點", "在主分析與附錄 3 的結果之後才決定做"):
        assert ph in md, ph
    assert md.count(ed.CEIL_NOTE) == 2 and "不讀成 FM 優勢的變化" in ed.CEIL_NOTE and md.count("不讀成 FM 優勢的變化") == 3     # CEIL_NOTE twice + the M2b note
    assert md.count("貼頂配置的 G 被 1−AUC_MIP 封頂；G^E 被 1−AUC_MIP^E 封頂（上限見 M2 表最後一欄），不讀成 FM 優勢的變化") == 2   # the addendum's ceiling clause, literally
    assert "## M2b" in md and "恰為該點差距變化的 1/6" in md
    for h in ("## M1", "## M2"):
        assert h in md
    assert "M3" not in md and "M4" not in md and "M5" not in md          # no quantity beyond the addendum's list
    assert "(1,8)★" in md and md.count(RULE) == 2
    assert md.count(ed.CODE_NOTE) == 1
    stripped = re.sub(re.escape(RULE) + r"[^（；\n]*", "", md.replace(ed.CODE_NOTE, ""))
    low = stripped.lower()
    for w in FORBIDDEN:
        assert w.lower() not in low, w
    assert not re.search(r"\b(EQ|SMALL|DIR|UNDET)\b", stripped)


def test_T4_rule_lines_only_after_fixed_phrase(ok_run):
    for ln in ok_run["md"].splitlines():
        if ln == ed.CODE_NOTE:
            continue
        if "不能判定" in ln or re.search(r"\b(EQ|SMALL|DIR|UNDET)\b", ln):
            assert ln.startswith(RULE), ln


def test_T4_json_inputs_and_provenance(ok_run):
    js, root = ok_run["js"], ok_run["root"]
    assert js["integrity_failures"] == [] and js["provenance"]["argv"] is not None and "git_sha" in js["provenance"]
    by = {i["path"]: i for i in js["inputs"]}
    jl = [i for i in js["inputs"] if i["path"].endswith(".jsonl")]
    assert len(jl) == 6 and {i["kind"] for i in js["inputs"]} == {"main", "c1", "epoch", "calls"}
    assert sum(i["rows"] for i in jl if i["kind"] == "epoch") == 132 and by["main/main.jsonl"]["rows"] == 1056 and by["c1/c1.jsonl"]["rows"] == 384
    for i in jl:
        assert i["sha256"] == hashlib.sha256((root / i["path"]).read_bytes()).hexdigest()
    assert sum(1 for i in js["inputs"] if i["kind"] == "calls") == 4


def test_T4_stale_outputs_removed_first(tmp_path, good_rows):
    root, ep = write_world(tmp_path / "r", fresh(good_rows))
    out = tmp_path / "o" / "s.md"
    out.parent.mkdir()
    out.write_text("# OLD")
    out.with_suffix(".json").write_text("{\"old\": 1}")
    (ep / "ep_N1.jsonl").unlink()
    assert ed.main(["--results", str(root), "--epoch", str(ep), "--out", str(out)]) == 1
    assert "OLD" not in out.read_text() and "old" not in json.loads(out.with_suffix(".json").read_text())
    out.write_text("# OLD")
    out.with_suffix(".json").write_text("{}")
    with open(root / "main" / "main.jsonl", "a") as fh:
        fh.write("{bad\n")
    with pytest.raises(json.JSONDecodeError):
        ed.main(["--results", str(root), "--epoch", str(ep), "--out", str(out)])
    assert not out.exists() and not out.with_suffix(".json").exists()


def test_T4_cli_defaults_point_at_the_designed_directories():
    import inspect
    src = inspect.getsource(ed.main)
    assert "capmatch_epoch" in src and "epoch_describe" in src and "--results" in src and "--epoch" in src and "--out" in src


# ------------------------------------------------------------------ T5: numbers in the markdown against the json; boundary cases
def tables_of(md):
    out, cur = {}, None
    for ln in md.splitlines():
        if ln.startswith("## "):
            cur = ln[3:].split()[0]
            out.setdefault(cur, [])
        elif cur and ln.startswith("| ") and "---" not in ln:
            out[cur].append([c.strip() for c in ln.strip().strip("|").split("|")])
    return out


def test_T5_every_table_cell_matches_json(ok_run):
    md, js = ok_run["md"], ok_run["js"]
    T = tables_of(md)
    fmt = lambda c: f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"
    fm3 = lambda c: f"{c['mean']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]"
    m1 = [r for r in T["M1"][1:]]
    assert len(m1) == 11
    for r in m1:
        k = re.match(r"\((\d+),(\d+)\)", r[0])
        v = js["n_trend"]["per_config"][f"{k.group(1)}x{k.group(2)}"]
        assert r[1:4] == [f"{v['mip_800']:.4f}", f"{v['mip_3200']:.4f}", f"{v['mip_E_3200']:.4f}"]
        assert r[4] == fmt(v["diff_E_800"]) and r[5] == fmt(v["diff_E_3200"])
        assert r[6] == ("是" if v["lt800_E"] else "否") and r[7] == ("是" if v["lt800_mip"] else "否")
        assert ("★" in r[0]) == v["ceil"]
    m2 = [r for r in T["M2"] if re.match(r"\(\d+,\d+\)", r[0])]
    assert len(m2) == 11
    for r in m2:
        k = re.match(r"\((\d+),(\d+)\)", r[0])
        v = js["per_config"][f"{k.group(1)}x{k.group(2)}"]
        assert r[2] == fmt(v["G_E"]) and r[3] == f"{v['G_E']['se']:.4f}" and r[4] == fmt(v["G"]) and r[5] == fmt(v["G_E_minus_G"])
        assert r[6] == fm3(v["auc_fm"]) and r[7] == fm3(v["auc_mip"]) and r[8] == fm3(v["auc_mip_E"]) and r[9] == f"{v['bound_E']:.4f}"
    th = js["theta"]
    pooled = next(r for r in T["M2"] if r[0].startswith("合併"))
    assert pooled[1] == fmt(th["theta_E"]) and pooled[3] == fmt(th["theta_main"])
    for D in (8, 16, 32):
        r = next(r for r in T["M2"] if r[0] == f"D={D}")
        assert r[1] == fmt(th["blocks_E"][str(D)]) and r[3] == fmt(th["blocks_main"][str(D)])
    assert f"{RULE}{th['cat_E']}（G^E；δ_θ＝0.04）。" in md and f"{RULE}{th['cat_main']}（G，主掃描，對照）。" in md
    nt = js["n_trend"]
    assert f"MIP-E {nt['count_3200_lt_800_E']}／11；MIP（主掃描）{nt['count_3200_lt_800_mip']}／11。" in md
    sm = js["summary"]
    assert f"配置數 {sm['n_GE_lo_gt_0']}／11" in md


def rebuild(tmp_path, rows, **kw):
    root, ep = write_world(tmp_path / "r", rows)
    return ed.build(root, ep, **kw)


def test_T5_ceil_boundary_is_greater_or_equal(tmp_path, good_rows, monkeypatch):
    rows = fresh(good_rows)
    base = rebuild(tmp_path / "a", rows)
    per_n = [np.mean([np.clip(r["norm_success"], 0, 1) for r in rows["main"]
                      if r["method"] == FM and (r["n_arms"], r["n_links"]) == (4, 4) and r["n_demos"] == n]) for n in NS]
    thr = float(np.mean(per_n))                                       # the "FM four-n seed mean, averaged" of 4x4 (frozen level_tables definition)
    assert base["per_config"]["4x4"]["ceil"] is False and thr < 0.95
    monkeypatch.setattr(ed, "CEIL", thr)                              # threshold exactly at that value: >= flags it
    assert rebuild(tmp_path / "b", fresh(good_rows))["per_config"]["4x4"]["ceil"] is True
    monkeypatch.setattr(ed, "CEIL", math.nextafter(thr, 2.0))
    assert rebuild(tmp_path / "c", fresh(good_rows))["per_config"]["4x4"]["ceil"] is False


def test_T5_m1_count_is_strictly_less_and_ties_do_not_count(tmp_path, good_rows):
    rows = fresh(good_rows)
    # make MIP-E(3200) of config 4x4 equal to MIP(800) seed by seed: the seed means tie -> not counted
    m800 = {r["seed_idx"]: r["norm_success"] for r in rows["main"] if r["method"] == MIP and r["n_demos"] == 800 and (r["n_arms"], r["n_links"]) == (4, 4)}
    for r in rows["ep"]:
        if (r["n_arms"], r["n_links"]) == (4, 4):
            r["norm_success"] = m800[r["seed_idx"]]
    out = rebuild(tmp_path, rows)
    v = out["n_trend"]["per_config"]["4x4"]
    assert v["mip_E_3200"] == v["mip_800"] and v["lt800_E"] is False
    for r in rows["ep"]:
        if (r["n_arms"], r["n_links"]) == (4, 4):
            r["norm_success"] = m800[r["seed_idx"]] - 1e-9
    out2 = rebuild(tmp_path / "x", rows)
    assert out2["n_trend"]["per_config"]["4x4"]["lt800_E"] is True


def test_T5_m1_uses_untruncated_values_and_auc_uses_clipped(tmp_path, good_rows):
    rows = fresh(good_rows)
    for r in rows["ep"]:
        if (r["n_arms"], r["n_links"]) == (4, 4):
            r["norm_success"] = 1.25
    out = rebuild(tmp_path, rows)
    assert abs(out["n_trend"]["per_config"]["4x4"]["mip_E_3200"] - 1.25) < 1e-12      # the table value is not clipped
    for r in rows["ep"]:
        if (r["n_arms"], r["n_links"]) == (4, 4):
            r["norm_success"] = 1.0
    out1 = rebuild(tmp_path / "x", rows)
    for k in ("mean", "lo", "hi", "se"):
        assert abs(out["per_config"]["4x4"]["G_E"][k] - out1["per_config"]["4x4"]["G_E"][k]) < 1e-12   # the AUC is (1.25 clipped to 1.0)


def test_T5_only_the_n3200_point_changes(tmp_path, good_rows):
    """G^E - G = AUC_MIP - AUC_MIP^E = (clip(MIP 3200) - clip(MIP-E 3200)) / 6, per seed -> the mean matches the arithmetic."""
    rows = fresh(good_rows)
    out = rebuild(tmp_path, rows)
    for c in C0:
        m = {r["seed_idx"]: r["norm_success"] for r in rows["main"] if r["method"] == MIP and r["n_demos"] == 3200 and (r["n_arms"], r["n_links"]) == c}
        e = {r["seed_idx"]: r["norm_success"] for r in rows["ep"] if (r["n_arms"], r["n_links"]) == c}
        want = np.mean([(min(max(m[s], 0), 1) - min(max(e[s], 0), 1)) / 6.0 for s in range(12)])
        assert abs(out["per_config"][lab(c)]["G_E_minus_G"]["mean"] - want) < 1e-12


def test_T5_m1_main_side_tie_does_not_count(tmp_path, good_rows):
    """the main-sweep MIP at n=3200 equal to n=800 (seed by seed): the seed means tie -> not counted in the main-sweep column (strict <)."""
    rows = fresh(good_rows)
    m800 = {r["seed_idx"]: r["norm_success"] for r in rows["main"] if r["method"] == MIP and r["n_demos"] == 800 and (r["n_arms"], r["n_links"]) == (4, 4)}
    for r in rows["main"]:
        if r["method"] == MIP and r["n_demos"] == 3200 and (r["n_arms"], r["n_links"]) == (4, 4):
            r["norm_success"] = m800[r["seed_idx"]]
    out = rebuild(tmp_path, rows)
    v = out["n_trend"]["per_config"]["4x4"]
    assert v["mip_3200"] == v["mip_800"] and v["lt800_mip"] is False
    for r in rows["main"]:
        if r["method"] == MIP and r["n_demos"] == 3200 and (r["n_arms"], r["n_links"]) == (4, 4):
            r["norm_success"] = m800[r["seed_idx"]] - 1e-9
    assert rebuild(tmp_path / "x", rows)["n_trend"]["per_config"]["4x4"]["lt800_mip"] is True


def test_T5_gap3200_is_the_clipped_n3200_difference(tmp_path, good_rows):
    rows = fresh(good_rows)
    for r in rows["ep"]:
        if (r["n_arms"], r["n_links"]) == (4, 4):
            r["norm_success"] = 1.25                                # clipped to 1.0 in the gap, as in the AUC
    out = rebuild(tmp_path, rows)
    fm = [min(max(r["norm_success"], 0), 1) for r in sorted((r for r in rows["main"] if r["method"] == FM and r["n_demos"] == 3200
                                                                and (r["n_arms"], r["n_links"]) == (4, 4)), key=lambda r: r["seed_idx"])]
    assert abs(out["per_config"]["4x4"]["gap3200_E"]["mean"] - (np.mean(fm) - 1.0)) < 1e-12
