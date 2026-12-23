"""Independent oracle for the narm analysis (docs/ANALYSIS_PLAN_narm.md sections 5, 7, 8, 9).

Written from the PLAN TEXT, not from scripts/analyze_narm.py: this module imports nothing from the analysis (tests check that).
It recomputes, from raw result rows, the AUC, G, theta_FE (by an explicit least-squares fit with one intercept per D, NOT by the weight formula the
analysis uses), the t interval, the four-way class, the block thetas and B1, the 18 deletion subsets, Delta_C (pair and arm), the S2 ratio r, and the set of
rule ids section 9 requires for a judgement record.  Edit this file only together with the plan, in the same direction.
"""
import collections
import itertools
import math

import numpy as np
from scipy import stats

GRID = (50, 200, 800, 3200)
CONFIGS = [(1, 8), (2, 4), (4, 2), (1, 16), (2, 8), (4, 4), (8, 2), (1, 32), (2, 16), (4, 8), (8, 4)]
C1_CONFIGS = [(2, 8), (4, 4), (2, 16), (4, 8)]
DELTA, DELTA_C, DELTA_C_ARM = 0.04, 0.10, 0.06


def auc4(y):
    """plan 5: (y50 + 2 y200 + 2 y800 + y3200) / 6 after truncating each y to [0,1]"""
    y = [min(max(v, 0.0), 1.0) for v in y]
    return (y[0] + 2 * y[1] + 2 * y[2] + y[3]) / 6.0


def cell_map(rows):
    """(family, variant, method, N, k, n, seed_idx) -> row; family/variant come from the row's _family / _variant tags"""
    return {(r["_family"], r["_variant"], r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]): r for r in rows}


def g_cs(cm, fam, var, c, s, field):
    f = [cm[(fam, var, "FlowMatching", c[0], c[1], n, s)][field] for n in GRID]
    m = [cm[(fam, var, "MIP", c[0], c[1], n, s)][field] for n in GRID]
    return auc4(f) - auc4(m)


def slope_ols(configs, g):
    """theta of G = alpha_D + theta ln N by an explicit design matrix and least squares.  Returns None when ln N is not identified."""
    Ds = sorted({c[0] * c[1] for c in configs})
    X = np.array([[math.log(c[0])] + [1.0 if c[0] * c[1] == d else 0.0 for d in Ds] for c in configs])
    if np.linalg.matrix_rank(X) == np.linalg.matrix_rank(X[:, 1:]):
        return None
    beta, *_ = np.linalg.lstsq(X, np.asarray(g, float), rcond=None)
    return float(beta[0])


def tint(v, widen=1.0):
    v = np.asarray(v, float)
    n = len(v)
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n) * widen
    return float(v.mean() - half), float(v.mean() + half)


def cls(lo, hi, delta):
    """(i) equivalent / (ii) small directional / (iii) directional / (iv) cannot decide, as plan 7.2 words them"""
    in_band = -delta < lo and hi < delta
    has0 = lo <= 0 <= hi
    if in_band and has0:
        return "EQ"
    if in_band and not has0:
        return "SMALL"
    if not in_band and not has0:
        return "DIR"
    return "UNDET"


def theta_s(cm, S, fam="main", configs=CONFIGS, field="norm_success"):
    out = []
    for s in range(S):
        g = [g_cs(cm, fam, "", c, s, field) for c in CONFIGS]
        out.append(slope_ols(configs, [g[CONFIGS.index(c)] for c in configs]))
    return out


def main_theta(rows, S, widen=1.0):
    cm = cell_map(rows)
    ths = theta_s(cm, S)
    lo, hi = tint(ths, widen)
    return dict(theta=float(np.mean(ths)), lo=lo, hi=hi, cat=cls(lo, hi, DELTA))


def block_thetas(rows, S, widen=1.0):
    cm = cell_map(rows)
    out = {}
    for d in (8, 16, 32):
        cs = [c for c in CONFIGS if c[0] * c[1] == d]
        ts = theta_s(cm, S, configs=cs)
        lo, hi = tint(ts, widen)
        out[d] = dict(theta=float(np.mean(ts)), lo=lo, hi=hi, directional=bool(lo > 0 or hi < 0))
    return out


def b1(blocks):
    ds = [d for d in blocks if blocks[d]["directional"]]
    return any(blocks[a]["theta"] * blocks[b]["theta"] < 0 for a, b in itertools.combinations(ds, 2))


def ceiling_configs(rows, S):
    cm = cell_map(rows)
    out = []
    for c in CONFIGS:
        v = [min(max(cm[("main", "", "FlowMatching", c[0], c[1], n, s)]["norm_success"], 0.0), 1.0) for n in GRID for s in range(S)]
        if float(np.mean(v)) >= 0.95:
            out.append(c)
    return out


def subset_thetas(rows, S, ceil, widen=1.0):
    """the 17 rule subsets (+ the ceiling subset when ceil is non-empty): name -> (theta, lo, hi) or None"""
    cm = cell_map(rows)
    G = {c: [g_cs(cm, "main", "", c, s, "norm_success") for s in range(S)] for c in CONFIGS}
    subs = {}
    for c in CONFIGS:
        subs[f"去掉({c[0]},{c[1]})"] = [x for x in CONFIGS if x != c]
    for d in (8, 16, 32):
        subs[f"去掉區塊D={d}"] = [x for x in CONFIGS if x[0] * x[1] != d]
    subs["去掉k=2列"] = [x for x in CONFIGS if x[1] != 2]
    subs["去掉(1,32)（獨立項）"] = [x for x in CONFIGS if x != (1, 32)]
    subs["去掉N=8"] = [x for x in CONFIGS if x[0] != 8]
    if ceil:
        subs["去掉全部貼頂配置"] = [x for x in CONFIGS if x not in ceil]
    out = {}
    for name, cs in subs.items():
        ts = [slope_ols(cs, [G[c][s] for c in cs]) for s in range(S)]
        if ts[0] is None:
            out[name] = None
        else:
            lo, hi = tint(ts, widen)
            out[name] = (float(np.mean(ts)), lo, hi)
    return out


def delta_c(rows, S, widen=1.0):
    cm = cell_map(rows)
    res = {}
    for key, field, dl in (("pair", "norm_s_pair", DELTA_C), ("arm", "norm_success", DELTA_C_ARM)):
        per_seed = [np.mean([g_cs(cm, "c1", "", c, s, field) - g_cs(cm, "main", "", c, s, field) for c in C1_CONFIGS]) for s in range(S)]
        lo, hi = tint(per_seed, widen)
        res[key] = dict(d=float(np.mean(per_seed)), lo=lo, hi=hi, cat=cls(lo, hi, dl))
    return res


def s2_ratio(rows, S):
    """plan 8.3: r = max over NC of sqrt(mean_c a_c^2 / mean_c b_c^2)"""
    cm = cell_map(rows)
    cfgs = [(4, 4), (2, 4)]

    def g2(fam, var, c, s):
        return np.mean([min(max(cm[(fam, var, "FlowMatching", c[0], c[1], n, s)]["norm_success"], 0), 1) - min(max(cm[(fam, var, "MIP", c[0], c[1], n, s)]["norm_success"], 0), 1) for n in (200, 800)])
    b2 = {c: 2 * np.var([g2("main", "", c, s) for s in range(S)], ddof=1) for c in cfgs}
    r = []
    for nc in ("nc1", "nc2"):
        a2 = {c: np.var([g2("s2", nc, c, s) - g2("main", "", c, s) for s in range(8)], ddof=1) for c in cfgs}
        r.append(math.sqrt(np.mean(list(a2.values())) / np.mean(list(b2.values()))))
    return max(r)


# ------------------------------------------------------------------ section 9: which rule ids a record requires
def expected(R):
    """Counter of rule ids section 9 requires for a judgement record R (same schema as the analysis' records; only the keys used here)."""
    e = collections.Counter()
    if R.get("stop"):
        e[R["stop"][0]] += 1
        return e
    if R.get("n4"):
        e["N4"] += 1
        return e
    m = R["main"]
    cat = m["cat"]
    th = m["theta"]
    if m["b1"]:
        e["B1"] += 1
    else:
        if cat == "EQ":
            e["H1"] += 1
        elif cat == "SMALL":
            e["H5"] += 1
        elif cat == "DIR":
            e["H2" if th > 0 else "H3"] += 1
        else:
            e["H4"] += 1
        if m["b2"]:
            e["B2"] += 1
    if m["l1"]:
        e["L1"] += 1
    subs = R["subsets"]
    ok = [s for s in subs if s["ident"]]
    if (not m["b1"]) and cat in ("EQ", "SMALL", "DIR") and ok:
        if cat == "EQ":
            e["R1" if all(-DELTA < s["theta"] < DELTA for s in ok) else "R2"] += 1
        else:
            good = all((s["theta"] > 0) == (th > 0) and 0.5 * abs(th) <= abs(s["theta"]) <= 2 * abs(th) for s in ok)
            e["R3" if good else "R4"] += 1
    for s in subs:
        if not s["ident"]:
            e["R5"] += 1
    fl = R["ceil"]["flagged"]
    e["T1" if fl else "T0"] += 1
    if fl and R["ceil"]["d8_all"]:
        e["T2"] += 1
    e["T3"] += 1
    c = R.get("c")
    if c:
        p, a = c["pair"], c["arm"]
        pc = p["cat"]
        e[{"EQ": "C1", "SMALL": "C6", "UNDET": "C4"}.get(pc, "C2" if p["d"] > 0 else "C3")] += 1
        arm_excludes0 = a["lo"] > 0 or a["hi"] < 0
        if pc in ("DIR", "SMALL") or (pc == "EQ" and arm_excludes0):
            e["C5"] += 1
    s1 = R["s1"]
    if s1["n_sens"] == 0 and not s1["bcap_flag"]:
        e["S1a"] += 1
    if s1["n_sens"] > 0:
        e["S1b"] += 1
    if s1["bcap_flag"]:
        e["S1c"] += 1
    r = R["s2"]["r"]
    e["S2a" if 0.7 <= r <= 1.4 else "S2b" if r > 1.4 else "S2c"] += 1
    e["K"] += len(R.get("k") or [])
    if R.get("k6"):
        e["K6"] += 1
    return e


# ------------------------------------------------------------------ the oracle checks itself against hand-computed cases
def test_oracle_auc_and_class_by_hand():
    assert abs(auc4([0.2, 0.5, 0.8, 1.2]) - (0.2 + 1.0 + 1.6 + 1.0) / 6) < 1e-12
    assert cls(-0.01, 0.01, 0.04) == "EQ" and cls(0.001, 0.03, 0.04) == "SMALL" and cls(0.05, 0.09, 0.04) == "DIR" and cls(-0.05, 0.05, 0.04) == "UNDET"


def test_oracle_theta_recovers_a_planted_slope_and_flags_unidentified():
    g = [0.3 + 0.02 * math.log(c[0]) if c[0] * c[1] == 8 else (0.1 + 0.02 * math.log(c[0]) if c[0] * c[1] == 16 else -0.1 + 0.02 * math.log(c[0])) for c in CONFIGS]
    assert abs(slope_ols(CONFIGS, g) - 0.02) < 1e-12
    only_single_N_blocks = [(4, 2), (4, 4), (8, 4)]            # D = 8, 16, 32 each with one N
    assert slope_ols(only_single_N_blocks, [0.0] * 3) is None


def test_oracle_expected_on_a_minimal_record():
    R = dict(main=dict(cat="EQ", theta=0.0, b1=False, b2=False, l1=False), subsets=[dict(ident=True, theta=0.0)], ceil=dict(flagged=[], d8_all=False),
             c=None, s1=dict(n_sens=0, bcap_flag=False), s2=dict(r=1.0), k=[])
    e = expected(R)
    assert e == collections.Counter({"H1": 1, "R1": 1, "T0": 1, "T3": 1, "S1a": 1, "S2a": 1})
