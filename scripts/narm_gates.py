"""narm gates K0-K7 (docs/ANALYSIS_PLAN_narm.md 6.1, 6.3), K3 in full, the one-SE tuning choice (6.4) and the S3 column comparison (6.3a).

The author does not judge a gate by hand: this script reads the pilot / tuning / S3 / P0 files and prints PASS / FAIL, the branch and the stop code.
It uses the SAME auc(), clip, weights and templates as scripts/analyze_narm.py (imports them).
Gates look at LEVELS and DISPERSION only (plan 6): this script never prints, and never computes for printing, a slope of G against N or k, nor any
FM-MIP difference (K4 prints a sign and a count of seeds, nothing else).

usage: .venv/bin/python scripts/narm_gates.py [--stage k0|p1|s3|tune|all] [--results results/narm] [--resources res.json] [--write results/narm/gates.json]
  k0   : results/narm/p0/p0_prerun.json against p0_full_r17.json
  p1   : results/narm/p1/*.jsonl (96 cells): K1 K2 K3 K4 K5 K6 K7  (K4 also needs s3 / pass --s3-ok)
  s3   : results/narm/s3/*.jsonl against results/s1/main_v3m_jit_{BC-MLP,MIP,FlowMatching}.jsonl
  tune : results/narm/tune/*.jsonl (288 cells) -> chosen setting per method
  resources.json : {"rss_gb": <max>, "vram_gb": <max>} written by scripts/narm_job.sh (PLAN-GAP: the file format is not in the plan)
  --pinned-prerun SHA : P1 / S3 / tuning rows must carry this git_sha, git_dirty False, torch_version, settings and an argv equal to docs/experiments.tsv (plan 9 N1)
exit 0 continue, 2 stop (S-1 .. S-4), 3 N3 (implementation error: P0 rerun differs, pytest failed, S3 differs).
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_narm as A  # noqa: E402

ROOT = A.ROOT
P1_C0 = [(1, 8), (2, 4), (4, 4), (8, 2), (1, 32), (2, 16), (8, 4)]
P1_C1 = [(4, 4)]
P1_NS = (200, 800)
P1_SEEDS = 3
D16_CFG = [c for c in P1_C0 if c[0] * c[1] >= 16]
SIGMA_MAX = {8: 0.060, 12: 0.078, 16: 0.092}               # plan 6.3 (80% power, theta 0, delta_theta 0.04, SE x1.2)
S_CHOICES = (12, 16)                                       # plan 15.2 item 4: never 8
RATIO_AUC4 = 0.86
CEIL = A.CEIL
K1_MIN_BELOW, K1_MIN_BELOW_D16, K2_MIN_ABOVE, K2_LEVEL = 4, 2, 6, 0.10
K5_SECS, K5_RSS_GB, K5_VRAM_GB = 130.0, 8.0, 10.0
R_RANGE = {1: (0.8, 1.25), 2: (0.8, 1.25), 4: (0.8, 1.25), 8: (0.67, 1.5)}
R_DEN_MIN = 30.0
RATIO_FM_MIP = 1.25
P0_TOL = dict(a_min_p=0.995, a_joint=0.95, b=0.55, c=0.07, d_r2=0.95, d_sep=2.0, i_pair=0.97)
P0_IGNORE = {"g_timing", "g_rss_mb_peak", "secs"}
S3_IGNORE_PREFIX = ("secs", "t_")
TUNE_CANDS = {"S": (256, 24000), "M": (512, 24000), "L": (1024, 48000)}
TUNE_NORMS = ("minmax", "zscore")
TUNE_CONFIGS = [(2, 4), (4, 4), (2, 16), (8, 4)]
TUNE_NS = (200, 1600)
BASE_NORM = {"FlowMatching": "zscore", "MIP": "minmax"}
CAP_ORDER = ("S", "M", "L")
STOP_TEXT = {"S-1": "K1／K2／K4 不過", "S-2": "K3 在 S=16 仍不過", "S-3": "K0 在退讓後仍不過", "S-4": "K5 超標"}


# ================================================================== K3 pieces (hand-checkable)
def w_shares():
    """W_N = sum_{c in N} w_c^2 / sum w_c^2 over the 11 C0 configs (plan 6.3: 0.458 / 0.042 / 0.125 / 0.375)."""
    w, _ = A.lnN_weights(A.C0_CONFIGS)
    tot = sum(v * v for v in w.values())
    return {N: sum(w[c] ** 2 for c in A.C0_CONFIGS if c[0] == N) / tot for N in (1, 2, 4, 8)}


def satterthwaite(sig, df, W):
    """df_eff = (sum W_N sig_N^2)^2 / sum((W_N sig_N^2)^2 / df_N).  All sig_N equal: 10.43 for df 4/4/2/4.  nan when every sig_N is 0."""
    a = {N: W[N] * sig[N] ** 2 for N in W}
    tot = sum(a.values())
    den = sum(a[N] ** 2 / df[N] for N in W if a[N] > 0)
    return tot ** 2 / den if den > 0 else float("nan")


def f_factor(df_eff):
    """f = sqrt(df_eff / chi2_{0.2, df_eff}); chi2_{0.2} = the 20% quantile (df 10.43 -> 1.264)."""
    return math.sqrt(df_eff / stats.chi2.ppf(0.2, df_eff))


def sigma_hat_by_N(diffs):
    """diffs: {config: array of 3 per-seed 2-n mean FM-MIP differences}.  -> ({N: sigma_N}, {N: df_N}) pooled within N (variance weighted by df)."""
    sig, dfs = {}, {}
    for N in (1, 2, 4, 8):
        cs = [c for c in diffs if c[0] == N]
        df = sum(len(diffs[c]) - 1 for c in cs)
        var = sum((len(diffs[c]) - 1) * float(np.var(diffs[c], ddof=1)) for c in cs) / df
        sig[N], dfs[N] = math.sqrt(var), df
    return sig, dfs


def k3_decide(sig, dfs):
    """plan 6.3 K3 (1)-(6).  -> dict with sigma_N, df, sigma_eff, df_eff, f, per-S condition values, chosen S (None -> S-2)."""
    W = w_shares()
    se2 = sum(W[N] * sig[N] ** 2 for N in W)
    s_eff = math.sqrt(se2)
    dfe = satterthwaite(sig, dfs, W)
    f = f_factor(dfe) if math.isfinite(dfe) else float("nan")
    lhs = RATIO_AUC4 * (f if math.isfinite(f) else 1.0) * s_eff              # PLAN-GAP: all sigma_N == 0 -> df_eff undefined, f taken as 1 (condition holds trivially)
    chosen = next((S for S in S_CHOICES if lhs <= SIGMA_MAX[S]), None)
    ratio = sig[8] / sig[1] if sig[1] > 0 else float("inf")
    return dict(sigma_N=sig, df_N=dfs, W=W, sigma_eff=s_eff, df_eff=dfe, f=f, lhs=lhs, sigma_max=dict(SIGMA_MAX), chosen_S=chosen,
                ratio_8_1=ratio, n8_noisy=bool(ratio > 1.5))


# ================================================================== provenance / settings of the gate inputs (plan 9 N1: P1, S3 and tuning rows must come from narm-prerun)
BASES = {"p1": (150000, 150500), "tune": (160000, 160500)}
BASE_CFG = {"FlowMatching": dict(act_norm="zscore", width=512, steps=24000), "MIP": dict(act_norm="minmax", width=256, steps=24000)}


def input_problems(rows, kind, prov):
    """prov = dict(prerun=<sha>, registry=<dict or None>) or None (testing only).  kind: p1 / tune (run_s2 rows) or s3 (run_s1 rows).  -> list of strings"""
    if prov is None:
        return []
    P = []
    for r in rows:
        tag = f"{kind}/{r.get('_file')}/{r.get('method')}/{r.get('n_arms', 1)}x{r.get('n_links')}/n{r.get('n_demos')}/s{r.get('seed_idx')}"
        bad = A.provenance_problems(r, prov.get("prerun"))
        mm = A.argv_mismatch(r, prov.get("registry"))
        if mm:
            bad.append(mm)
        if kind in BASES:
            tb, eb = BASES[kind]
            k = r.get("n_links")
            if r.get("rho_train") != A.RHO0 or r.get("rho_eval") != A.RHO0:
                bad.append("rho")
            if k not in A.SIGMA or any(r.get(f) is None or abs(r[f] - A.SIGMA[k]) > 1e-9 for f in ("sigma_train", "sigma_eval")):
                bad.append("sigma")
            if (r.get("bar_half"), r.get("T"), r.get("eval_eps"), r.get("lr")) != (A.BAR_HALF, A.T_HORIZON, A.EVAL_EPS, A.LR):
                bad.append("bar_half/T/eval_eps/lr")
            if r.get("coupling") not in ("C0", "C1"):
                bad.append("coupling")
            s_ = r.get("seed_idx")
            if s_ is not None and (r.get("seed") != tb + s_ or r.get("eval_seed") != eb + s_ or r.get("demo_seed") != tb + s_ + A.DEMO_OFFSET):
                bad.append("seed 對應")
            if kind == "p1":
                b = BASE_CFG.get(r.get("method"))
                if b is None or (r.get("act_norm"), r.get("width"), r.get("steps")) != (b["act_norm"], b["width"], b["steps"]):
                    bad.append("基準設定")
        if bad:
            P.append(f"{tag}: " + ",".join(sorted(set(bad))))
    return P


# ================================================================== data helpers
def load_jsonl_dir(d):
    rows = []
    for p in sorted(Path(d).glob("*.jsonl")):
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["_file"] = p.name
                rows.append(r)
    return rows


def index(rows):
    """(coupling, method, N, k, n, seed_idx) -> row; duplicates are reported by p1_problems."""
    return {(r["coupling"], r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]): r for r in rows}


def p1_problems(rows):
    want = {(cp, m, c[0], c[1], n, s) for cp, cs in (("C0", P1_C0), ("C1", P1_C1)) for m in A.METHODS for c in cs for n in P1_NS for s in range(P1_SEEDS)}
    keys = [(r["coupling"], r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]) for r in rows]
    P = []
    if len(keys) != len(want):
        P.append(f"列數 {len(keys)}≠{len(want)}")
    if len(set(keys)) != len(keys):
        P.append("有重複格")
    if want - set(keys):
        P.append(f"缺格 {len(want - set(keys))}")
    if set(keys) - want:
        P.append(f"多餘格 {len(set(keys) - want)}")
    return P


def s_tilde(ix, cp, m, c, n, s):
    return float(np.clip(ix[(cp, m, c[0], c[1], n, s)]["norm_success"], 0, 1))


def navg(ix, cp, m, c):
    """n-average (n in {200,800}, 3 seeds) of the truncated s~_arm."""
    return float(np.mean([s_tilde(ix, cp, m, c, n, s) for n in P1_NS for s in range(P1_SEEDS)]))


def seed_diff(ix, c, s):
    """one seed's 2-n mean FM - MIP of a C0 pilot config (used for the sign test in K4 and for sigma_N; never printed as a number)."""
    return float(np.mean([s_tilde(ix, "C0", "FlowMatching", c, n, s) - s_tilde(ix, "C0", "MIP", c, n, s) for n in P1_NS]))


# ================================================================== K0
def k0_row_fails(r):
    f = []
    a = r["a_expert"]
    if not (a["min_p_arm"] >= P0_TOL["a_min_p"] and a["s_joint"] >= P0_TOL["a_joint"]):
        f.append("a")
    if not r["b_side_cv_acc_max"] <= P0_TOL["b"]:
        f.append("b")
    if not all(v is None or v <= P0_TOL["c"] for v in r["c_max_abs_corr"].values()):
        f.append("c")
    d = r["d_unimodality"]["per_arm"]
    if not all(x["r2_goal_min"] > P0_TOL["d_r2"] and x["sep_min"] > P0_TOL["d_sep"] for x in d):          # the bimodality coefficient is NOT a condition (plan 6.1)
        f.append("d")
    if not r["e_spread"]["within_10pct"]:
        f.append("e")
    if not r["f_matches_first_platform"]["all_equal"]:
        f.append("f")
    if r["N"] >= 2 and not (a.get("s_pair") is not None and a["s_pair"] >= P0_TOL["i_pair"]):
        f.append("i")
    return f


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def p0_diff(new, ref):
    """plan 6.1: every number equal to p0_full_r17.json except timings and provenance.  -> list of differing items (N3 when non-empty)."""
    out = []
    kn = {(r["N"], r["k"], r["coupling"]): r for r in new["rows"]}
    kr = {(r["N"], r["k"], r["coupling"]): r for r in ref["rows"]}
    if set(kn) != set(kr):
        out.append(f"配置集合不同：缺 {sorted(set(kr) - set(kn))}，多 {sorted(set(kn) - set(kr))}")
    for k in sorted(set(kn) & set(kr)):
        for fld in sorted((set(kn[k]) | set(kr[k])) - P0_IGNORE):
            if not _same(kn[k].get(fld), kr[k].get(fld)):
                out.append(f"P0 {k[2]} {k[0]}x{k[1]} 欄位 {fld}")
    return out


def k0(new, ref):
    """-> dict(passed, branch, dropped, fails, n3).  Retreat order (plan 6.1): drop the N=8 configs, then (1,32); still failing -> S-3."""
    n3 = p0_diff(new, ref)
    tests_ok = (new.get("meta", {}).get("tests") or {}).get("returncode") == 0
    if not tests_ok:
        n3.append("pytest -q tests/test_narm.py 失敗或未執行（K0 (h)）")
    rows = new["rows"]
    steps = [("17 配置全部", lambda r: True), ("去掉 N=8 的配置", lambda r: r["N"] != 8),
             ("去掉 N=8 與 (1,32)", lambda r: r["N"] != 8 and (r["N"], r["k"]) != (1, 32))]
    exp = 17
    for name, keep in steps:
        sel = [r for r in rows if keep(r)]
        fails = {f"{r['coupling']} {r['N']}x{r['k']}": k0_row_fails(r) for r in sel if k0_row_fails(r)}
        if not fails and (len(rows) == exp):
            return dict(passed=True, branch="CONTINUE" if name.startswith("17") else "RETREAT", retreat=name, fails={}, n3=n3, n_rows=len(rows))
    return dict(passed=False, branch="STOP S-3", retreat=None, fails={f"{r['coupling']} {r['N']}x{r['k']}": k0_row_fails(r) for r in rows if k0_row_fails(r)}, n3=n3, n_rows=len(rows))


# ================================================================== K1 K2 K4 K5 K6 K7
def k1(ix):
    below = [c for c in P1_C0 if navg(ix, "C0", "FlowMatching", c) < CEIL]
    d16 = [c for c in D16_CFG if c in below]
    ok = len(below) >= K1_MIN_BELOW and len(d16) >= K1_MIN_BELOW_D16
    return dict(passed=ok, num=f"FM s̃_arm（n 平均）<0.95 的配置 {len(below)}/7（需 ≥{K1_MIN_BELOW}），其中 D≥16 的 {len(d16)}/5（需 ≥{K1_MIN_BELOW_D16}）", stop="S-1")


def k2(ix):
    above = [c for c in P1_C0 if navg(ix, "C0", "MIP", c) >= K2_LEVEL]
    ok = len(above) >= K2_MIN_ABOVE
    return dict(passed=ok, num=f"MIP s̃_arm（n 平均）≥0.10 的配置 {len(above)}/7（需 ≥{K2_MIN_ABOVE}）", stop="S-1")


def k3(ix):
    diffs = {c: np.array([seed_diff(ix, c, s) for s in range(P1_SEEDS)]) for c in P1_C0}
    sig, dfs = sigma_hat_by_N(diffs)
    d = k3_decide(sig, dfs)
    sx = "／".join(f"{sig[N]:.4f}" for N in (1, 2, 4, 8))
    dfx = "／".join(str(dfs[N]) for N in (1, 2, 4, 8))
    num = (f"σ̂_N（N＝1／2／4／8）＝{sx}，df＝{dfx}，σ̂_eff＝{d['sigma_eff']:.4f}，df_eff＝{d['df_eff']:.2f}，f＝{d['f']:.3f}，0.86·f·σ̂_eff＝{d['lhs']:.4f}"
           f"（σ_max S=12／16＝{SIGMA_MAX[12]}／{SIGMA_MAX[16]}），σ̂_8／σ̂_1＝{d['ratio_8_1']:.2f}{'（N=8 雜訊高於假設）' if d['n8_noisy'] else ''}，選定的 S＝{d['chosen_S']}")
    return dict(passed=d["chosen_S"] is not None, num=num, stop="S-2", detail=d, S=d["chosen_S"])


def k4(ix, s3_ok):
    c = (1, 8)
    ds = [seed_diff(ix, c, s) for s in range(P1_SEEDS)]
    pos_mean, npos = float(np.mean(ds)) > 0, sum(1 for x in ds if x > 0)
    ok = pos_mean and npos >= 2 and bool(s3_ok)
    return dict(passed=ok, num=f"(1,8) 的 n 平均差{'為正' if pos_mean else '不為正'}，{npos}/3 seeds 為正；S3 逐欄比對{'相同' if s3_ok else '未通過或未提供'}", stop="S-1")


def k5(rows_c0, res):
    per = {}
    for N in (1, 2, 4, 8):
        v = [r["secs"] + r["secs_demo"] / 2 for r in rows_c0 if r["n_arms"] == N]
        per[N] = float(np.mean(v)) if v else None
    rss = None if not res else res.get("rss_gb")
    vram = None if not res else res.get("vram_gb")
    ok_t = all(v is not None and v <= K5_SECS for v in per.values())
    ok_r = rss is not None and rss < K5_RSS_GB
    ok_v = vram is not None and vram < K5_VRAM_GB
    num = (f"平均格時間（秒，N＝1／2／4／8）＝{'／'.join('NA' if per[N] is None else f'{per[N]:.1f}' for N in per)}（≤{K5_SECS:.0f}），"
           f"RSS {'未量測' if rss is None else f'{rss:.2f} GB'}（<{K5_RSS_GB:.0f}），VRAM {'未量測' if vram is None else f'{vram:.2f} GB'}（<{K5_VRAM_GB:.0f}）")
    return dict(passed=ok_t and ok_r and ok_v, num=num, stop="S-4")


def k6(ix):
    """descriptive.  R_pool per (config, method) over the 6 cells; denominator >= 30 or undefined; geometric mean per N; range per N."""
    byN = {}
    for m in A.METHODS:
        for N in (2, 4, 8):
            vals = []
            for c in [c for c in P1_C0 if c[0] == N]:
                rows = [ix[("C0", m, c[0], c[1], n, s)] for n in P1_NS for s in range(P1_SEEDS)]
                v, den = A.r_pool(rows)
                if v is not None and den >= R_DEN_MIN:
                    vals.append(v)
            byN[(m, N)] = float(np.exp(np.mean(np.log(vals)))) if vals and all(x > 0 for x in vals) else None
    txt, bad, ratio_flag = [], [], False
    for N in (2, 4, 8):
        parts = []
        for m, lab in (("FlowMatching", "FM"), ("MIP", "MIP")):
            v = byN[(m, N)]
            parts.append("NA" if v is None else f"{v:.2f}")
            lo, hi = R_RANGE[N]
            if v is not None and not (lo <= v <= hi):
                bad.append(f"{lab} N={N}")
        txt.append(f"{'/'.join(parts)}")
        a, b = byN[("FlowMatching", N)], byN[("MIP", N)]
        if a and b and max(a, b) / min(a, b) > RATIO_FM_MIP:
            ratio_flag = True
    undefined = [f"{m} N={N}" for (m, N), v in byN.items() if v is None]
    note = ("G 的 N 效應可能含相依" if ratio_flag else "無") + (f"；未定義 {len(undefined)} 項" if undefined else "")
    return dict(passed=not bad, num="；".join(f"N={N}: FM/MIP {t}" for N, t in zip((2, 4, 8), txt)) + (f"；不在範圍內：{'、'.join(bad)}" if bad else ""),
                stop=None, extra=dict(rpool="；".join(f"N={N}: {t}（FM/MIP）" for N, t in zip((2, 4, 8), txt)), inrange="不在" if bad else "在", note=note))


def k7(ix, rows_c0):
    """(a) share of cells with prod(p_arm) * E < 5 by method x N; (b) C1 (4,4): share of cells with n_elig >= 30 must be >= 75%."""
    parts = []
    for m, lab in (("FlowMatching", "FM"), ("MIP", "MIP")):
        for N in (1, 2, 4, 8):
            rs = [r for r in rows_c0 if r["method"] == m and r["n_arms"] == N]
            parts.append(f"{lab} N={N}: {sum(1 for r in rs if float(np.prod(r['p_arm'])) * r['eval_eps'] < 5)}/{len(rs)}")
    c1 = [r for r in ix.values() if r["coupling"] == "C1" and (r["n_arms"], r["n_links"]) == (4, 4)]
    share = sum(1 for r in c1 if r["n_elig"] >= 30) / len(c1) if c1 else 0.0
    return dict(passed=share >= 0.75, num=f"∏p̂·E<5 的格：{'，'.join(parts)}；C1 (4,4) 的 n_elig≥30 格 {share * 100:.0f}%（需 ≥75%）", stop=None)


# ================================================================== S3 (plan 6.3a)
def s3_compare(new_rows, old_rows):
    """12 cells: methods BC-MLP / MIP / FlowMatching, n_links 2 / 8, n_demos 200 / 800, seed 140000.  Every column both sides have, except timings and provenance,
    must be equal.  -> list of problems (empty = identical)."""
    want = [(m, k, n) for m in ("BC-MLP", "MIP", "FlowMatching") for k in (2, 8) for n in (200, 800)]
    key = lambda r: (r["method"], r["n_links"], r["n_demos"])
    new = {key(r): r for r in new_rows if r.get("seed") == 140000}
    old = {key(r): r for r in old_rows if r.get("seed") == 140000}
    P = []
    for w in want:
        if w not in new:
            P.append(f"S3 新列找不到 {w}")
            continue
        if w not in old:
            P.append(f"S3 舊列找不到 {w}")
            continue
        a, b = new[w], old[w]
        skip = lambda f: f.startswith(S3_IGNORE_PREFIX) or f in ("git_sha", "git_dirty", "argv", "torch_version") or f.startswith("_")
        for f in sorted((set(a) & set(b))):
            if skip(f):
                continue
            if not _same(a[f], b[f]):
                P.append(f"S3 {w} 欄位 {f}")
    return P


# ================================================================== tuning (plan 6.4)
def cand_of(r):
    for name, (w, st) in TUNE_CANDS.items():
        if r["width"] == w and r["steps"] == st:
            return f"{r['act_norm']}-{name}"
    return None


def priority(method):
    order = [("zscore", c) for c in ("M", "S", "L")] + [("minmax", c) for c in ("M", "S", "L")] if method == "FlowMatching" \
        else [("minmax", c) for c in ("S", "M", "L")] + [("zscore", c) for c in ("S", "M", "L")]
    return [f"{a}-{c}" for a, c in order]


def tune_problems(rows):
    want = {(m, nm + "-" + cap, c, n, s) for m in A.METHODS for nm in TUNE_NORMS for cap in CAP_ORDER for c in TUNE_CONFIGS for n in TUNE_NS for s in range(3)}
    got = []
    for r in rows:
        cd = cand_of(r)
        got.append((r["method"], cd, (r["n_arms"], r["n_links"]), r["n_demos"], r["seed_idx"]))
    P = []
    if len(got) != len(want):
        P.append(f"列數 {len(got)}≠{len(want)}")
    if len(set(got)) != len(got):
        P.append("有重複格")
    if want - set(got):
        P.append(f"缺格 {len(want - set(got))}")
    if set(got) - want:
        P.append(f"多餘格 {len(set(got) - want)}")
    return P


def onese_select(rows):
    """plan 6.4 (1)-(6).  -> {method: dict(chosen, cstar, S, K, table)}; a candidate joins K when dbar < 1 SE (or dbar == 0)."""
    out = {}
    for m in A.METHODS:
        sbar = {}
        for r in rows:
            if r["method"] != m:
                continue
            sbar.setdefault(cand_of(r), {}).setdefault(((r["n_arms"], r["n_links"]), r["n_demos"]), []).append(float(np.clip(r["norm_success"], 0, 1)))
        cells = [(c, n) for c in TUNE_CONFIGS for n in TUNE_NS]
        sb = {cd: np.array([np.mean(sbar[cd][cell]) for cell in cells]) for cd in sbar}
        score = {cd: round(float(v.mean()), 4) for cd, v in sb.items()}
        pr = priority(m)
        best = max(score.values())
        cstar = next(cd for cd in pr if score.get(cd) == best)                # PLAN-GAP: ties on the 4-decimal score are broken by the priority order
        K = [cstar]
        table = {cstar: dict(S=score[cstar], dbar=0.0, se=0.0, inK=True)}
        for cd in sb:
            if cd == cstar:
                continue
            d = sb[cstar] - sb[cd]
            dbar = float(d.mean())
            se = float(d.std(ddof=1) / math.sqrt(len(d)))
            inK = (abs(dbar) < 1e-12) or (dbar < se)
            table[cd] = dict(S=score[cd], dbar=dbar, se=se, inK=bool(inK))
            if inK:
                K.append(cd)
        chosen = next(cd for cd in pr if cd in K)
        out[m] = dict(chosen=chosen, cstar=cstar, K=K, table=table)
    return out


def tuned_setting(chosen):
    """'zscore-M' -> dict(act_norm, width, steps)"""
    nm, cap = chosen.split("-")
    return dict(act_norm=nm, width=TUNE_CANDS[cap][0], steps=TUNE_CANDS[cap][1])


# ================================================================== driver
def run_p1(rows, s3_ok, resources, prov=None):
    P = p1_problems(rows) + input_problems(rows, "p1", prov)
    if P:
        return dict(problems=P, K=[], K6=None, stops=["P1 資料不完整：" + "；".join(P)], S=None)
    ix = index(rows)
    c0 = [r for r in rows if r["coupling"] == "C0"]
    res = [("K1", k1(ix)), ("K2", k2(ix)), ("K3", k3(ix)), ("K4", k4(ix, s3_ok)), ("K5", k5(c0, resources)), ("K6", k6(ix)), ("K7", k7(ix, c0))]
    stops = sorted({v["stop"] for n, v in res if not v["passed"] and v.get("stop")})
    K6 = res[5][1].get("extra")
    return dict(problems=[], K=[dict(n=n, passed=bool(v["passed"]), num=v["num"]) for n, v in res], K6=K6, stops=stops, S=res[2][1].get("S"), K3=res[2][1]["detail"])


def fmt_lines(g):
    out = []
    for k in g["K"]:
        out.append(f"{k['n']} {'PASS' if k['passed'] else 'FAIL'} {k['num']}")
    if g.get("K6"):
        out.append(f"K6 R_pool {g['K6']['rpool']}，{g['K6']['inrange']}範圍內；{g['K6']['note']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["k0", "p1", "s3", "tune", "all"])
    ap.add_argument("--results", default=str(A.RES))
    ap.add_argument("--s1", default=str(ROOT / "results/s1"))
    ap.add_argument("--resources", default=None)
    ap.add_argument("--s3-ok", action="store_true", help="skip the S3 comparison and assert it passed (testing only)")
    ap.add_argument("--pinned-prerun", default=None, help="git sha of the narm-prerun tag (P1 / S3 / tuning rows must carry it)")
    ap.add_argument("--registry", default=str(ROOT / "docs/experiments.tsv"))
    ap.add_argument("--skip-provenance", action="store_true", help="testing only: do not check git_sha / argv of the input rows")
    ap.add_argument("--write", default=None)
    a = ap.parse_args(argv)
    R = Path(a.results)
    out, n3, stops, klines = {}, [], [], []
    prov = None
    if not a.skip_provenance:
        if not a.pinned_prerun and a.stage != "k0":
            print("需要 --pinned-prerun（或測試用 --skip-provenance）", file=sys.stderr)
            return 4
        prov = dict(prerun=a.pinned_prerun, registry=A.read_registry(a.registry))
    if a.stage in ("k0", "all"):
        p0, ref = R / "p0/p0_prerun.json", R / "p0/p0_full_r17.json"
        if p0.exists() and ref.exists():
            k = k0(json.loads(p0.read_text()), json.loads(ref.read_text()))
            n3 += k["n3"]
            if not k["passed"]:
                stops.append("S-3")
            out["K0"] = dict(passed=k["passed"], branch=k["branch"], retreat=k["retreat"], fails=k["fails"])
            klines.append(dict(n="K0", passed=bool(k["passed"]), num=f"{k['branch']}" + (f"（{k['retreat']}）" if k["retreat"] else "") + (f"；未過條件 {k['fails']}" if k["fails"] else "")))
            print(f"K0 {'PASS' if k['passed'] else 'FAIL'} {k['branch']} {k['retreat'] or ''} fails={k['fails']}")
        else:
            print("K0 未執行：缺 p0_prerun.json 或 p0_full_r17.json")
    s3_ok = a.s3_ok
    if a.stage in ("s3", "all") and not a.s3_ok:
        new = load_jsonl_dir(R / "s3")
        old = [r for m in ("BC-MLP", "MIP", "FlowMatching") for r in load_jsonl_dir_one(Path(a.s1) / f"main_v3m_jit_{m}.jsonl")]
        P = s3_compare(new, old) + input_problems(new, "s3", prov)
        s3_ok = not P and bool(new)
        n3 += P if new else ["S3 輸出目錄沒有列"]
        out["S3"] = dict(passed=s3_ok, problems=P)
        print(f"S3 {'PASS' if s3_ok else 'FAIL'} {len(P)} 項差異" + ("" if s3_ok else "：" + "；".join(P[:5])))
    if a.stage in ("p1", "all"):
        rows = load_jsonl_dir(R / "p1")
        res_ = json.loads(Path(a.resources).read_text()) if a.resources and Path(a.resources).exists() else None
        g = run_p1(rows, s3_ok, res_, prov)
        for l in fmt_lines(g):
            print(l)
        for p in g["problems"]:
            print("P1", p)
        klines += g["K"]
        out.update(K6=g["K6"], S=g["S"], K3=g.get("K3"))
        stops += g["stops"]
    if a.stage in ("tune", "all"):
        rows = load_jsonl_dir(R / "tune")
        if rows:
            P = tune_problems(rows) + input_problems(rows, "tune", prov)
            if P:
                print("TUNE 資料不完整：" + "；".join(P))
            else:
                sel = onese_select(rows)
                out["tuned"] = {m: tuned_setting(v["chosen"]) for m, v in sel.items()}
                for m, v in sel.items():
                    print(f"TUNE {m}: {v['chosen']}（c*＝{v['cstar']}，K＝{v['K']}）")
    out["K"] = klines
    out["N3"] = n3
    out["stops"] = sorted(set(stops))
    out["branch"] = "N3" if n3 else ("STOP " + ",".join(sorted(set(stops))) if stops else "CONTINUE")
    print("BRANCH", out["branch"])
    if a.write:
        Path(a.write).parent.mkdir(parents=True, exist_ok=True)
        Path(a.write).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=A.to_json))
    return 3 if n3 else (2 if stops else 0)


def load_jsonl_dir_one(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


if __name__ == "__main__":
    sys.exit(main())
