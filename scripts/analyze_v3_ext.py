"""First-platform extension analysis (J-train, D up to 34, 8 seeds), strictly following docs/ANALYSIS_PLAN_v3_ext.md
(tag analysis-plan-v3-ext). No decision rule is defined here beyond what that plan (and the v2/v3 plans it inherits) fixes;
everything the plan leaves open is listed in the report under 'plan not covered' (INTERPRETATIONS below) and was fixed before any ext row existed.
Statistics helpers (auc, n90, slope, pct, tri) and constants (delta, C1/C2 thresholds, SEED_BASE) are imported from scripts/analyze_s1a.py
WITHOUT modification; analyze_s1a hard-codes NSEED=5 / LINKS, so the tensor / pack / H1 / H2 / Y code is re-implemented here with the grid
passed in as parameters (same arithmetic, same order of operations).

usage: .venv/bin/python scripts/analyze_v3_ext.py [--selftest] [--boot 2000] [--data_dir results/s1] [--out results/s1] [--no_figs]
  --selftest : feed only main_v3m_jit_* (6 D, seeds 0-4) and reproduce the v3 J-train numbers (results/s1/main_v3_summary.json): H1 B slope + CI,
               leave-one-D-out slopes (report s8.2), quadratic term, D<=12 slope. Exit 0 only if they agree. No ext file is read.
  default    : integrity check of the 1440 rows -> selftest -> analysis -> results/s1/ext_report.md, ext_summary.json (+ two figures).
Missing / incomplete data stops the run with an error; there is never a partial analysis.
Data files are enumerated explicitly (never a glob): ext_repro_* must not enter the main analysis (plan s4).
"""
import argparse, json, math, sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_s1a as A  # noqa: E402
from dpm import provenance  # noqa: E402  (analyze_s1a already put the repo root on sys.path)

ROOT = A.ROOT
METHODS, LABEL, GRID = A.METHODS, A.LABEL, A.GRID
iBC, iM, iD, iF = (METHODS.index(m) for m in ("BC-MLP", "MIP", "Diffusion", "FlowMatching"))
pct, tri, slope = A.pct, A.tri, A.slope

# ---------------------------------------------------------------- plan constants (docs/ANALYSIS_PLAN_v3_ext.md)
OLD_LINKS = [2, 3, 5, 8, 12, 20]                    # s2
NEW_LINKS = [16, 26, 34]                            # s2
ALL_LINKS = sorted(OLD_LINKS + NEW_LINKS)           # 9 D
HIGH_LINKS = [16, 20, 26, 34]                       # R3 (s6): new 3 D plus D=20, fixed in advance by D size
SRC_SPEC = {"main": dict(links=OLD_LINKS, seeds=list(range(0, 5))),     # main_v3m_jit_*: old D, seed_idx 0-4
            "s57": dict(links=OLD_LINKS, seeds=list(range(5, 8))),      # ext_jit_<m>_s57: old D, seed_idx 5-7
            "newD": dict(links=NEW_LINKS, seeds=list(range(0, 8)))}     # ext_jit_<m>_newD: new D, seed_idx 0-7
NSEED_V3, NSEED_EXT = 5, 8
SHARED = {"BC-MLP": (1e-3, "minmax", 512), "MIP": (1e-3, "minmax", 256),            # s2 / v3 s8 (J-train column)
          "Diffusion": (1e-3, "zscore", 512), "FlowMatching": (1e-3, "zscore", 512)}
EXPERT_GATE = 0.98                                  # s3 / v3 s2.2
V3_PUBLISHED = dict(auc=(-0.0242, -0.0460, -0.0015),                       # s1 table / s7.6
                    loo={2: -0.0234, 3: -0.0387, 5: -0.0219, 8: -0.0262, 12: -0.0374, 20: +0.0163},
                    quad=(-0.0486, -0.0806, -0.0143))
REQUIRED = ["method", "n_links", "n_demos", "seed_idx", "seed", "eval_seed", "demo_seed", "norm_success", "probe_mid", "probe_never",
            "probe_top", "probe_bottom", "mmd", "expert_success", "bar_half", "T", "steps", "eval_eps", "probe_n", "device", "q0_jitter"]
PLAN_TAG = "analysis-plan-v3-ext"


# ---------------------------------------------------------------- data loading / integrity
class DataError(Exception):
    pass


def src_files(data_dir):
    d = Path(data_dir)
    out = []
    for m in METHODS:
        out.append(("main", m, d / f"main_v3m_jit_{m}.jsonl"))
    for src in ("s57", "newD"):
        for m in METHODS:
            out.append((src, m, d / f"ext_jit_{m}_{src}.jsonl"))
    return out


def load_all(data_dir, srcs=("main", "s57", "newD")):
    """Rows of the listed sources, each tagged with _src / _file. Missing files -> DataError listing every missing file."""
    todo = [t for t in src_files(data_dir) if t[0] in srcs]
    missing = [str(p) for _, _, p in todo if not p.exists()]
    if missing:
        raise DataError("缺檔，停止（不做部分分析）：\n  " + "\n  ".join(missing))
    rows = []
    for src, m, p in todo:
        for r in A.load_rows(p):
            r["_src"], r["_file"] = src, p.name
            rows.append(r)
    return rows


def row_cfg(r):
    return (r.get("lr", 1e-3), r.get("act_norm", "minmax"), r.get("width", 256))


def integrity(rows, srcs=("main", "s57", "newD")):
    """Returns (problems, info). problems == [] means complete and clean. plan s7.5 + the user's brief: exactly 8 seeds per (method, D, n),
    no duplicates, no gaps; settings; seed mapping; expert gate; ext rows git_sha present and git_dirty False (main_v3m rows may lack both)."""
    problems, info = [], {}
    bad = [(r.get("_file"), k) for r in rows for k in REQUIRED if k not in r]
    if bad:
        return [f"欄位缺漏 {len(bad)} 處，例如 {bad[:3]}"], info
    allkeys = []
    for src in srcs:
        spec = SRC_SPEC[src]
        rs = [r for r in rows if r["_src"] == src]
        keys = [(r["method"], r["n_links"], r["n_demos"], r["seed_idx"]) for r in rs]
        exp = {(m, l, n, s) for m in METHODS for l in spec["links"] for n in GRID for s in spec["seeds"]}
        cnt = Counter(keys)
        dup = sorted(k for k, c in cnt.items() if c > 1)
        miss, extra = sorted(exp - set(keys)), sorted(set(keys) - exp)
        info[f"rows_{src}"] = len(rs)
        if len(rs) != len(exp) or dup or miss or extra:
            problems.append(f"[{src}] 列數 {len(rs)}（預期 {len(exp)}）；重複 {len(dup)} {dup[:3]}；缺格 {len(miss)} {miss[:3]}；多餘 {len(extra)} {extra[:3]}")
        allkeys += keys
    # exactly the right seed set per (method, D, n) over the pooled sources
    want = sorted({s for src in srcs for s in SRC_SPEC[src]["seeds"]}) if set(srcs) == {"main", "s57", "newD"} else None
    if want is not None:
        by = {}
        for k in allkeys:
            by.setdefault(k[:3], []).append(k[3])
        for k, v in sorted(by.items()):
            if sorted(v) != list(range(NSEED_EXT)):
                problems.append(f"(method, D, n)={k} 的 seed_idx = {sorted(v)}，應恰為 0–7 各一個")
                break
        nb = len(METHODS) * len(ALL_LINKS) * len(GRID)
        if len(by) != nb:
            problems.append(f"(method, D, n) 組合數 {len(by)}（預期 {nb}）")
    rs = [r for r in rows if r["_src"] in srcs]
    if any(r["seed"] != 140000 + r["seed_idx"] or r["eval_seed"] != 140500 + r["seed_idx"] or r["demo_seed"] != 240000 + r["seed_idx"] for r in rs):
        problems.append("seed 對應不符（訓練 140000+i／評估 140500+i／示範 240000+i）")
    for m in METHODS:
        cs = {row_cfg(r) for r in rs if r["method"] == m}
        if cs != {SHARED[m]}:
            problems.append(f"{m} 設定 {sorted(cs)}，預期 {SHARED[m]}")
    if not all(r["q0_jitter"] == 0.02 and r.get("q0_jitter_mode") == "full" and r.get("q0_jitter_train") is True for r in rs):
        problems.append("任務版本欄位不是 J-train（q0_jitter 0.02／full／train True）")
    fixed = dict(bar_half={0.16}, T={60}, steps={24000}, eval_eps={100}, probe_n={1000}, device={"cuda"})
    for k, v in fixed.items():
        got = {r[k] for r in rs}
        if got != v:
            problems.append(f"{k} 取值 {sorted(got)}，預期 {sorted(v)}")
    for k in ("norm_success", "probe_mid", "probe_never", "probe_top", "probe_bottom", "mmd", "expert_success"):
        if not all(isinstance(r[k], (int, float)) and math.isfinite(r[k]) for r in rs):
            problems.append(f"欄位 {k} 有非數值或非有限值")
    info["expert_min"] = min(r["expert_success"] for r in rs)
    info["expert_min_by_D"] = {L: min(r["expert_success"] for r in rs if r["n_links"] == L) for L in sorted({r["n_links"] for r in rs})}
    bad_d = [L for L, v in info["expert_min_by_D"].items() if v < EXPERT_GATE]
    if bad_d:
        problems.append(f"expert 成功率 < {EXPERT_GATE} 的 D：{bad_d}（plan s3：該 D 的格作廢，停下來問使用者，不得自行調難度）")
    prov = {}
    for src in srcs:
        r_s = [r for r in rows if r["_src"] == src]
        shas = Counter(r.get("git_sha") for r in r_s)
        dirty = Counter(str(r.get("git_dirty", "(no field)")) for r in r_s)
        nofield = sum(1 for r in r_s if "git_sha" not in r or "git_dirty" not in r)
        prov[src] = dict(rows=len(r_s), git_sha=dict(shas), git_dirty=dict(dirty), rows_without_git_fields=nofield)
        if src != "main":
            if any(not isinstance(r.get("git_sha"), str) or not r.get("git_sha") for r in r_s):
                problems.append(f"[{src}] 有列沒有 git_sha")
            if any(r.get("git_dirty") is not False for r in r_s):
                problems.append(f"[{src}] 有列 git_dirty 不是 False（{dict(dirty)}）")
    info["provenance"] = prov
    return problems, info


# ---------------------------------------------------------------- tensors / packs (analyze_s1a.tensors / h1_pack with the grid as parameters)
def tensors(rows, links, nseed, field="norm_success"):
    T = np.full((len(METHODS), len(links), len(GRID), nseed), np.nan)
    for r in rows:
        T[METHODS.index(r["method"]), links.index(r["n_links"]), GRID.index(r["n_demos"]), r["seed_idx"]] = r[field]
    assert not np.isnan(T).any(), f"tensor {field} has holes"
    return T


def pack(S, idx, nl, keep_sb=False):
    """S [m,l,n,seed]; seed multiset idx. Same arithmetic as analyze_s1a.h1_pack."""
    sb = S[..., idx].mean(-1)
    Au = np.zeros((len(METHODS), nl)); N = np.zeros_like(Au); F = np.empty(Au.shape, object)
    for i in range(len(METHODS)):
        for j in range(nl):
            Au[i, j] = A.auc(GRID, sb[i, j])
            N[i, j], F[i, j] = A.n90(GRID, sb[i, j])
    d = dict(auc=Au, n90=N, flag=F)
    if keep_sb:
        d["sb"] = sb
    return d


def make_boots(nseed, n_boot, lo=0):
    rng = np.random.default_rng(A.SEED_BASE)
    return [lo + rng.integers(0, nseed, nseed) for _ in range(n_boot)]


def sub(diff0, diffB, X, k):
    """OLS slope of diff on ln D restricted to column indices k: (point, lo, hi) over the same bootstrap draws."""
    k = list(k)
    return (float(slope(X[k], diff0[k])), *pct([slope(X[k], d[k]) for d in diffB]))


def quad_fit(diff0, diffB, X):
    xc = X - X.mean()
    c0 = np.polyfit(xc, diff0, 2)
    cb = np.array([np.polyfit(xc, d, 2) for d in diffB])
    return dict(quad=(float(c0[0]), *pct(cb[:, 0])), lin=(float(c0[1]), *pct(cb[:, 1])))


def analyze_h1(S, links, boots, with_loo=True):
    """H1 B/A, C1-C3, DDPM-MIP, leave-one-D-out, quadratic, ... for tensor S [m,l,n,seed] on grid `links`."""
    nl, nseed = len(links), S.shape[-1]
    X = np.log(links)
    P0 = pack(S, np.arange(nseed), nl, keep_sb=True)
    PB = [pack(S, b, nl) for b in boots]
    diff0 = P0["auc"][iF] - P0["auc"][iM]
    diffB = np.array([p["auc"][iF] - p["auc"][iM] for p in PB])
    R = dict(links=list(links), X=X, P0=P0, diff0=diff0, diffB=diffB)
    sb = [slope(X, d) for d in diffB]
    R["auc"] = (float(slope(X, diff0)), *pct(sb))
    n90b = [slope(X, np.log(p["n90"][iF] / p["n90"][iM])) for p in PB]
    R["n90"] = (float(slope(X, np.log(P0["n90"][iF] / P0["n90"][iM]))), *pct(n90b))
    R["st_b"], R["st_a"] = tri(R["auc"][1], R["auc"][2], A.DELTA_AUC), tri(R["n90"][1], R["n90"][2], A.DELTA_N90)
    R["width"] = R["auc"][2] - R["auc"][1]
    R["c1_min"] = float(min(P0["auc"][iF].min(), P0["auc"][iM].min()))
    R["C1"] = bool((P0["auc"][iF] > A.C1_AUC).all() and (P0["auc"][iM] > A.C1_AUC).all())
    R["C2"] = bool(R["width"] > A.C2_WIDTH_MULT * A.DELTA_AUC)
    cens = P0["flag"] != ""
    R["n_cens"], R["n_all"], R["n_cens_fm_mip"] = int(cens.sum()), cens.size, int(cens[[iF, iM]].sum())
    R["C3"] = R["n_cens"] > R["n_all"] / 2
    dm = [slope(X, p["auc"][iD] - p["auc"][iM]) for p in PB]
    R["ddpm_mip"] = (float(slope(X, P0["auc"][iD] - P0["auc"][iM])), *pct(dm))
    if with_loo:
        R["loo"] = {L: sub(diff0, diffB, X, [x for x in range(nl) if x != j]) for j, L in enumerate(links)}
        R["quad"] = quad_fit(diff0, diffB, X)
    return R


# ---------------------------------------------------------------- H2 / Y (descriptive; port of analyze_v3.analyze with the grid as parameter)
def analyze_h2(S, MID, NEV, TB, links, boots):
    nl, nseed = len(links), S.shape[-1]
    X = np.log(links)
    full = np.arange(nseed)

    def delta_stats(idx, nsel):
        M = MID[..., idx]
        return (M[iM][:, nsel].mean(1) - M[iF][:, nsel].mean(1)).mean(-1)
    nall = list(range(len(GRID)))
    d_full = delta_stats(full, nall)
    d_boot = np.array([delta_stats(b, nall) for b in boots])
    R = dict(d_full=d_full, d_ci=[pct(d_boot[:, j]) for j in range(nl)])
    R["d_pool"] = (float(d_full.mean()), *pct(d_boot.mean(1)))
    sl = np.array([slope(X, d) for d in d_boot])
    R["d_slope"] = (float(slope(X, d_full)), *pct(sl))
    R["st_h2slope"] = tri(R["d_slope"][1], R["d_slope"][2], A.DELTA_H2)
    per_n = []
    for k, n in enumerate(GRID):
        dn = np.array([delta_stats(b, [k]).mean() for b in boots])
        per_n.append(dict(n=n, d_by_D=delta_stats(full, [k]).tolist(), d_mean=float(delta_stats(full, [k]).mean()), ci=pct(dn)))
    R["per_n"] = per_n
    R["mid_mean"] = MID.mean(-1)                               # [m,l,n]
    R["never"] = NEV.mean((2, 3)); R["tb"] = TB.mean((2, 3))   # [m,l]
    return R


def analyze_y(S, MMD, boots):
    nseed = S.shape[-1]
    full = np.arange(nseed)

    def pairs(idx):
        Ssb = S[..., idx].mean(-1); Msb = MMD[..., idx].mean(-1)
        return Ssb.mean(-1).reshape(-1), -Msb.mean(-1).reshape(-1)
    sx, my = pairs(full)
    npairs = len(sx)
    mt = lambda v, d: int(np.unique(np.round(v, d), return_counts=True)[1].max())
    tie_s, tie_m = mt(sx, 3), mt(my, 12)
    thr = A.Y_TIE_FRAC * npairs
    rb = np.array([spearmanr(*pairs(b)).statistic for b in boots])
    return dict(npairs=npairs, tie_s=tie_s, tie_m=tie_m, thr=thr, na=bool(tie_s > thr or tie_m > thr), rho=float(spearmanr(sx, my).statistic),
                ub=float(np.percentile(rb, 95)), lb=float(np.percentile(rb, 5)), enough=bool(npairs >= A.Y_MIN_PAIRS))


# ---------------------------------------------------------------- plan s6.1: interpretation sentence (chosen by rule, never reworded)
def state_of(st):
    """tri() output -> (state, band). The 5 tri() outputs map onto the 4 rows of the s6.1 table (supplementary rule 0)."""
    band = "幅度在容忍帶內" in st
    if "負" in st:
        return "NEG", band
    if "正" in st:
        return "POS", band
    if "不能" in st:
        return "UNDET", False
    if "等價" in st:
        return "EQUIV", False
    raise ValueError(st)


def fs(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def select_sentence(main, r1, r2, r3, v3, ceiling):
    """main/r2/r3/v3 = (point, lo, hi); r1 = {D: (point, lo, hi)} (leave-one-D-out, 8-D OLS). ceiling = C1 or C2.
    Returns dict(key, state, band, flips, text, notes). `text` is the s6.1 sentence for the (state, R1) cell plus the items the plan says
    the sentence must carry; `notes` are separate lines (supplementary rule 5, rule 2/3) and never alter the sentence."""
    st = tri(main[1], main[2], A.DELTA_AUC)
    state, band = state_of(st)
    band_txt = "幅度在容忍帶內。" if band else ""
    notes = []
    flips = []
    if state == "NEG":
        flips = [L for L, v in sorted(r1.items()) if not (v[0] < 0)]       # rule 1: exactly 0 counts as a flip
        if not flips:
            key = "NEG_ROBUST"
            text = ("**J-train 負斜率對單一 D 強健**。" + band_txt +
                    f"R2（原 6 D、8 seeds）：{fs(r2)}；R3（D∈{{16, 20, 26, 34}}、8 seeds）：{fs(r3)}。"
                    "此處「強健」僅指符號對移除任一單一 D 不變；不含幅度，不含對 σ、任務、設定的推廣。")
        else:
            key = "NEG_DEPENDS"
            text = (f"**J-train 負斜率依賴 D={'、'.join(str(L) for L in flips)}**。" + band_txt +
                    "去掉後的 8 D 子集斜率與區間：" + "；".join(f"去掉 D={L}：{fs(r1[L])}" for L in flips) + "。")
        if ceiling:
            notes.append("附註（補充規則 5，沿用 v2 §5.0 處置 1）：C1 或 C2 成立，結論加註「此任務在此設定下無鑑別力」。")
    elif state == "POS":
        key = "POS"
        text = ("擴充網格上 H1 斜率為**正**，與 v3 J-train 的負向結果方向相反；v3 的負斜率不能推廣到 D≥26。" + band_txt +
                f"v3（6 D、5 seeds）：{fs(v3)}；ext（9 D、8 seeds）：{fs(main)}。")
    elif state == "UNDET":
        key = "UNDET"
        text = "在 9 D、8 seeds 上，H1 斜率**不能判定**；v3 的『有方向（負）』在擴充網格上**未被確認**。"
    else:
        key = "EQUIV"
        text = (f"擴充網格上 FM−MIP 的 AUC 差與 D 無關（等價帶 δ={A.DELTA_AUC}）。v3（6 D、5 seeds）：{fs(v3)}；ext（9 D、8 seeds）：{fs(main)}。")
        if ceiling:
            notes.append("附註（v2 §5.0 處置 1，plan §7 第 1 項）：C1 或 C2 成立，不得把上句讀作「回歸就夠」，此任務在此設定下無鑑別力。")
    return dict(key=key + ("+BAND" if band else ""), state=state, band=band, flips=flips, tri=st, text=text, notes=notes)


def desc_line(name, t):
    """supplementary rule 4: one descriptive sentence, no 'robust' / 'depends' verdict."""
    return (f"{name} 的點估計為{'負' if t[0] < 0 else '正'}，95% 區間{'含' if t[1] <= 0 <= t[2] else '不含'} 0"
            f"（{fs(t)}；三態：{tri(t[1], t[2], A.DELTA_AUC)}）。")


# ---------------------------------------------------------------- selftest (plan s7.6)
def selftest(rows_main, data_dir, n_boot):
    """Feed only main_v3m_jit_* (6 D, 5 seeds). Compare to results/s1/main_v3_summary.json (jit) at full precision and to the
    rounded numbers quoted in the plan (4 decimals)."""
    boots = make_boots(NSEED_V3, n_boot)
    S = tensors(rows_main, OLD_LINKS, NSEED_V3)
    R = analyze_h1(S, OLD_LINKS, boots)
    ref = json.loads((Path(data_dir) / "main_v3_summary.json").read_text())
    jit, ph = ref["jit"], ref["posthoc_alt"]["jit"]
    xs = np.log(OLD_LINKS)
    kk = [j for j, L in enumerate(OLD_LINKS) if L <= 12]
    s12 = sub(R["diff0"], R["diffB"], xs, kk)
    checks = []

    def cmp(name, got, want, dec=4, want_rounded=None):
        got, want = np.atleast_1d(np.asarray(got, float)), np.atleast_1d(np.asarray(want, float))
        exact = bool(np.array_equal(got, want))
        close = bool(np.allclose(got, want, rtol=0, atol=1e-12))
        ok_round = True
        if want_rounded is not None:
            ok_round = bool(np.array_equal(np.round(got, dec), np.round(np.atleast_1d(np.asarray(want_rounded, float)), dec)))
        checks.append(dict(name=name, got=got.tolist(), ref=want.tolist(), exact=exact, close=close, rounded_ok=ok_round, ok=close and ok_round))
    cmp("H1 B 斜率與區間（vs main_v3_summary.json jit.auc；vs plan −0.0242 [−0.0460, −0.0015]）", R["auc"], jit["auc"], want_rounded=V3_PUBLISHED["auc"])
    cmp("H1 A（ln N90 比）斜率與區間（輔助）", R["n90"], jit["n90"])
    for L in OLD_LINKS:
        cmp(f"去掉 D={L} 的 5-D 斜率（vs posthoc_alt.jit.leave_one_D_out_slope；plan {V3_PUBLISHED['loo'][L]:+.4f}）", R["loo"][L][0],
            ph["leave_one_D_out_slope"][str(L)], want_rounded=V3_PUBLISHED["loo"][L])
    cmp("二次項係數與區間（vs posthoc_alt.jit.quad；plan −0.0486 [−0.0806, −0.0143]）",
        R["quad"]["quad"], ph["quad"], want_rounded=V3_PUBLISHED["quad"])
    cmp("D≤12 線性斜率與區間（vs posthoc_alt.jit.slope_Dle12）", s12, ph["slope_Dle12"])
    cmp("C1/C2/C3（vs jit）", [R["C1"], R["C2"], R["C3"]], [jit["C1"], jit["C2"], jit["C3"]])
    ok = all(c["ok"] for c in checks) and R["st_b"] == "有方向（負）"
    return dict(ok=bool(ok), all_exact=bool(all(c["exact"] for c in checks)), checks=checks, R=R)


# ---------------------------------------------------------------- post-hoc additions (NOT frozen; reuse existing draws, never touch the main rng stream)
def jitter_spread(links):
    """End-effector spread of the J-train start (sigma 0.02 per joint, mode 'full'), 4000 draws, seed 1: per-axis RMS std and radial RMS std."""
    from dpm import arm
    out = []
    for L in links:
        e = arm.fk(arm.jitter_q0(L, 4000, 1, 0.02, "full"))
        assert e.shape == (4000, 2)
        v = e.var(0)
        out.append((float(np.sqrt(v.mean())), float(np.sqrt(v.sum()))))
    return out


def post_hoc(R, S, MMD, links):
    """Everything in the 'post-hoc, not frozen' section. Uses R['diffB'] (the main bootstrap draws) and no new random numbers."""
    nl, nseed = len(links), S.shape[-1]
    X, diff0, diffB, P0 = R["X"], R["diff0"], R["diffB"], R["P0"]
    PH = dict(links=list(links))
    ci = [pct(diffB[:, j]) for j in range(nl)]
    pos = []
    for s in range(nseed):
        p = pack(S, np.array([s]), nl)
        pos.append((p["auc"][iF] - p["auc"][iM]) > 0)
    PH["perD"] = [dict(D=L, diff=float(diff0[j]), lo=ci[j][0], hi=ci[j][1], npos=int(np.sum([q[j] for q in pos]))) for j, L in enumerate(links)]
    kle = [j for j, L in enumerate(links) if L <= 12]
    kge = [j for j, L in enumerate(links) if L >= 16]
    PH["slope_le12"], PH["slope_ge16"] = sub(diff0, diffB, X, kle), sub(diff0, diffB, X, kge)
    PH["n_le12"], PH["n_ge16"] = len(kle), len(kge)
    A1 = np.stack([np.ones(nl), X], 1)
    c1 = np.linalg.lstsq(A1, diff0, rcond=None)[0]
    sse1 = float(((diff0 - A1 @ c1) ** 2).sum())
    sst = float(((diff0 - diff0.mean()) ** 2).sum())
    hx = X[links.index(12)]
    A2 = np.stack([np.ones(nl), X, np.maximum(0.0, X - hx)], 1)           # continuous hinge in ln D, knot at D=12
    c2 = np.linalg.lstsq(A2, diff0, rcond=None)[0]
    PH["sse_line"], PH["r2_line"] = sse1, 1 - sse1 / sst
    PH["sse_hinge"] = float(((diff0 - A2 @ c2) ** 2).sum())
    zc = None
    for j in range(nl - 1):
        a, b = diff0[j], diff0[j + 1]
        if a > 0 >= b:
            zc = float(links[j] + (links[j + 1] - links[j]) * a / (a - b)); break
    PH["zero_cross"] = zc
    auc = P0["auc"]
    PH["fm_ddpm"] = [float(auc[iF, j] - auc[iD, j]) for j in range(nl)]
    PH["jit"] = jitter_spread(links)
    # per-n FM / MIP probe middle (seed mean) and per-n mean over D
    # (filled by caller from H2['mid_mean'])
    # Y confound: per-method Spearman of D against success and against -MMD (9 points each, descriptive)
    Sm = S.mean(-1).mean(-1); Mm = -MMD.mean(-1).mean(-1)                   # [m,l]
    PH["rho_D"] = {m: (float(spearmanr(links, Sm[i]).statistic), float(spearmanr(links, Mm[i]).statistic)) for i, m in enumerate(METHODS)}
    PH["bc_lt_gen"] = bool(((auc[iBC] < auc[iF]) & (auc[iBC] < auc[iD])).all())
    PH["bc_lt_mip"] = bool((auc[iBC] < auc[iM]).all())
    return PH


def posthoc_sentence(PH):
    d = {r["D"]: r for r in PH["perD"]}
    le, ge = [r for r in PH["perD"] if r["D"] <= 12], [r for r in PH["perD"] if r["D"] >= 16]
    dd = dict(zip(PH["links"], PH["fm_ddpm"]))
    fm_mip_lt0 = [r["D"] for r in PH["perD"] if r["diff"] < 0]
    s = ("在 J-train（σ=0.02 逐關節）、四種方法各一組固定設定（24000 步、取樣 20 步）下："
         f"D≤12 的 AUC_FM − AUC_MIP 為 {min(r['diff'] for r in le):+.3f} 到 {max(r['diff'] for r in le):+.3f}（8 seeds 中差>0 的個數 "
         f"{'、'.join(str(r['npos']) for r in le)}）；D≥16 為 " + "、".join(f"D={r['D']}：{r['diff']:+.3f}（{r['npos']}/8）" for r in ge) +
         f"；D=26、34 的差為 {d[26]['diff']:+.3f}、{d[34]['diff']:+.3f}（95% 區間 [{d[26]['lo']:+.3f}, {d[26]['hi']:+.3f}]、[{d[34]['lo']:+.3f}, {d[34]['hi']:+.3f}]），"
         f"AUC_FM − AUC_DDPM-v 在 D=26、34 為 {dd[26]:+.3f}、{dd[34]:+.3f}。AUC_FM − AUC_MIP 為負的 D：{fm_mip_lt0 if fm_mip_lt0 else '無'}。"
         "**原因未分離；新 D（16、26、34）未調參；** ")
    s += ("回歸代表只有 MIP 優於生成式（FM、DDPM-v）；BC-MLP 在全部 D 的 AUC 都低於 MIP 與兩個生成式。" if PH["bc_lt_gen"] and PH["bc_lt_mip"]
          else "回歸代表只有 MIP 優於生成式；BC-MLP 的 AUC 未在全部 D 低於生成式（見 §7 表）。")
    return s


def render_posthoc(W, PH, R, H2):
    links = PH["links"]
    W("\n## 2A. 事後、非凍結：分段與逐 D 描述（本次新增；不改 §1 主判定與 §2 判讀句）\n")
    W("本節所有數字由程式從資料算出，**不是 plan 事前寫定的分析**，不得改寫 §2 的判讀句。逐 D 的區間使用 §1 主 bootstrap 的同一組抽樣（未多抽）。"
      "動機：R1 只逐一去掉單一 D，看不到整段 D 一起撐住負斜率的情況；下列結果顯示負斜率來自 D≥16，D≤12 區間含 0。\n")
    W("| D | AUC_FM − AUC_MIP | 95% CI（主 bootstrap 同一組抽樣） | 8 seeds 中差>0 的個數 |\n|---|---|---|---|")
    for r in PH["perD"]:
        W(f"| {r['D']} | {r['diff']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['npos']}/8 |")
    W("")
    le, ge = PH["slope_le12"], PH["slope_ge16"]
    W(f"- D≤12（{PH['n_le12']} 點、8 seeds）斜率：{fs(le)}（區間{'含' if le[1] <= 0 <= le[2] else '不含'} 0）。")
    W(f"- D≥16（{PH['n_ge16']} 點、8 seeds）斜率：{fs(ge)}（區間{'含' if ge[1] <= 0 <= ge[2] else '不含'} 0）。")
    W(f"- 單一直線（9 D、對 ln D）：SSE = {PH['sse_line']:.4f}，R² = {PH['r2_line']:.3f}；折點在 D=12 的連續分段直線（ln D 上的 hinge，折點固定在 D=12，3 個係數）：SSE = {PH['sse_hinge']:.4f}"
      f"（單一直線為其 {PH['sse_line'] / PH['sse_hinge']:.1f} 倍）。折點位置是看過資料後選的，只作描述，未做模型選擇檢定。")
    zc = PH["zero_cross"]
    W(f"- AUC_FM − AUC_MIP 由正轉負的線性內插過零點（對 D 線性內插相鄰兩個 D 的點估計）：{'D ≈ %.1f' % zc if zc is not None else '無過零點'}。")
    W("- AUC_FM − AUC_DDPM-v（逐 D；描述）：" + "，".join(f"D={L_}: {v:+.3f}" for L_, v in zip(links, PH["fm_ddpm"])) + "。")
    W("\n**保守摘要（事後；措辭與數字由程式帶入）**：" + posthoc_sentence(PH))


# ---------------------------------------------------------------- report
def plan_s9():
    """Verbatim lines of docs/ANALYSIS_PLAN_v3_ext.md s9 (the numbered items 1-9)."""
    txt = (ROOT / "docs/ANALYSIS_PLAN_v3_ext.md").read_text().split("\n")
    i = next(k for k, l in enumerate(txt) if l.startswith("## 9. "))
    j = next(k for k in range(i + 1, len(txt)) if txt[k].startswith("## "))
    items = [l for l in txt[i + 1:j] if l.strip()]
    assert len(items) == 9 and all(l.startswith(f"{k + 1}. ") for k, l in enumerate(items)), items
    return items


def f3(x):
    return A.f3(x)


def nstr(P0, i, j):
    fl = P0["flag"][i, j]
    return "≤10" if fl == "L" else ">3200" if fl == "R" else f"{P0['n90'][i, j]:.0f}"


INTERPRETATIONS = [
    "R5 的 bootstrap（plan §6 說 R1–R4 用同一組抽樣，R5 只說 3 個 seeds、組合很少）：從 seed_idx {5,6,7} 有放回抽 3 個，2000 次，隨機種子同為 20261030（獨立的亂數流，不是主 bootstrap 的子集）。R5 的其餘計算同主判定。",
    "R2、R3、R1 的 AUC 差：每個 D 的 AUC 只由該 D 的 s̄ 決定，所以直接取 9 D 計算結果的對應欄位（同一組 seed 重抽索引），斜率與區間再對子集的 D 做 OLS。",
    "§6.1 的句子由 tri() 的輸出分類：『方向存在（負／正），幅度在容忍帶內』併入『有方向（負／正）』並在句後加『幅度在容忍帶內。』；R1 判號只用於『有方向（負）』列（plan 表格）；R1 的符號比較對象是『點估計 < 0』，不是『與主判定同號』。",
    "§6.1 表格的句子之外，『必須並列／附上』的項目（R2、R3 的點估計與區間；翻號子集的斜率與區間；v3 的結果）接在句子之後同一段內輸出；補充規則 5 的 C1/C2 加註另列為『附註』行，不改句子。",
    "補充規則 5 只寫了『有方向（負）且 C1 或 C2』；『與 D 無關（等價）且 C1 或 C2』依 §7 第 1 項（C1/C2 觸發時不得寫『與 D 無關』『回歸就夠』）另加附註行，句子本身不改。其餘組合（正、不能判定）不加附註，C1–C3 仍在 §4 表中如實列出。",
    "C3 的口徑沿用 analyze_s1a／analyze_v3：4 方法 × 9 D = 36 格為判定，另列 FM+MIP（18 格）。",
    "H2 的 Δ：沿用 analyze_v3，5 個 n 等權平均為主、逐 n 另列；plan §7 只要求 Δ 斜率與區間（描述性），所以不輸出 v2/v3 的『多模態重要／被閉環吸收』三分判讀，也不輸出閉環 FM−MIP 的『有差』判定。",
    "Y 線：單位 (方法, D)，seed 與 5 個 n 平均，4×9 = 36 對；沿用 v2 §6 的平手規則並報告 ρ 與 bootstrap 單邊 95% 上下界，plan §7 把它定為描述性，所以不輸出『控制不能只看分布品質／開環可預測閉環』判讀，也不輸出 120/180 對的補充版本。",
    "預期檔名：plan §4 寫 tag 為 ext_jit_<method>_{newD,s57}，方法名取 runner 的 method 欄位（BC-MLP、MIP、Diffusion、FlowMatching），即 ext_jit_FlowMatching_newD.jsonl 等；缺任一檔就停止。輸出檔名依任務指示為 ext_report.md／ext_summary.json（plan §11 寫 main_v3_ext_report.md，以任務指示為準）。",
    "完整性：另外要求每個來源檔只含它該有的格（main＝舊 D×seed 0–4、s57＝舊 D×seed 5–7、newD＝新 D×seed 0–7），而不只是總數對；ext 列 git_sha 必須是非空字串且 git_dirty 必須是 False，但允許不同 job 有不同 sha（只記錄）；main_v3m 列沒有這兩欄是預期的，只記錄。",
    "expert 成功率任一 D 最小值 < 0.98 視為完整性失敗並停止（plan §3：該 D 作廢、問使用者）。",
    "bootstrap 的亂數流：9D×8 seeds 用 np.random.default_rng(20261030) 依序抽 2000 組、每組 integers(0, 8, 8)；selftest 用同樣的種子與 integers(0, 5, 5)（與 analyze_v3 相同的流，所以逐位重現）。",
    "二次項：np.polyfit(ln D − 均值, 差, 2)，二次項與一次項係數各自取 bootstrap percentile 區間（與 analyze_v3 posthoc_alt 同法）；不套 δ。",
]


def report(R, H2, Y, V3, SENT, rows, info, st, boots_n, R5, R2, R3, out_figs, PH=None):
    L = []
    W = L.append
    S, P0 = R["S"], R["P0"]
    links = R["links"]
    nl = len(links)
    W("# 第一平台擴充分析報告（J-train，9 D × 8 seeds）\n")
    W(provenance.footer() + "\n")
    W(f"判定規則全部取自 `docs/ANALYSIS_PLAN_v3_ext.md`（tag `{PLAN_TAG}`）及其引用的 v2／v3 計畫；統計函式與常數 import 自 `scripts/analyze_s1a.py`（未修改）。"
      "補遺屬事後、驗證性（plan §0）：9D 斜率與 v3 的 6D 斜率共用 600 格，不獨立。文中『plan §』指 v3-ext 計畫。\n")
    W("## 0. 資料來源與完整性（plan §5、§7 第 5 項）\n")
    W("| 來源 | 檔案 | 內容 | 列數 | git_sha | git_dirty | 沒有 git 欄位的列 |\n|---|---|---|---|---|---|---|")
    desc = dict(main="舊 6 D × seed_idx 0–4（v3 主掃描加 `--mmd` 重跑）", s57="舊 6 D × seed_idx 5–7", newD="新 3 D（16、26、34）× seed_idx 0–7")
    pat = dict(main="main_v3m_jit_<method>.jsonl", s57="ext_jit_<method>_s57.jsonl", newD="ext_jit_<method>_newD.jsonl")
    for src in ("main", "s57", "newD"):
        p = info["provenance"][src]
        shas = "、".join(f"{(k or 'None')[:10]}×{v}" for k, v in sorted(p["git_sha"].items(), key=lambda kv: str(kv[0])))
        W(f"| {src} | `{pat[src]}`（4 方法） | {desc[src]} | {p['rows']} | {shas} | {p['git_dirty']} | {p['rows_without_git_fields']} |")
    W(f"\n- 合併 {len(rows)} 列（預期 1440）；每個 (方法, D, n) 恰有 seed_idx 0–7 各一個，無重複、無缺格、無多餘 -> 通過（不通過時程式在此停止）。")
    W("- `main_v3m_jit_*` 早於 provenance 機制，沒有 `git_sha`／`git_dirty` 欄位，照實記錄（plan §7 第 5 項）；ext 列全部有 git_sha 且 git_dirty=False。")
    W("- 設定欄位（BC-MLP B、MIP A、DDPM-v D、FM D）、J-train 旗標、bar_half 0.16、T 60、steps 24000、eval_eps 100、probe_n 1000、device cuda、有 mmd、seed 對應（140000／140500／240000+i）-> 通過。")
    W(f"- expert 成功率最小值 {info['expert_min']:.2f}（門檻 {EXPERT_GATE}）；各 D 最小值：" + "，".join(f"D={L_}: {v:.2f}" for L_, v in info["expert_min_by_D"].items()) + "。")
    W(f"- bootstrap：{boots_n} 次 percentile 95%，同時重抽 seed_idx（從 0–7 有放回抽 8 個，同一組抽樣套用到所有 D、方法、n），隨機種子 {A.SEED_BASE}。\n")
    if not st["checks"]:
        W("**selftest：略過（`--skip_selftest`，僅供單元測試用的合成資料；正式報告不會有這一行）。**\n")
    else:
        W("**selftest（plan §7 第 6 項；先於任何 ext 列的分析）**：" + ("通過" if st["ok"] else "**未通過**") +
          f"；與 `main_v3_summary.json` 逐位相等：{'是' if st['all_exact'] else '否（見下，但在 1e-12 與報告小數位內一致）'}。\n")
    W("| 檢查 | 重現值 | 對照值 | 逐位相等 | 小數位一致 |\n|---|---|---|---|---|")
    for c in st["checks"]:
        W(f"| {c['name']} | {', '.join(f'{v:+.6f}' if isinstance(v, float) else str(v) for v in c['got'])} | {', '.join(f'{v:+.6f}' if isinstance(v, float) else str(v) for v in c['ref'])} | {'是' if c['exact'] else '否'} | {'是' if c['rounded_ok'] else '否'} |")
    # ---------------- 1 main
    sa, la, ha = R["auc"]
    W("\n## 1. 主判定：H1 判定量 B（plan §5）\n")
    W("B ＝ AUC_FM − AUC_MIP 對 ln D 的 OLS 斜率；AUC 為 s̄(n) 對 log2(n) 的梯形積分除以 log2(3200/10)，s̄ 截在 [0,1]。9 D、8 seeds。\n")
    W("| 判定量 | 斜率（每 ln D） | 95% CI | δ | 三態（v2 §5.0） | CI 全寬 ÷ δ |\n|---|---|---|---|---|---|")
    W(f"| **B（主）：AUC_FM − AUC_MIP** | {sa:+.4f} | [{la:+.4f}, {ha:+.4f}] | {A.DELTA_AUC} | {R['st_b']} | {R['width'] / A.DELTA_AUC:.2f} |")
    sn, ln_, hn = R["n90"]
    W(f"| A（輔助）：ln(N90_FM/N90_MIP) | {sn:+.4f} | [{ln_:+.4f}, {hn:+.4f}] | {A.DELTA_N90} | {R['st_a']}（{'有設限，依 v2 §5 設限退路降為輔助，以 B 為準' if R['n_cens'] else '無設限'}） | |")
    sd_, ld, hd = R["ddpm_mip"]
    W(f"| 輔助（分開報告，不設判定）：AUC_DDPM − AUC_MIP | {sd_:+.4f} | [{ld:+.4f}, {hd:+.4f}] | {A.DELTA_AUC} | {tri(ld, hd, A.DELTA_AUC)} | {(hd - ld) / A.DELTA_AUC:.2f} |")
    if R["n_cens"] == R["n_all"] or abs(sn) < 1e-9:
        W("\n注意：N90 幾乎全部設限時，ln(N90 比) 只由設限運算值（10 與 3200）決定，A 的斜率與區間（含恆為 0 的退化情形）不含資訊；依 v2 §5 設限退路以 B 為準，A 的三態不可讀作『與 D 無關』的證據。")
    W("\n（plan §8：實際全寬 ÷ δ 只作檢定力的交代，不改句型。）\n")
    W("## 2. 判讀句型（plan §6.1；由程式依規則選句，未改寫）\n")
    W(f"主判定三態：**{SENT['tri']}**（類別 `{SENT['key']}`）；R1 翻號的 D：{SENT['flips'] if SENT['state'] == 'NEG' else '（此列不使用 R1）'}。\n")
    W("> " + SENT["text"] + "\n")
    for n_ in SENT["notes"]:
        W(f"- {n_}")
    W("\n**並列 v3（J-train，6 D、5 seeds，`main_v3m_jit_*` 在同一程式內重算）**：" + f"B 斜率 {fs(V3['auc'])}，三態 {V3['st_b']}；去掉 D=20 的 5-D 斜率 {fs(V3['loo'][20])}（只剩 D≤12）。")
    if PH is not None:
        render_posthoc(W, PH, R, H2)
    # ---------------- 3 robustness
    W("\n## 3. 強健性 R1–R5（plan §6；R1–R4 用同一組 bootstrap 抽樣）\n")
    W("### R1 逐一去掉一個 D（9 個 8-D OLS；符號依點估計判定，區間只報告）\n")
    W("| 去掉的 D | 剩下的 D | 斜率 | 95% CI | 點估計 < 0？ |\n|---|---|---|---|---|")
    for j, L_ in enumerate(links):
        v = R["loo"][L_]
        W(f"| {L_} | {[x for x in links if x != L_]} | {v[0]:+.4f} | [{v[1]:+.4f}, {v[2]:+.4f}] | {'是' if v[0] < 0 else '否（翻號或為 0）'} |")
    flips_all = [L_ for L_, v in R["loo"].items() if not (v[0] < 0)]
    W(f"\n- 與 9D 主判定符號相比，翻號的 D（點估計 ≥ 0，規則 1）：{flips_all if flips_all else '無'}。")
    W(f"- 補充規則 2：去掉 D=20 的 8 D 斜率 ＝ {fs(R['loo'][20])}（D∈{[x for x in links if x != 20]}）。")
    W("- 補充規則 3：此條目**含**新 D（16、26、34）的資訊，與 v3 事後分析的『去掉 D=20』（只剩 D≤12，+0.0163）不同。")
    W("\n### R2–R5\n")
    W("| # | 內容 | 斜率 | 95% CI | 三態 |\n|---|---|---|---|---|")
    W(f"| R2 | 只用原 6 D、8 seeds（D={OLD_LINKS}） | {R2[0]:+.4f} | [{R2[1]:+.4f}, {R2[2]:+.4f}] | {tri(R2[1], R2[2], A.DELTA_AUC)} |")
    W(f"| （並列）v3 | 原 6 D、5 seeds | {V3['auc'][0]:+.4f} | [{V3['auc'][1]:+.4f}, {V3['auc'][2]:+.4f}] | {V3['st_b']} |")
    W(f"| R3 | 只用 D={HIGH_LINKS}、8 seeds（高 D 端；4 個點） | {R3[0]:+.4f} | [{R3[1]:+.4f}, {R3[2]:+.4f}] | {tri(R3[1], R3[2], A.DELTA_AUC)} |")
    q = R["quad"]
    W(f"| R4 二次項 | 9 D、8 seeds：差 ~ 1 + (ln D − 均值) + (ln D − 均值)² | 二次項 {q['quad'][0]:+.4f} | [{q['quad'][1]:+.4f}, {q['quad'][2]:+.4f}] | 不套 δ |")
    W(f"| R4 一次項 | 同上 | 一次項 {q['lin'][0]:+.4f} | [{q['lin'][1]:+.4f}, {q['lin'][2]:+.4f}] | 不套 δ |")
    W(f"| R5 | 原 6 D、只用新 seeds 5–7（3 seeds；bootstrap 組合很少，只當描述；對 v3 近似獨立的重現） | {R5[0]:+.4f} | [{R5[1]:+.4f}, {R5[2]:+.4f}] | {tri(R5[1], R5[2], A.DELTA_AUC)} |")
    W("\n描述（補充規則 4；不給『強健』或『依賴』判語）：")
    W(f"- {desc_line('R2', R2)}")
    W(f"- {desc_line('R3', R3)}")
    W(f"- {desc_line('R5', R5)}")
    W(f"- R4：二次項點估計為{'負' if q['quad'][0] < 0 else '正'}，95% 區間{'含' if q['quad'][1] <= 0 <= q['quad'][2] else '不含'} 0；一次項點估計為{'負' if q['lin'][0] < 0 else '正'}，區間{'含' if q['lin'][1] <= 0 <= q['lin'][2] else '不含'} 0。")
    # ---------------- 4 C
    W("\n## 4. 天花板類別 C1–C3（plan §7 第 1 項；v2 §5.0、v3 §4；描述性，不新增門檻）\n")
    W("| 類別 | 條件 | 觀察值 | 成立？ |\n|---|---|---|---|")
    W(f"| C1 | 每個 D 的 FM 與 MIP AUC 都 >{A.C1_AUC} | 最小 AUC = {R['c1_min']:.3f} | **{'成立' if R['C1'] else '不成立'}** |")
    W(f"| C2 | AUC 斜率 95% 區間寬 > 4δ = {A.C2_WIDTH_MULT * A.DELTA_AUC:.4f} | 寬 = {R['width']:.4f} | **{'成立' if R['C2'] else '不成立'}** |")
    W(f"| C3 | 超過一半 (D, 方法) 格子的 N90 設限 | {R['n_cens']}/{R['n_all']} 格（只看 FM+MIP：{R['n_cens_fm_mip']}/{2 * nl}） | **{'成立' if R['C3'] else '不成立'}** |")
    W("\nC1 或 C2 成立時，H1 措辭受 v2 §5.0 處置 1 限制（不得寫『與 D 無關』『回歸就夠』）；C1–C3 是設定的後果，不是方法優劣的結論（v3 §4 補充 6）。" + f"本次 C1 或 C2：{'成立' if (R['C1'] or R['C2']) else '未觸發'}。")
    # ---------------- 5 H2
    W("\n## 5. H2：開環探針 middle（描述性，不是主判定；plan §7 第 2 項）\n")
    W("Δ = middle(MIP) − middle(FM)，5 個 n 等權平均為主、逐 n 另列；探針用名義起點（v3 §4 補充 1）。**J-train 探針解讀限制（v3 §4 補充 3）**：探針固定在名義起點（無抖動），訓練與評估起點卻帶 σ=0.02 抖動；"
      "探針量到的是『對稱 obs 上取樣是否分兩束』，不是『抖動起點下閉環是否選邊』。\n")
    W("| D | middle(MIP) | middle(FM) | Δ（5 n 平均） | Δ 95% CI |\n|---|---|---|---|---|")
    mm = H2["mid_mean"]
    for j, L_ in enumerate(links):
        lo, hi = H2["d_ci"][j]
        W(f"| {L_} | {mm[iM, j].mean():.3f} | {mm[iF, j].mean():.3f} | {H2['d_full'][j]:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    dp, lp, hp = H2["d_pool"]
    ds, ls_, hs_ = H2["d_slope"]
    W(f"\n跨 D 合併（9 D 等權）：Δ = {dp:+.3f}，95% CI [{lp:+.3f}, {hp:+.3f}]。Δ 對 ln D 的斜率：{ds:+.4f}，95% CI [{ls_:+.4f}, {hs_:+.4f}]，δ_H2={A.DELTA_H2} -> {H2['st_h2slope']}（描述性）。")
    W("\n逐 n 的 Δ（seed 平均；最後兩欄為跨 D 平均與 95% CI）：\n")
    W("| n | " + " | ".join(f"D={L_}" for L_ in links) + " | 跨 D 平均 | 95% CI |\n|---|" + "---|" * (nl + 2))
    for p in H2["per_n"]:
        W(f"| {p['n']} | " + " | ".join(f"{v:+.2f}" for v in p["d_by_D"]) + f" | {p['d_mean']:+.3f} | [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] |")
    if PH is not None:
        W("\n**事後註記（本次新增，非凍結；M4）**：上表「Δ（5 n 平均）」與 middle(FM) 是 5 個 n 的等權平均，會被 n=10、50 主導（FM 在小 n 尚未學好）。"
          "下表逐 n 列 FM 的 middle（seed 平均）；n 大時 FM middle 很小，故 5 n 平均**不能**讀成『FM 在高 D 平均化』。\n")
        W("| n | " + " | ".join(f"D={L_}" for L_ in links) + " |\n|---|" + "---|" * nl)
        for k, n_ in enumerate(GRID):
            W(f"| {n_} | " + " | ".join(f"{mm[iF, j, k]:.3f}" for j in range(nl)) + " |")
        W("| 5 n 平均 | " + " | ".join(f"{mm[iF, j].mean():.3f}" for j in range(nl)) + " |")
    W("\n探針 never／top+bottom（v2 §4.2；格內為 never／top+bottom，5 n × seed 平均；middle＋top＋bottom＋never = 1；**必須一併報告**）：\n")
    W("| 方法 | " + " | ".join(f"D={L_}" for L_ in links) + " |\n|---|" + "---|" * nl)
    for i, m in enumerate(METHODS):
        W(f"| {LABEL[m]} | " + " | ".join(f"{H2['never'][i, j]:.2f}/{H2['tb'][i, j]:.2f}" for j in range(nl)) + " |")
    W("\n注意：MIP 在 n=10、50 的 middle 每格只取 0／1（v3 報告 §8.1；plan §9 第 8 條），Δ 斜率受其影響。")
    # ---------------- 6 Y
    W("\n## 6. Y 線：−MMD 與成功率的 Spearman（描述性；plan §7 第 3 項）\n")
    W(f"配對 = (方法, D)，對 seed 與 5 個 n 平均，4×{nl} = {Y['npairs']} 對（最少 {A.Y_MIN_PAIRS}：{'滿足' if Y['enough'] else '不足'}）。平手檢查（v2 §6）：成功率（三位小數）最大相同值群組 {Y['tie_s']}，"
      f"−MMD 最大群組 {Y['tie_m']}，門檻 {A.Y_TIE_FRAC:.0%}×{Y['npairs']} = {Y['thr']:.1f} -> {'ρ 不適用（僅參考）' if Y['na'] else '可用'}。")
    W(f"Spearman ρ = {Y['rho']:+.3f}；seed 重抽單邊 95% 上界 {Y['ub']:+.3f}、下界 {Y['lb']:+.3f}。（plan §7 把 Y 線定為描述性，本報告不輸出判讀句。）")
    if PH is not None:
        W("\n事後註記（本次新增，非凍結）：ρ 同時受『方法』與『D』兩個軸影響（36 對來自 4 方法 × 9 D），不能讀成分布品質預測控制成功。"
          "逐方法、9 個 D 的 Spearman（描述性，不輸出判讀）：" +
          "；".join(f"{LABEL[m]}：成功率對 D {PH['rho_D'][m][0]:+.2f}、−MMD 對 D {PH['rho_D'][m][1]:+.2f}" for m in METHODS) + "。")
    # ---------------- 7 per D
    W("\n## 7. 逐 D 描述（plan §7 第 4 項）\n")
    W("s̄ ＝ seed 平均正規化成功率；N90 旗標 `≤10` 左設限、`>3200` 右設限。\n")
    W("| D | 方法 | " + " | ".join(f"n={n}" for n in GRID) + " | AUC | N90 |\n|---|---|" + "---|" * (len(GRID) + 2))
    for j, L_ in enumerate(links):
        for i, m in enumerate(METHODS):
            W(f"| {L_} | {LABEL[m]} | " + " | ".join(f3(v) for v in P0["sb"][i, j]) + f" | {P0['auc'][i, j]:.3f} | {nstr(P0, i, j)} |")
    W("\n| D | AUC_FM − AUC_MIP | AUC_DDPM − AUC_MIP | AUC_BC − AUC_MIP | N90_FM | N90_MIP |\n|---|---|---|---|---|---|")
    for j, L_ in enumerate(links):
        W(f"| {L_} | {P0['auc'][iF, j] - P0['auc'][iM, j]:+.3f} | {P0['auc'][iD, j] - P0['auc'][iM, j]:+.3f} | {P0['auc'][iBC, j] - P0['auc'][iM, j]:+.3f} | {nstr(P0, iF, j)} | {nstr(P0, iM, j)} |")
    for f in out_figs:
        W(f"\n- 圖：`{f}`")
    # ---------------- 8 limits / interpretations
    W("\n## 8. 限制（plan §9 第 1–9 條逐字貼回；v3 §6 的 15 條全部沿用）\n")
    for ln in plan_s9():
        W(ln)
        if ln.startswith("7. "):
            W("   - 〔本報告註記，非 plan 原文〕實際重現為 5 格（含 n=800），不是上文的 4 格。")
    if PH is not None:
        W("\n- **本次新增，非 plan §9**：σ=0.02 是加在每個關節上，起點末端散布因此隨 D 放大；"
          "J-train 起點（`dpm.arm.jitter_q0(D, 4000, 1, 0.02, 'full')` 再過 `dpm.arm.fk`，固定 seed，母體 std，ddof=0）末端位置 (x, y) 的散布如下。"
          "「每軸 RMS std」＝ sqrt(mean(var_x, var_y))；「徑向 RMS」＝ sqrt(var_x + var_y)（兩者差 √2）。\n")
        W("| D | " + " | ".join(str(L_) for L_ in links) + " |\n|---|" + "---|" * nl)
        W("| 每軸 RMS std | " + " | ".join(f"{a_:.4f}" for a_, _ in PH["jit"]) + " |")
        W("| 徑向 RMS | " + " | ".join(f"{b_:.4f}" for _, b_ in PH["jit"]) + " |")
        W(f"\n  末端散布從 D={links[0]} 到 D={links[-1]} 放大 {PH['jit'][-1][1] / PH['jit'][0][1]:.2f} 倍，且隨 D 單調"
          f"（{'是' if all(PH['jit'][i][1] < PH['jit'][i + 1][1] for i in range(nl - 1)) else '否'}）。"
          "在此資料中 D 與有效起點抖動完全共線（每個 D 只有一個 σ），B 對 D 的斜率同時含『D』與『任務空間抖動』兩個因子，現有資料分不開。")
    W("\n## 9. 計畫未涵蓋、由本分析在看資料前定下的詮釋\n")
    for t in INTERPRETATIONS:
        W(f"- {t}")
    W("\n" + provenance.footer())
    return "\n".join(L) + "\n"


def figures(R, out_dir, PH=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"BC-MLP": "#7f7f7f", "MIP": "#d95f02", "Diffusion": "#1b9e77", "FlowMatching": "#3366cc"}
    links = R["links"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    P0 = R["P0"]
    for i, m in enumerate(METHODS):
        axs[0].plot(links, P0["auc"][i], "-o", color=COL[m], label=LABEL[m])
    axs[0].set_xscale("log"); axs[0].set_xticks(links); axs[0].set_xticklabels(links); axs[0].minorticks_off()
    axs[0].set_xlabel("D (n_links)"); axs[0].set_ylabel("AUC over demo grid"); axs[0].set_ylim(-0.02, 1.02); axs[0].legend(fontsize=8)
    axs[0].set_title("AUC vs D (9 D, 8 seeds)", fontsize=10)
    lo, hi = np.percentile(R["diffB"], 2.5, 0), np.percentile(R["diffB"], 97.5, 0)
    axs[1].plot(links, R["diff0"], "-o", color="#3366cc"); axs[1].fill_between(links, lo, hi, color="#3366cc", alpha=0.15)
    xs = np.log(links); axs[1].plot(links, R["diff0"].mean() + R["auc"][0] * (xs - xs.mean()), "--", color="k", lw=1)
    axs[1].axhline(0, color="gray", lw=0.6); axs[1].set_xscale("log"); axs[1].set_xticks(links); axs[1].set_xticklabels(links); axs[1].minorticks_off()
    axs[1].set_xlabel("D (n_links)"); axs[1].set_ylabel("AUC(FM) - AUC(MIP)")
    ttl = f"H1 B slope {R['auc'][0]:+.3f} [{R['auc'][1]:+.3f},{R['auc'][2]:+.3f}]"
    if PH is not None:
        ttl += f"\nsingle-line R2={PH['r2_line']:.2f} (post-hoc)"
        if PH["zero_cross"] is not None:
            axs[1].axvline(PH["zero_cross"], color="#d95f02", ls=":", lw=1)
            axs[1].annotate(f"linear-interp zero\nD~{PH['zero_cross']:.1f} (post-hoc)", (PH["zero_cross"], axs[1].get_ylim()[1]), fontsize=7,
                            xytext=(3, -22), textcoords="offset points", color="#d95f02")
    axs[1].set_title(ttl, fontsize=9)
    fig.tight_layout(); p = Path(out_dir) / "ext_fig1_auc_vs_D.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return [p.name]


# ---------------------------------------------------------------- main
def run(data_dir, out_dir, n_boot, selftest_only=False, no_figs=False, skip_selftest=False):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if selftest_only:
        rows = load_all(data_dir, srcs=("main",))
        problems, info = integrity(rows, srcs=("main",))
        if problems:
            raise DataError("main_v3m_jit_* 完整性不符：\n  " + "\n  ".join(problems))
        st = selftest(rows, data_dir, n_boot)
        return st, None
    rows = load_all(data_dir)
    problems, info = integrity(rows)
    if problems:
        raise DataError("完整性檢查失敗，停止（不做部分分析）：\n  " + "\n  ".join(problems))
    if skip_selftest:    # unit tests on synthetic data only
        st = dict(ok=True, all_exact=False, checks=[], R=None)
    else:
        st = selftest([r for r in rows if r["_src"] == "main"], data_dir, n_boot)
        if not st["ok"]:
            raise DataError("selftest 未通過：程式沒有重現 v3 的 J-train 數字，停止，不分析 ext 資料。")
    links = ALL_LINKS
    S = tensors(rows, links, NSEED_EXT)
    MID, MMD = tensors(rows, links, NSEED_EXT, "probe_mid"), tensors(rows, links, NSEED_EXT, "mmd")
    NEV = tensors(rows, links, NSEED_EXT, "probe_never")
    TB = tensors(rows, links, NSEED_EXT, "probe_top") + tensors(rows, links, NSEED_EXT, "probe_bottom")
    boots = make_boots(NSEED_EXT, n_boot)
    R = analyze_h1(S, links, boots)
    R["S"] = S
    X = R["X"]
    old_k = [links.index(L) for L in OLD_LINKS]
    high_k = [links.index(L) for L in HIGH_LINKS]
    R2 = sub(R["diff0"], R["diffB"], X, old_k)
    R3 = sub(R["diff0"], R["diffB"], X, high_k)
    # R5: old 6 D, seed_idx 5-7 only, bootstrap 3-of-{5,6,7} (own stream, same seed)
    boots5 = make_boots(3, n_boot, lo=5)
    P50 = pack(S, np.array([5, 6, 7]), len(links))
    d50 = (P50["auc"][iF] - P50["auc"][iM])[old_k]
    d5b = np.array([(lambda p: (p["auc"][iF] - p["auc"][iM])[old_k])(pack(S, b, len(links))) for b in boots5])
    xo = X[old_k]
    R5 = (float(slope(xo, d50)), *pct([slope(xo, d) for d in d5b]))
    H2 = analyze_h2(S, MID, NEV, TB, links, boots)
    Y = analyze_y(S, MMD, boots)
    if skip_selftest:
        V3 = dict(auc=(0.0, -1.0, 1.0), st_b="（selftest 略過）", loo={20: (0.0, -1.0, 1.0)})
    else:
        V3 = dict(auc=st["R"]["auc"], st_b=st["R"]["st_b"], loo=st["R"]["loo"])
    SENT = select_sentence(R["auc"], {L: R["loo"][L] for L in links}, R2, R3, V3["auc"], R["C1"] or R["C2"])
    out_dir.mkdir(parents=True, exist_ok=True)
    PH = post_hoc(R, S, MMD, links)
    figs = [] if no_figs else figures(R, out_dir, PH)
    txt = report(R, H2, Y, V3, SENT, rows, info, st, n_boot, R5, R2, R3, figs, PH)
    if skip_selftest:
        txt = txt.replace("# 第一平台擴充分析報告", "# [測試用，selftest 略過，不是正式報告] 第一平台擴充分析報告", 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ext_report.md").write_text(txt)
    js = dict(meta=provenance.capture(), plan_tag=PLAN_TAG, boot=n_boot, boot_seed=A.SEED_BASE, delta_auc=A.DELTA_AUC,
              selftest=dict(ok=st["ok"], all_exact=st["all_exact"], skipped=bool(skip_selftest),
                            checks=[{k: v for k, v in c.items()} for c in st["checks"]]),
              data=dict(rows=len(rows), expert_min=info["expert_min"], expert_min_by_D={str(k): v for k, v in info["expert_min_by_D"].items()},
                        provenance=info["provenance"], files=[f"{p.name}" for _, _, p in src_files(data_dir)]),
              h1=dict(B=R["auc"], A=R["n90"], st_b=R["st_b"], st_a=R["st_a"], width=R["width"], width_over_delta=R["width"] / A.DELTA_AUC,
                      ddpm_mip=R["ddpm_mip"], C1=R["C1"], C2=R["C2"], C3=R["C3"], c1_min=R["c1_min"]),
              sentence=dict(key=SENT["key"], state=SENT["state"], band=SENT["band"], tri=SENT["tri"], flips=SENT["flips"], text=SENT["text"], notes=SENT["notes"]),
              robustness=dict(R1={str(k): v for k, v in R["loo"].items()}, R2=R2, R3=R3, R4=R["quad"], R5=R5),
              v3=dict(B=V3["auc"], st_b=V3["st_b"], loo20=V3["loo"][20]),
              h2=dict(d_full=H2["d_full"].tolist(), d_ci=H2["d_ci"], d_pool=H2["d_pool"], d_slope=H2["d_slope"], st=H2["st_h2slope"],
                      never=H2["never"].tolist(), top_plus_bottom=H2["tb"].tolist()),
              y=Y, auc=R["P0"]["auc"].tolist(), links=links, posthoc=PH)
    (out_dir / "ext_summary.json").write_text(json.dumps(js, indent=1, default=float))
    return st, dict(report=out_dir / "ext_report.md", sentence=SENT)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=A.BOOT)
    ap.add_argument("--data_dir", default=str(ROOT / "results/s1"))
    ap.add_argument("--out", default=str(ROOT / "results/s1"))
    ap.add_argument("--no_figs", action="store_true")
    ap.add_argument("--skip_selftest", action="store_true", help="unit tests on synthetic data only; the report is stamped as a test report")
    a = ap.parse_args(argv)
    try:
        st, res = run(a.data_dir, a.out, a.boot, selftest_only=a.selftest, no_figs=a.no_figs, skip_selftest=a.skip_selftest)
    except DataError as e:
        print("ERROR:", e, file=sys.stderr)
        return 2
    if a.selftest:
        print("selftest vs main_v3_summary.json (jit) + plan numbers:", "OK" if st["ok"] else "MISMATCH", "| bit-exact:", st["all_exact"])
        for c in st["checks"]:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}][{'exact' if c['exact'] else 'close'}] {c['name']}: got {np.round(c['got'], 6).tolist()} ref {np.round(c['ref'], 6).tolist()}")
        return 0 if st["ok"] else 1
    print("wrote", res["report"], "|", res["sentence"]["key"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
