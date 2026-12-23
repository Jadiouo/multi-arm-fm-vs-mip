"""v3 main-sweep analysis, strictly following docs/ANALYSIS_PLAN_v3.md (tag analysis-plan-v3-frozen), which
inherits all thresholds from docs/ANALYSIS_PLAN.md (v2). Statistics helpers (n90, auc, slope, tri, h1_pack, ...) and
all constants are imported from scripts/analyze_s1a.py WITHOUT modification, so v3 and v2 use the same definitions.
The per-version H1/H2/C/Y block below is a line-by-line port of analyze_s1a.main() (that function is monolithic and
cannot be called); `--selftest` re-runs it on main_a.jsonl and checks it reproduces results/s1/main_a_summary.json.

usage: .venv/bin/python scripts/analyze_v3.py [--boot 2000] [--selftest] [--main_prefix main_v3m]
--main_prefix: main-sweep file prefix (default main_v3m = main_v3 rerun with --mmd; success etc. identical to main_v3, commit 770c5a3).
Outputs: results/s1/main_v3_report.md, results/s1/main_v3_summary.json, results/s1/v3_*.png
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_s1a as A  # noqa: E402
from dpm import provenance  # noqa: E402  (analyze_s1a already put the repo root on sys.path)

ROOT, OUT = A.ROOT, A.ROOT / "results/s1"
METHODS, LABEL, LINKS, GRID, NSEED = A.METHODS, A.LABEL, A.LINKS, A.GRID, A.NSEED
iBC, iM, iD, iF = (METHODS.index(m) for m in ("BC-MLP", "MIP", "Diffusion", "FlowMatching"))
f3, pct, tri, slope = A.f3, A.pct, A.tri, A.slope
X = np.log(LINKS)

# plan v3 section 8 shared settings (lr, act_norm, width); row fields absent => default (1e-3, minmax, 256)
SHARED = {"BC-MLP": (1e-3, "minmax", 512), "MIP": (1e-3, "minmax", 256),
          "Diffusion": (1e-3, "zscore", 512), "FlowMatching": (1e-3, "zscore", 512)}
SENS_MIP_FIXED = (1e-3, "zscore", 256)      # setting C, v3 section 8 (fixed-version own pick for MIP)
EXPERT_GATE = 0.98                          # v3 section 2.2 (J-train gate; reported for both versions)


def row_cfg(r):
    return (r.get("lr", 1e-3), r.get("act_norm", "minmax"), r.get("width", 256))


# ------------------------------------------------------------------ data loading / integrity
MAIN_PREFIX = "main_v3m"


def load_version(ver, mip_file=None):
    rows = []
    for m in METHODS:
        f = OUT / (mip_file if (m == "MIP" and mip_file) else f"{MAIN_PREFIX}_{ver}_{m}.jsonl")
        rows += A.load_rows(f)
    return rows


def integrity(rows, ver, label):
    out = []
    keys = [(r["method"], r["n_links"], r["n_demos"], r["seed_idx"]) for r in rows]
    exp = {(m, l, n, s) for m in METHODS for l in LINKS for n in GRID for s in range(NSEED)}
    ok = True
    def chk(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        out.append(f"- {name}：{detail} -> {'通過' if cond else '**不符**'}")
    chk("列數", len(rows) == 600, f"{len(rows)}（預期 600；每方法 150）")
    chk("重複／缺格／多餘", len(keys) == len(set(keys)) and not (exp - set(keys)) and not (set(keys) - exp),
        f"重複 {len(keys) - len(set(keys))}、缺格 {len(exp - set(keys))}、多餘 {len(set(keys) - exp)}")
    sd = sorted({r["seed"] for r in rows}); ev = sorted({r["eval_seed"] for r in rows}); dm = sorted({r["demo_seed"] for r in rows})
    chk("seed 範圍（v3 section 2.3）", sd == list(range(140000, 140005)) and ev == list(range(140500, 140505)) and dm == list(range(240000, 240005))
        and all(r["seed"] == 140000 + r["seed_idx"] and r["eval_seed"] == 140500 + r["seed_idx"] and r["demo_seed"] == 240000 + r["seed_idx"] for r in rows),
        f"訓練 {sd[0]}–{sd[-1]}、評估 {ev[0]}–{ev[-1]}、示範 {dm[0]}–{dm[-1]}（{len(sd)}/{len(ev)}/{len(dm)} 個值）")
    cfg_txt = []
    for m in METHODS:
        cs = {row_cfg(r) for r in rows if r["method"] == m}
        want = SHARED[m] if m != "MIP" or label != "sens" else SENS_MIP_FIXED
        cfg_txt.append(f"{LABEL[m]} 列設定 {sorted(cs)} 預期 {want}")
        ok &= cs == {want}
    chk("每方法設定（section 8；欄位缺省 = lr 1e-3／minmax／256）", all(row_cfg(r) == (SHARED[r['method']] if not (label == 'sens' and r['method'] == 'MIP') else SENS_MIP_FIXED) for r in rows),
        "；".join(cfg_txt))
    jit = ver == "jit"
    chk("任務版本欄位", all(r["q0_jitter"] == (0.02 if jit else 0.0) and (not jit or (r.get("q0_jitter_mode") == "full" and r.get("q0_jitter_train") is True)) for r in rows),
        f"q0_jitter {sorted({r['q0_jitter'] for r in rows})}、mode {sorted({str(r.get('q0_jitter_mode')) for r in rows})}、train {sorted({str(r.get('q0_jitter_train')) for r in rows})}")
    chk("固定任務參數", {r['bar_half'] for r in rows} == {0.16} and {r['T'] for r in rows} == {60} and {r['steps'] for r in rows} == {24000}
        and {r['eval_eps'] for r in rows} == {100} and {r['probe_n'] for r in rows} == {1000} and {r['device'] for r in rows} == {"cuda"},
        f"bar_half {sorted({r['bar_half'] for r in rows})}、T {sorted({r['T'] for r in rows})}、steps {sorted({r['steps'] for r in rows})}、eval_eps {sorted({r['eval_eps'] for r in rows})}、probe_n {sorted({r['probe_n'] for r in rows})}、device {sorted({r['device'] for r in rows})}")
    emin = min(r["expert_success"] for r in rows)
    per_d = {L: min(r["expert_success"] for r in rows if r["n_links"] == L) for L in LINKS}
    chk(f"expert 成功率（v3 section 2.2 門檻 {EXPERT_GATE}）", emin >= EXPERT_GATE, f"最小 {emin:.2f}；各 D 最小 {per_d}")
    return out, ok


# ------------------------------------------------------------------ per-version analysis (port of analyze_s1a.main)
def analyze(rows, boots):
    S = A.tensors(rows); MID = A.tensors(rows, "probe_mid")
    MMD = A.tensors(rows, "mmd") if all("mmd" in r for r in rows) else None
    assert not np.isnan(S).any()
    full = np.arange(NSEED)
    P0 = A.h1_pack(S, full); PB = [A.h1_pack(S, b) for b in boots]
    NEV = A.tensors(rows, "probe_never"); TB = A.tensors(rows, "probe_top") + A.tensors(rows, "probe_bottom")  # v2 section 4.2: never reported separately
    R = dict(S=S, MID=MID, MMD=MMD, P0=P0, PB=PB, NEV=NEV, TB=TB)
    sb = [A.h1_slopes(p, "FlowMatching", "MIP") for p in PB]
    s_auc, s_n90 = A.h1_slopes(P0, "FlowMatching", "MIP")
    lo_a, hi_a = pct([v[0] for v in sb]); lo_n, hi_n = pct([v[1] for v in sb])
    c1_min = float(min(P0["auc"][iF].min(), P0["auc"][iM].min()))
    cens = P0["flag"] != ""
    R.update(auc=(s_auc, lo_a, hi_a), n90=(s_n90, lo_n, hi_n), st_b=tri(lo_a, hi_a, A.DELTA_AUC), st_a=tri(lo_n, hi_n, A.DELTA_N90),
             c1_min=c1_min, C1=bool((P0["auc"][iF] > A.C1_AUC).all() and (P0["auc"][iM] > A.C1_AUC).all()),
             width=hi_a - lo_a, C2=bool(hi_a - lo_a > A.C2_WIDTH_MULT * A.DELTA_AUC),
             n_cens=int(cens.sum()), n_all=cens.size, n_cens_fm_mip=int(cens[[iF, iM]].sum()))
    R["C3"] = R["n_cens"] > R["n_all"] / 2
    sd = [A.h1_slopes(p, "Diffusion", "MIP") for p in PB]; s0 = A.h1_slopes(P0, "Diffusion", "MIP")
    R["ddpm_mip"] = (s0[0], *pct([v[0] for v in sd]))
    # H2
    def delta_stats(idx, nsel):
        M = MID[..., idx]
        return (M[iM][:, nsel].mean(1) - M[iF][:, nsel].mean(1)).mean(-1)
    nall = list(range(len(GRID)))
    d_full = delta_stats(full, nall); d_boot = np.array([delta_stats(b, nall) for b in boots])
    R.update(d_full=d_full, d_boot=d_boot)
    rowsH2 = []
    for j, L in enumerate(LINKS):
        lo, hi = pct(d_boot[:, j])
        fm_s = S[iF, j].mean(0); mip_s = S[iM, j].mean(0); gap = fm_s.mean() - mip_s.mean()
        closed = bool(gap >= A.H2_CLOSED_GAP and fm_s.min() > mip_s.max()); openb = lo > A.H2_OPEN_LB
        rowsH2.append(dict(L=L, mm=MID[iM, j].mean(), mf=MID[iF, j].mean(), d=d_full[j], lo=lo, hi=hi, open=openb, gap=gap,
                           fm_min=fm_s.min(), mip_max=mip_s.max(), closed=closed))
    R["h2rows"] = rowsH2
    R["d_pool"] = (d_full.mean(), *pct(d_boot.mean(1)))
    fm_pool = S[iF].mean((0, 1)); mip_pool = S[iM].mean((0, 1))
    R["closed_pool"] = (fm_pool.mean() - mip_pool.mean(), fm_pool.min(), mip_pool.max(),
                        bool(fm_pool.mean() - mip_pool.mean() >= A.H2_CLOSED_GAP and fm_pool.min() > mip_pool.max()))
    sl_b = np.array([slope(X, d) for d in d_boot]); R["d_slope"] = (slope(X, d_full), *pct(sl_b))
    per_n = []
    for k, n in enumerate(GRID):
        dn = np.array([delta_stats(b, [k]).mean() for b in boots]); d0 = delta_stats(full, [k]).mean(); lo, hi = pct(dn)
        fm_s = S[iF][:, k].mean(0); mip_s = S[iM][:, k].mean(0); gap = fm_s.mean() - mip_s.mean()
        per_n.append((n, d0, lo, hi, lo > A.H2_OPEN_LB, gap, bool(gap >= A.H2_CLOSED_GAP and fm_s.min() > mip_s.max())))
    R["per_n"] = per_n
    # Y line
    if MMD is not None:
        ys = []
        for pn in (False, True):
            def pairs(idx):
                Ssb = S[..., idx].mean(-1); Msb = MMD[..., idx].mean(-1)
                return (Ssb.reshape(-1), -Msb.reshape(-1)) if pn else (Ssb.mean(-1).reshape(-1), -Msb.mean(-1).reshape(-1))
            sx, my = pairs(full); npairs = len(sx)
            mt = lambda v, d: int(np.unique(np.round(v, d), return_counts=True)[1].max())
            tie_s, tie_m = mt(sx, 3), mt(my, 12); thr = A.Y_TIE_FRAC * npairs
            rb = np.array([spearmanr(*pairs(b)).statistic for b in boots])
            ys.append(dict(pn=pn, npairs=npairs, tie_s=tie_s, tie_m=tie_m, thr=thr, na=tie_s > thr or tie_m > thr,
                           rho=spearmanr(sx, my).statistic, ub=float(np.percentile(rb, 95)), lb=float(np.percentile(rb, 5))))
        R["Y"] = ys
    return R


def verdict_h2(r):
    return ("多模態重要" if r["open"] and r["closed"] else
            "平均化存在但被閉環回授吸收（部分成立，附條件：起點對稱性）" if r["open"] else
            "多模態不重要（兩者都沒差）" if not r["closed"] else "開環沒差、閉環有差（計畫未涵蓋此組合）")


def nstr(P0, i, j):
    fl = P0["flag"][i, j]
    return "≤10" if fl == "L" else ">3200" if fl == "R" else f"{P0['n90'][i, j]:.0f}"


def dir_of(st):
    return "負" if "負" in st else "正" if "正" in st else "不能判定" if "不能" in st else "等價"


def opposite(d1, d2):
    """審查 (b)：只有兩邊都是「有方向」（正或負）且符號相反才算相反；「不能判定」不是一種方向。"""
    return d1 in ("正", "負") and d2 in ("正", "負") and d1 != d2


def bound_slopes(P0):
    """審查 (e)：設限敏感度，界限分析取代 Tobit，僅描述。照 analyze_s1a.main() 的 bound_slope（:364 附近）逐行移植。"""
    def bs(lo_val, hi_val):
        r = []
        for j in range(len(LINKS)):
            v = []
            for i in (iF, iM):
                fl = P0["flag"][i, j]
                v.append(lo_val if fl == "L" else hi_val if fl == "R" else P0["n90"][i, j])
            r.append(math.log(v[0] / v[1]))
        return slope(X, r)
    return [("左 10、右 3200（計畫的運算值）", bs(10, 3200)), ("左 1、右 32000（極端）", bs(1, 32000)),
            ("左 10、右 32000", bs(10, 32000)), ("左 1、右 3200", bs(1, 3200))]


# ------------------------------------------------------------------ report writers
def c2_note(R):
    """審查 (a)：處置 2 允許的描述句，接在處置 1 原文之後。數字全部由資料算出。"""
    d = R["P0"]["auc"][iF] - R["P0"]["auc"][iM]
    top = [LABEL[m] for m in ("FlowMatching", "MIP") if (R["P0"]["auc"][METHODS.index(m)] > A.C1_AUC).all()]
    if R["C1"] or not R["C2"]:
        return ""
    return (f"（描述，v2 section 5.0 處置 2：只有 C2 觸發，C1 不成立（FM、MIP 最小 AUC = {R['c1_min']:.3f}，未超過 {A.C1_AUC}）；"
            f"各 D 的 FM−MIP AUC 差範圍 {d.min():+.3f} 至 {d.max():+.3f}；FM 與 MIP 之中，每個 D 的 AUC 都 >{A.C1_AUC}（貼頂）的：{'、'.join(top) if top else '無'}"
            f"（FM 在 {int((R['P0']['auc'][iF] > A.C1_AUC).sum())}/{len(LINKS)} 個 D 貼頂，MIP 在 {int((R['P0']['auc'][iM] > A.C1_AUC).sum())}/{len(LINKS)} 個 D 貼頂）；"
            "此處「無鑑別力」只表示 AUC 差對 ln D 的斜率無法判定（區間寬超過 4δ），不表示 FM 與 MIP 分不出來。）")


def never_block(W, R, ver):
    """M1 (closed-door r1): v2 section 4.2 requires 'never' (end effector never reached x=0.8 within 60 steps) to be reported
    separately; it is not counted in middle but stays in the denominator 1000. Reporting only; no verdict is changed."""
    MID, NEV, TB = R["MID"], R["NEV"], R["TB"]
    nm, tm = NEV.mean((2, 3)), TB.mean((2, 3))     # [method, D] : 5 demo sizes x seeds
    W("\n探針 never／top+bottom（v2 section 4.2：never = 60 步內末端從未到 x=0.8，另外報告、不計入 middle、仍在分母 1000 內；5 示範量 × seed 平均；格內為 never／top+bottom；middle＋top＋bottom＋never = 1）：\n")
    W("| 方法 | " + " | ".join(f"D={L}" for L in LINKS) + " |\n|---|" + "---|" * len(LINKS))
    for i, m in enumerate(METHODS):
        W(f"| {LABEL[m]} | " + " | ".join(f"{nm[i, j]:.2f}/{tm[i, j]:.2f}" for j in range(len(LINKS))) + " |")
    gen = [iD, iF]
    gmin, gmax = float(nm[gen].min()), float(nm[gen].max())
    fm_nev = [L for j, L in enumerate(LINKS) if nm[iF, j] > tm[iF, j]]
    n0 = NEV[iM][:, 0, :].mean(-1)                 # MIP, smallest n_demos (n=10), per D
    mid_n0 = MID[iM][:, 0, :].mean(-1)
    W(f"\n讀法：FM 與 DDPM-v 有 {gmin:.2f}–{gmax:.2f}（各 D 的 5 示範量平均）的開環樣本在 60 步內沒有到 x=0.8（never）；FM 的 never 由 D={LINKS[0]} 的 {nm[iF, 0]:.2f} 到 D={LINKS[-1]} 的 {nm[iF, -1]:.2f}，"
      f"top+bottom 由 {tm[iF, 0]:.2f} 到 {tm[iF, -1]:.2f}；FM 的 never 大於 top+bottom 的 D：{', '.join(map(str, fm_nev)) if fm_nev else '無'}。"
      + ("所以 FM middle≈0 在這些 D 主要表示「沒到桿」，不表示「分成上下兩束」。" if fm_nev else "")
      + "Δ 與三分判讀依 v2 規則（never 不算 middle）完全不變；「開環有差」只說明 MIP 的 middle 高、FM 的 middle 低，不說明 FM 保留了兩個模態（推論）。"
      f"MIP 在 n=10 的 never 為 {n0.min():.2f}–{n0.max():.2f}（各 D；該格 MIP middle {mid_n0.min():.2f}–{mid_n0.max():.2f}），n=10 的 middle 因此有一部分取決於 MIP 到不到桿，不只是選邊與否。")


def write_version(W, title, R, ver, cfg_note, sec):
    P0, S, MID, MMD = R["P0"], R["S"], R["MID"], R["MMD"]
    W(f"\n## {sec}. 版本 `main_v3_{ver}`：{title}\n")
    W(f"每方法共用設定（v3 section 8；H1 的 FM−MIP 差距同時含方法與設定差異，v3 section 4 補充 5）：{cfg_note}\n")
    W(f"### {sec}.1 描述性：s̄、AUC、N90（v2 section 5 H1 定義；N90 旗標 `≤10` 左設限、`>3200` 右設限）\n")
    W("| n_links | 方法 | " + " | ".join(f"n={n}" for n in GRID) + " | AUC | N90 |\n|---|---|" + "---|" * (len(GRID) + 2))
    for j, L in enumerate(LINKS):
        for i, m in enumerate(METHODS):
            W(f"| {L} | {LABEL[m]} | " + " | ".join(f3(v) for v in P0["sb"][i, j]) + f" | {P0['auc'][i, j]:.3f} | {nstr(P0, i, j)} |")
    W(f"\n### {sec}.2 天花板類別 C1–C3（v2 section 5.0，v3 section 4）\n")
    W("| 類別 | 條件 | 觀察值 | 成立？ |\n|---|---|---|---|")
    W(f"| C1 | 每個 n_links 的 FM 與 MIP AUC 都 >{A.C1_AUC} | 最小 AUC = {R['c1_min']:.3f} | **{'成立' if R['C1'] else '不成立'}** |")
    W(f"| C2 | AUC 斜率 95% 區間寬 > 4δ = {A.C2_WIDTH_MULT * A.DELTA_AUC:.4f} | 寬 = {R['width']:.4f}（[{R['auc'][1]:+.4f}, {R['auc'][2]:+.4f}]） | **{'成立' if R['C2'] else '不成立'}** |")
    W(f"| C3 | 超過一半 (n_links, 方法) 格子的 N90 設限 | {R['n_cens']}/{R['n_all']} 格設限（只看 FM+MIP：{R['n_cens_fm_mip']}/{2 * len(LINKS)}） | **{'成立' if R['C3'] else '不成立'}** |")
    ceiling = R["C1"] or R["C2"]; R["ceiling"] = ceiling
    W(f"\n處置（v2 section 5.0）：C1 或 C2 成立 -> {'**成立：H1 結論須寫成「此任務在此設定下無鑑別力（天花板）」**' if ceiling else '未觸發，H1 照三態判讀'}；C1 與 C3 同時成立：{'是' if (R['C1'] and R['C3']) else '否'}。"
      "（v3 section 4 補充 6：C1–C3 是設定改變的後果，不是對方法優劣的結論。C3 的格子口徑沿用 analyze_s1a：4 方法 × 6 D = 24 格。）")
    W(f"\n### {sec}.3 H1（v2 section 5 H1、section 5.0；v3 section 4）\n")
    W("斜率為對 ln D 的 OLS，區間 = 2000 次 seed 重抽 percentile。AUC 差斜率 >0 = 隨 D 增大 diffusion 越有利；ln(N90 比) 斜率 >0 = 越吃虧（符號意義相反）。\n")
    sa, la, ha = R["auc"]; sn, ln_, hn = R["n90"]
    W("| 判定量 | 斜率（每 ln D） | 95% CI | δ | 三態 |\n|---|---|---|---|---|")
    W(f"| B 主：AUC_FM − AUC_MIP | {sa:+.4f} | [{la:+.4f}, {ha:+.4f}] | {A.DELTA_AUC} | {R['st_b']} |")
    W(f"| A：ln(N90_FM/N90_MIP) | {sn:+.4f} | [{ln_:+.4f}, {hn:+.4f}] | {A.DELTA_N90} | {R['st_a']}（{'有設限，依 v2 section 5 設限退路降為輔助' if R['n_cens'] else '無設限'}） |")
    W("\n| n_links | AUC_FM | AUC_MIP | AUC 差 | N90_FM | N90_MIP | n=200 s̄ 差（FM−MIP，輔助） |\n|---|---|---|---|---|---|---|")
    for j, L in enumerate(LINKS):
        W(f"| {L} | {P0['auc'][iF, j]:.3f} | {P0['auc'][iM, j]:.3f} | {P0['auc'][iF, j] - P0['auc'][iM, j]:+.3f} | {nstr(P0, iF, j)} | {nstr(P0, iM, j)} | {P0['sb'][iF, j, GRID.index(200)] - P0['sb'][iM, j, GRID.index(200)]:+.3f} |")
    sd0, ld, hd = R["ddpm_mip"]
    W(f"\n輔助（DDPM−MIP，分開報告）：AUC 差斜率 {sd0:+.4f} [{ld:+.4f}, {hd:+.4f}] -> {tri(ld, hd, A.DELTA_AUC)}。")
    bl = bound_slopes(P0)
    W("\n設限敏感度（v2 section 5 設限退路要求 Tobit 型；沿用 v2 的界限分析替代，`analyze_s1a.py:364` 附近，僅描述性）："
      + "；".join(f"{nm}：{v:+.4f}" for nm, v in bl) + "。「1」「32000」是界限分析任選的極端值，不是計畫的判準。")
    if R["n_cens"] == R["n_all"] or abs(sn) < 1e-9:
        W("\n注意：N90 幾乎全部設限，ln(N90 比) 只由設限運算值（10 與 3200）決定，A 的斜率與區間（含恆為 0 的退化情形）不含資訊；依 v2 section 5 設限退路以 B 為準（推論：A 的『等價』三態在此退化情形下不可當作『與 D 無關』的證據）。")
    W("\n**H1 結論**：" + ("**此任務在此設定下無鑑別力（天花板）**（C1 或 C2 觸發；處置 1），N90／AUC／斜率僅描述性。" + c2_note(R) if ceiling else
      f"AUC 斜率（B，主）：**{R['st_b']}**；N90 比斜率（A）：{R['st_a']}" + ("，因有設限降為輔助，以 B 為判定依據。" if R['n_cens'] else "。")))
    W(f"G1（v2 section 5.0 處置 5）：本報告不下「回歸就夠」的結論（{'C1/C2 已觸發' if ceiling else 'C1/C2 未觸發，(iii)「差距小於 seed 變異」未檢，故不下「回歸就夠」'}）。")
    W(f"\n### {sec}.4 H2（v2 section 5 H2、section 4.2；v3 section 4 補充 1：探針用名義起點）\n")
    W("Δ = middle(MIP) − middle(FM)，5 個示範量等權平均（沿用 analyze_s1a 的事前處理，v2/v3 計畫皆未指定示範量，見詮釋清單）。\n")
    W("| n_links | middle(MIP) | middle(FM) | Δ | Δ 95% CI | 開環有差(CI 下界>0.20) | 閉環 FM−MIP | FM seed 最低 | MIP seed 最高 | 閉環有差 | 三分判讀 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R["h2rows"]:
        W(f"| {r['L']} | {r['mm']:.3f} | {r['mf']:.3f} | {r['d']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {'是' if r['open'] else '否'} | {r['gap']:+.3f} | {r['fm_min']:.3f} | {r['mip_max']:.3f} | {'是' if r['closed'] else '否'} | {verdict_h2(r)} |")
    dp, lp, hp = R["d_pool"]; cg, cmn, cmx, cp = R["closed_pool"]
    W(f"\n跨 D 合併：Δ = {dp:+.3f}，95% CI [{lp:+.3f}, {hp:+.3f}]，開環有差 = {'是' if lp > A.H2_OPEN_LB else '否'}；閉環合併 FM−MIP = {cg:+.3f}（FM seed 最低 {cmn:.3f}，MIP seed 最高 {cmx:.3f}）-> 閉環有差 = {'是' if cp else '否'}。")
    ds, ls_, hs_ = R["d_slope"]
    R["st_h2slope"] = tri(ls_, hs_, A.DELTA_H2)
    W(f"Δ 對 ln D 斜率：{ds:+.4f}，95% CI [{ls_:+.4f}, {hs_:+.4f}]，δ={A.DELTA_H2} -> {R['st_h2slope']}。")
    W("\n逐示範量（穩健性）：\n\n| n_demos | 跨 D 平均 Δ | 95% CI | 開環有差 | 閉環 FM−MIP（跨 D 平均） | 閉環有差 |\n|---|---|---|---|---|---|")
    for n, d0, lo, hi, o, gap, c in R["per_n"]:
        W(f"| {n} | {d0:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {'是' if o else '否'} | {gap:+.3f} | {'是' if c else '否'} |")
    W("\n探針 middle 全表（seed 平均）：\n\n| n_links | 方法 | " + " | ".join(f"n={n}" for n in GRID) + " | 5 點平均 |\n|---|---|" + "---|" * (len(GRID) + 1))
    msb = MID.mean(-1)
    for j, L in enumerate(LINKS):
        for i, m in enumerate(METHODS):
            W(f"| {L} | {LABEL[m]} | " + " | ".join(f3(v) for v in msb[i, j]) + f" | {msb[i, j].mean():.3f} |")
    never_block(W, R, ver)
    types = {r['L']: verdict_h2(r) for r in R["h2rows"]}
    W(f"\n**H2 結論**：逐 D 三分判讀 {types}。BC 的 middle 只作分布描述（v2 section 5 H2 末段）。")
    if ver == "jit":
        W("\n**J-train 探針解讀限制（v3 section 4 補充 3）**：探針固定在名義起點（無抖動），訓練與評估起點卻帶 σ=0.02 抖動；探針量到的是「對稱 obs 上取樣是否分兩束」，不是「抖動起點下閉環是否選邊」。因此「開環有差、閉環沒差」不能讀成回歸方法在 J-train 任務上沒問題（推論）。BC 與 MIP 在 J-train 的一致性問題未解（v3 section 6 第 15 條）。")
    W(f"\n### {sec}.5 Y 線（v2 section 6）\n")
    W(f"−MMD 取自 `{MAIN_PREFIX}_{ver}_*`（`main_v3_{ver}` 加 `--mmd` 的同設定同 seed 重跑，commit 770c5a3；成功率與 `main_v3_{ver}` 逐格相同已驗證，見報告開頭資料來源）。判讀規則與口徑同 v2 section 6（`analyze_s1a.py` Y 線區塊），未新增門檻。\n")
    if not R.get("Y"):
        W("**Y 線無法判定**：本次載入的主掃描列沒有 `mmd` 欄位，v2 section 6 的 −MMD 無法計算。不補算、不替代，只記錄此事。")
    for y in R.get("Y", []):
        nm = "主：(方法, D) 對 seed 與示範量平均 = 24 對" if not y["pn"] else "補充（計畫未涵蓋，非登記）：(方法, D, 示範量) = 120 對"
        if y["pn"]:     # M4: describe only, no verdict (same stance as v2 analyze_s1a 補充（計畫未涵蓋）)
            W(f"- **{nm}**：同一 (方法, D) 的 5 個示範量不是獨立配對，不套 v2 section 6 判準，僅描述數字。配對 {y['npairs']}；平手（成功率三位小數／−MMD）最大群組 {y['tie_s']}／{y['tie_m']}（門檻 {y['thr']:.1f}）；ρ = {y['rho']:+.3f}，單邊 95% 上界 {y['ub']:+.3f}、下界 {y['lb']:+.3f}。Y 線的登記判定以上一行 24 對為準。")
            continue
        W(f"- **{nm}**：配對 {y['npairs']}（最少 {A.Y_MIN_PAIRS}）；平手（成功率三位小數／−MMD）最大群組 {y['tie_s']}／{y['tie_m']}，門檻 {y['thr']:.1f} -> {'**ρ 不適用**' if y['na'] else '可用'}；ρ = {y['rho']:+.3f}，單邊 95% 上界 {y['ub']:+.3f}、下界 {y['lb']:+.3f}"
          + ("（不適用，僅參考）" if y["na"] else " -> " + ("控制不能只看分布品質（上界<0.5）" if y["ub"] < A.Y_RHO else "開環可預測閉環（下界≥0.5）" if y["lb"] >= A.Y_RHO else "不下結論")) + "。")


def sensitivity_block(W, Rmain, Rsens, ver):
    sa, la, ha = Rmain["auc"]; sb_, lb_, hb_ = Rsens["auc"]
    dm, ds = dir_of(Rmain["st_b"]), dir_of(Rsens["st_b"])
    same = dm == ds
    W("| 設定 | MIP 設定 | AUC 差斜率 | 95% CI | 三態 | C1/C2/C3 |\n|---|---|---|---|---|---|")
    W(f"| 共用（正式判定） | A（1e-3, minmax, 256） | {sa:+.4f} | [{la:+.4f}, {ha:+.4f}] | {Rmain['st_b']} | {int(Rmain['C1'])}/{int(Rmain['C2'])}/{int(Rmain['C3'])} |")
    W(f"| 敏感度（MIP 換 C） | C（1e-3, zscore, 256） | {sb_:+.4f} | [{lb_:+.4f}, {hb_:+.4f}] | {Rsens['st_b']} | {int(Rsens['C1'])}/{int(Rsens['C2'])}/{int(Rsens['C3'])} |")
    W(f"\nN90 比斜率：共用 {Rmain['n90'][0]:+.4f} [{Rmain['n90'][1]:+.4f}, {Rmain['n90'][2]:+.4f}]；敏感度 {Rsens['n90'][0]:+.4f} [{Rsens['n90'][1]:+.4f}, {Rsens['n90'][2]:+.4f}]（均有設限，輔助）。")
    W(f"\n**判讀（v3 section 2.4 d）**：兩者三態方向分別為「{dm}」與「{ds}」-> 方向{'一致' if same else '**不一致**'} -> H1 對設定 **{'穩健' if same else '依設定而定'}**" + ("。" if same else "（並列兩個結果如上）。"))
    ovl = not (hb_ < la or ha < lb_)
    ratio = max(abs(sa), abs(sb_)) / max(min(abs(sa), abs(sb_)), 1e-12)
    W(f"\n補充描述（審查 (c)）：{'沒有反向（兩個結果沒有「有方向且符號相反」的情形）' if not opposite(dm, ds) else '**反向**（有方向且符號相反）'}；"
      f"點估計符號{'相同' if sa * sb_ > 0 else '不同'}（{sa:+.4f} 與 {sb_:+.4f}）；兩個 95% 區間{'重疊' if ovl else '不重疊'}；斜率幅度差約 {ratio:.1f} 倍（{'敏感度（C）' if abs(sb_) > abs(sa) else '共用（A）'}較大）。"
      "註：「不能判定」對「有方向」歸為不一致，為使用者裁定的操作化（v3 section 2.4 d 未定義「一致」）。")
    return same


# ------------------------------------------------------------------ v2 vs v3 descriptive
def v2_vs_v3(W, R2, R3, rows2, rows3, RJ=None):
    W("\n### 並列 A：`main_a`（v2，CPU，共用設定 A）對 `main_v3_fixed`（v3，GPU，各自設定）\n")
    W("seed 不同（110000+ 對 140000+），**不逐 seed 配對、不做配對差檢定、不套 δ、不下優劣結論**（v3 section 5）；|差| ≤ 0.02 與裝置效應不可分（v3 section 3；BC、MIP 的裝置效應找不到紀錄）。\n")
    W("H1／H2 並列（各自的 bootstrap 區間）：\n")
    W("| 量 | v2 `main_a` | v3 `main_v3_fixed` |\n|---|---|---|")
    for nm, k in (("H1 B：AUC_FM−AUC_MIP 斜率", "auc"), ("H1 A：ln N90 比斜率", "n90")):
        a, b = R2[k], R3[k]
        W(f"| {nm} | {a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}] | {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}] |")
    W(f"| H1 B 三態 | {R2['st_b']} | {R3['st_b']} |")
    W(f"| H2 Δ 跨 D 合併 | {R2['d_pool'][0]:+.3f} [{R2['d_pool'][1]:+.3f}, {R2['d_pool'][2]:+.3f}] | {R3['d_pool'][0]:+.3f} [{R3['d_pool'][1]:+.3f}, {R3['d_pool'][2]:+.3f}] |")
    W(f"| H2 Δ 對 ln D 斜率 | {R2['d_slope'][0]:+.4f} [{R2['d_slope'][1]:+.4f}, {R2['d_slope'][2]:+.4f}] | {R3['d_slope'][0]:+.4f} [{R3['d_slope'][1]:+.4f}, {R3['d_slope'][2]:+.4f}] |")
    W(f"| C1／C2／C3 | {int(R2['C1'])}/{int(R2['C2'])}/{int(R2['C3'])} | {int(R3['C1'])}/{int(R3['C2'])}/{int(R3['C3'])} |")
    s2, s3 = dir_of(R2["st_b"]), dir_of(R3["st_b"])
    sg = lambda R: "負" if R["auc"][0] < 0 else "正"
    jtxt = ""   # M3 (closed-door r1): no J-train vs v2 fixed-start direction comparison; v3 section 5 only registers main_a vs main_v3_fixed (J-train: see 並列 B)
    if opposite(s2, s3):
        W(f"\n**H1 方向相反**（兩邊都是有方向且符號相反；v3 section 5）。v2：{R2['auc'][0]:+.4f} [{R2['auc'][1]:+.4f}, {R2['auc'][2]:+.4f}]，{R2['st_b']}；v3 fixed：{R3['auc'][0]:+.4f} [{R3['auc'][1]:+.4f}, {R3['auc'][2]:+.4f}]，{R3['st_b']}{jtxt}。")
    elif s2 == s3:
        W(f"\n**H1 方向相同（{s3}）**（v3 section 5）；兩者並列如上表，斜率大小與區間不同{jtxt}。")
    else:
        W(f"\n**H1 並列（描述性，不下「相反」或「相同」的判斷）**：v2 為{s2}（{R2['auc'][0]:+.4f} [{R2['auc'][1]:+.4f}, {R2['auc'][2]:+.4f}]）；v3 fixed 為{s3}（{R3['auc'][0]:+.4f} [{R3['auc'][1]:+.4f}, {R3['auc'][2]:+.4f}]，"
          f"C1/C2 = {int(R3['C1'])}/{int(R3['C2'])}，{'C2 觸發，僅描述' if R3['C2'] else '未觸發'}）；點估計符號：v2 為{sg(R2)}、v3 fixed 為{sg(R3)}（v3 區間{'含 0' if R3['auc'][1] < 0 < R3['auc'][2] else '不含 0'}）{jtxt}。「不能判定」不是一種方向，所以不與「有方向」比較正負。")
    W("\n同設定 A 的 FM−MIP 對照（v3 section 5）：v2 `main_a` 本身就是兩方法都用設定 A 的對照（上表 v2 欄）；v3 未另跑。選到設定 A 的方法只有 MIP，v3 MIP 對 v2 MIP 的差只含裝置與數值雜訊（次級觀察）。\n")
    W("逐（方法, D）5 示範量平均 s̄、AUC（v3 − v2；括號內 |差| ≤ 0.02 標 ≈）：\n")
    W("| D | 方法 | s̄ v2 | s̄ v3 | 差 | AUC v2 | AUC v3 | 差 |\n|---|---|---|---|---|---|---|---|")
    for j, L in enumerate(LINKS):
        for i, m in enumerate(METHODS):
            a, b = R2["P0"]["sb"][i, j].mean(), R3["P0"]["sb"][i, j].mean()
            ua, ub = R2["P0"]["auc"][i, j], R3["P0"]["auc"][i, j]
            W(f"| {L} | {LABEL[m]} | {a:.3f} | {b:.3f} | {b - a:+.3f}{' ≈' if abs(b - a) <= 0.02 else ''} | {ua:.3f} | {ub:.3f} | {ub - ua:+.3f}{' ≈' if abs(ub - ua) <= 0.02 else ''} |")
    W("\nN90 並列（v2 → v3）：\n\n| D | " + " | ".join(LABEL[m] for m in METHODS) + " |\n|---|---|---|---|---|")
    for j, L in enumerate(LINKS):
        W(f"| {L} | " + " | ".join(f"{nstr(R2['P0'], i, j)} → {nstr(R3['P0'], i, j)}" for i in range(4)) + " |")
    j20 = LINKS.index(20)
    m2, m3 = R2["MID"].mean((2, 3)), R3["MID"].mean((2, 3)); n2, n3 = R2["NEV"].mean((2, 3)), R3["NEV"].mean((2, 3)); t2, t3 = R2["TB"].mean((2, 3)), R3["TB"].mean((2, 3))
    W(f"\n探針 middle 5 點平均（v2 → v3）。註（v2 section 4.2，never 另外報告）：FM 在 D=20 的 middle {m2[iF, j20]:.3f} → {m3[iF, j20]:.3f}、never {n2[iF, j20]:.2f} → {n3[iF, j20]:.2f}、top+bottom {t2[iF, j20]:.2f} → {t3[iF, j20]:.2f}；"
      f"FM 六個 D 平均：middle {m2[iF].mean():.3f} → {m3[iF].mean():.3f}、never {n2[iF].mean():.2f} → {n3[iF].mean():.2f}、top+bottom {t2[iF].mean():.2f} → {t3[iF].mean():.2f}。"
      f"FM 六個 D 平均的變動量：middle {m3[iF].mean() - m2[iF].mean():+.3f}、never {n3[iF].mean() - n2[iF].mean():+.3f}、top+bottom {t3[iF].mean() - t2[iF].mean():+.3f}；"
      + ("never 的增加量大於 middle 的減少量，且 top+bottom 沒有增加，所以 v3 FM middle 的下降轉成的是 never（沒到桿），不是 top／bottom（分成兩束）。" if n3[iF].mean() - n2[iF].mean() > m2[iF].mean() - m3[iF].mean() and t3[iF].mean() <= t2[iF].mean() + 0.02
         else "請對照 never 與 top+bottom 的變動量讀 middle 的下降。")
      + "下表的 middle 下降不可讀成「v3 的生成式方法更少平均化」或「更能分成兩束」；never 逐 D 數字見 1.4 節。\n\n| D | " + " | ".join(LABEL[m] for m in METHODS) + " |\n|---|---|---|---|---|")
    for j, L in enumerate(LINKS):
        W(f"| {L} | " + " | ".join(f"{R2['MID'][i, j].mean():.3f} → {R3['MID'][i, j].mean():.3f}" for i in range(4)) + " |")


def jit_v2_vs_v3(W, rows_jt, rows3):
    W("\n### 並列 B：J-train 對照（v3 section 5：只有 D∈{3,8}、n=800 可描述性比較）\n")
    jt = [r for r in rows_jt if r["n_demos"] == 800 and r["n_links"] in (3, 8)]
    if not jt:
        W("找不到 v2 J-train 對照資料。"); return
    W(f"v2 J-train 對照 = `results/s1/jit_tr_a.jsonl`（報告 `main_a_report.md` section 12.1 / RC0；GPU、共用設定 A、σ=0.02 full、訓練與評估都抖動、3 seeds 110000–110002）。找到。對照格 n=800、D∈{{3,8}}。v3 取 `main_v3_jit` 同格（5 seeds 140000–140004）。seed 不同、不配對；|差| ≤ 0.02 與裝置效應不可分（此對照兩者都在 GPU，裝置因素較小，但 lr/act_norm/width 與 seed 仍混在一起）。\n")
    W("| D | 方法 | s̄ v2 jit_tr_a (3 seed) | s̄ v3 jit (5 seed) | v3−v2 | 探針 middle v2 | 探針 middle v3 |\n|---|---|---|---|---|---|---|")
    for L in (3, 8):
        for m in METHODS:
            a = [r for r in jt if r["method"] == m and r["n_links"] == L]
            b = [r for r in rows3 if r["method"] == m and r["n_links"] == L and r["n_demos"] == 800]
            va, vb = np.mean([r["norm_success"] for r in a]), np.mean([r["norm_success"] for r in b])
            W(f"| {L} | {LABEL[m]} | {va:.3f} | {vb:.3f} | {vb - va:+.3f}{' ≈' if abs(vb - va) <= 0.02 else ''} | {np.mean([r['probe_mid'] for r in a]):.3f} | {np.mean([r['probe_mid'] for r in b]):.3f} |")



# ------------------------------------------------------------------ post-hoc sections (v3 section 7 step 6: 事後分析必須標明)
def tune_S(method, cfg, vers, links=(3, 8, 20), ns=(50, 800)):
    """tune_<cfg>_<ver>.jsonl 的驗證格：每格 3 seed 平均 s̄（norm_success），再對格簡單平均（v3 section 2.4 步驟 1–2）。"""
    cells = []
    for v in vers:
        rr = [r for r in A.load_rows(OUT / f"tune_{cfg}_{v}.jsonl") if r["method"] == method]
        for L in links:
            for n in ns:
                cells.append(np.mean([r["norm_success"] for r in rr if r["n_links"] == L and r["n_demos"] == n]))
    return float(np.mean(cells)), len(cells)


def posthoc_A_vs_C(W, RF, RS, sec):
    W(f"\n## {sec}. 事後（非登記）：fixed 版 MIP 共用設定 A 與自選設定 C 的比較\n")
    W("本節為事後描述（v3 section 7 步驟 6 允許新增、須標「事後」）。不取代正式判定；正式判定仍用共用設定 A（v3 section 2.4 步驟 6、e）。\n")
    W("### " + f"{sec}.1 事後（非登記）：逐 D AUC 並列\n")
    W("| D | MIP 設定 A AUC | MIP 設定 C AUC | C−A | FM AUC | FM−MIP（A） | FM−MIP（C） |\n|---|---|---|---|---|---|---|")
    for j, L in enumerate(LINKS):
        a, c, f = RF["P0"]["auc"][iM, j], RS["P0"]["auc"][iM, j], RF["P0"]["auc"][iF, j]
        W(f"| {L} | {a:.3f} | {c:.3f} | {c - a:+.3f} | {f:.3f} | {f - a:+.3f} | {f - c:+.3f} |")
    j3, j5 = LINKS.index(3), LINKS.index(5)
    W(f"\nC 的 AUC 由 D=3 的 {RS['P0']['auc'][iM, j3]:.3f} 到 D=5 的 {RS['P0']['auc'][iM, j5]:.3f}（變化 {RS['P0']['auc'][iM, j5] - RS['P0']['auc'][iM, j3]:+.3f}）；A 同一段為 {RF['P0']['auc'][iM, j3]:.3f} 到 {RF['P0']['auc'][iM, j5]:.3f}（{RF['P0']['auc'][iM, j5] - RF['P0']['auc'][iM, j3]:+.3f}）。")
    W(f"\n### {sec}.2 事後（非登記）：為什麼正式判定用 A\n")
    SA2, nA2 = tune_S("MIP", "A", ("fixed", "jit")); SC2, _ = tune_S("MIP", "C", ("fixed", "jit"))
    SAf, nAf = tune_S("MIP", "A", ("fixed",)); SCf, _ = tune_S("MIP", "C", ("fixed",))
    SAj, _ = tune_S("MIP", "A", ("jit",)); SCj, _ = tune_S("MIP", "C", ("jit",))
    W("- v3 section 2.4 步驟 6：每個方法**只選一組共用設定，兩種任務版本都用它**；S(m, c) 是 fixed 與 jit 兩版 12 個驗證格的簡單平均（步驟 2），選擇不分版本。"
      "因此正式判定用共用設定 A，不因 fixed 單版的結果改用 C。")
    W(f"- MIP 的 S（`tune_A_*.jsonl`、`tune_C_*.jsonl` 重算，每格 3 seed 平均）：兩版合計（{nA2} 格）A = {SA2:.4f}、C = {SC2:.4f}；"
      f"只看 fixed 的驗證格（{nAf} 格）A = {SAf:.4f}、C = {SCf:.4f}；只看 jit 的驗證格 A = {SAj:.4f}、C = {SCj:.4f}。"
      "兩版合計的 S 高者是 A，fixed 單版高者是 C；這就是敏感度規則（v3 section 2.4 a–d）觸發 MIP fixed 的原因（section 8：ē=0.2406／SE_e=0.0971）。")
    W("- 驗證格的 D 只有 {3, 8, 20}，**沒有 D=5**（v3 section 6 第 5 條：驗證格沒有涵蓋 D=2、5、12 與 n=10、200、3200）。"
      f"所以調參階段看不到主掃描中 C 在 D=3 到 D=5 的 AUC 變化（上表：{RS['P0']['auc'][iM, j3]:.3f} → {RS['P0']['auc'][iM, j5]:.3f}）；選到的設定在這些格上未經驗證。")
    W("- 相關的限制條目（`ANALYSIS_PLAN_v3.md` section 6）：第 5 條（驗證格覆蓋不足）、第 6 條（驗證格只有 3 seeds、敏感度檢定在虛無假設下約 16% 機率觸發、SE 可能偏低，選擇可能被噪聲主導）、"
      "第 7 條（驗證與主掃描任務分布相同）、第 11 條（各方法設定不同，H1 的 FM−MIP 差距含設定效應）。")
    W("- 本節不推論 C 在 D=3 到 D=5 變化的原因（原因未查）。")


def posthoc_alt(W, R, boots, tag, sec):
    P0, S = R["P0"], R["S"]
    W(f"\n### {sec} 事後（非登記）：`{tag}` 的替代分析\n")
    d0 = P0["auc"][iF] - P0["auc"][iM]
    xc = X - X.mean()
    quad = lambda d: float(np.polyfit(xc, d, 2)[0])
    q0 = quad(d0); qb = [quad(p["auc"][iF] - p["auc"][iM]) for p in R["PB"]]; ql, qh = pct(qb)
    kk = [j for j, L in enumerate(LINKS) if L <= 12]
    s12 = slope(X[kk], d0[kk]); s12b = [slope(X[kk], (p["auc"][iF] - p["auc"][iM])[kk]) for p in R["PB"]]; l12, h12 = pct(s12b)
    W("**FM−MIP AUC 差的替代斜率**（原判定量為對 ln D 的線性 OLS；以下僅描述，不套 δ 判準）：\n")
    W("| 量 | 點估計 | 95% 區間（2000 次 seed 重抽） |\n|---|---|---|")
    W(f"| 對 ln D 的二次項係數（OLS：差 ~ 1 + (lnD−均值) + (lnD−均值)²） | {q0:+.4f} | [{ql:+.4f}, {qh:+.4f}] |")
    W(f"| 只取 D≤12（D = {', '.join(str(LINKS[j]) for j in kk)}）的線性斜率 | {s12:+.4f} | [{l12:+.4f}, {h12:+.4f}] |")
    W(f"| 對照：全部 6 個 D 的線性斜率（正式判定量） | {R['auc'][0]:+.4f} | [{R['auc'][1]:+.4f}, {R['auc'][2]:+.4f}] |")
    W("\n注意：「D≤12」這個子集是看過 D=20 的結果之後才選的，只能當描述，不能當替代判定。")
    sel = [GRID.index(n) for n in (200, 800, 3200)]
    sm = S[:, :, sel, :]                                   # [m,l,n3,seed]
    W("\n**只用 n∈{200, 800, 3200} 的 s̄**（理由：回歸方法的 s̄ 隨 n 下降，N90 與 AUC 會被小 n 的格子墊高）：每格為 3 個 n × 5 seed 平均。\n")
    W("| D | " + " | ".join(LABEL[m] for m in METHODS) + " | FM−MIP |\n|---|---|---|---|---|---|")
    mean_mj = sm.mean((2, 3))
    for j, L in enumerate(LINKS):
        W(f"| {L} | " + " | ".join(f"{mean_mj[i, j]:.3f}" for i in range(4)) + f" | {mean_mj[iF, j] - mean_mj[iM, j]:+.3f} |")
    dd = mean_mj[iF] - mean_mj[iM]
    sb = [slope(X, sm[..., b].mean((2, 3))[iF] - sm[..., b].mean((2, 3))[iM]) for b in boots]
    lo, hi = pct(sb)
    W(f"\nFM−MIP（此 3 個 n 的 s̄）對 ln D 的線性斜率：{slope(X, dd):+.4f}，95% 區間 [{lo:+.4f}, {hi:+.4f}]（描述，不套 δ）。")
    bc = mean_mj[iBC]; jb = LINKS.index(12); jc = LINKS.index(20)
    out = dict(quad=(q0, ql, qh), slope_Dle12=(s12, l12, h12), n3_slope=(slope(X, dd), lo, hi))
    W(f"\nBC-MLP 在 D=20 的描述：全網格 AUC 由 D=12 的 {P0['auc'][iBC, jb]:.3f} 到 D=20 的 {P0['auc'][iBC, jc]:.3f}（{P0['auc'][iBC, jc] - P0['auc'][iBC, jb]:+.3f}）；"
      f"3 個 n 的 s̄ 由 {bc[jb]:.3f} 到 {bc[jc]:.3f}（{bc[jc] - bc[jb]:+.3f}）。{'D=20 高於 D=12（回升）' if bc[jc] > bc[jb] else 'D=20 未高於 D=12'}。只做描述；原因未查。")
    # post-hoc (a): leave-one-D-out point-estimate slope of the FM-MIP AUC difference (every D treated alike; no delta applied)
    loo = {}
    for j, L in enumerate(LINKS):
        k = [x for x in range(len(LINKS)) if x != j]
        loo[L] = float(slope(X[k], d0[k]))
    out["leave_one_D_out_slope"] = loo
    W("\n逐一去掉一個 D 的 FM−MIP AUC 差線性斜率（事後、未登記；每個 D 一視同仁，不是看資料挑的子集；只有點估計，不套 δ、無區間）：全部 6 個 D = " + f"{float(slope(X, d0)):+.4f}；"
      + "、".join(f"去掉 D={L} {v:+.4f}" for L, v in loo.items()) + "。")
    flip = [L for L, v in loo.items() if v * float(slope(X, d0)) < 0]
    W(f"去掉後斜率符號與正式判定量相反的 D：{', '.join(map(str, flip)) if flip else '無'}。" + (f"（D=20 的 FM AUC {P0['auc'][iF, jc]:.3f}、MIP AUC {P0['auc'][iM, jc]:.3f}。）" if flip == [20] else ""))
    # post-hoc (b): where the H2 delta-slope comes from (fixed version only)
    if tag.endswith("fixed"):
        MID = R["MID"]
        ds_ = lambda nsel: (MID[iM][:, nsel].mean(1) - MID[iF][:, nsel].mean(1)).mean(-1)
        allk = list(range(len(GRID)))
        sl = {"全部 5 個示範量": slope(X, ds_(allk)), "去掉 n=10": slope(X, ds_(allk[1:])), "去掉 n=10、50": slope(X, ds_(allk[2:]))}
        out["h2_delta_slope_drop_small_n"] = {k: float(v) for k, v in sl.items()}
        mip10 = MID[iM][:, 0, :]; mip50 = MID[iM][:, 1, :]
        W("\nH2 Δ 對 ln D 斜率的來源（事後、未登記，只描述，不套 δ）：" + "；".join(f"{k} {v:+.4f}" for k, v in sl.items())
          + f"。MIP 的 middle 在每個 (D, n, seed) 只能是 0 或 1（取值 {sorted({float(v) for v in np.unique(MID[iM][:, :2, :])})}）；"
          f"n=10 時各 D 的 MIP middle 的 seed 平均為 {', '.join(f'{v:.1f}' for v in mip10.mean(-1))}，n=50 時為 {', '.join(f'{v:.1f}' for v in mip50.mean(-1))}（D 依 {', '.join(map(str, LINKS))}）。"
          "斜率的正號在 n=10、50 這兩格主要來自少數 MIP seed 的 0/1 變動（5 seeds，解析度 0.2）。")
    return out


# ------------------------------------------------------------------ figures
COL = {"BC-MLP": "#7f7f7f", "MIP": "#d95f02", "Diffusion": "#1b9e77", "FlowMatching": "#3366cc"}

def figures(R3f, R3j, R2, Rsens):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def ax_fmt(ax):
        ax.set_xscale("log"); ax.set_xticks(LINKS); ax.set_xticklabels(LINKS); ax.minorticks_off()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (nm, R) in zip(axs, (("v3 fixed", R3f), ("v3 J-train", R3j), ("v2 main_a (fixed, shared A)", R2))):
        for i, m in enumerate(METHODS):
            bands = np.array([p["auc"][i] for p in R["PB"]])
            ax.plot(LINKS, R["P0"]["auc"][i], "-o", color=COL[m], label=LABEL[m]); ax.fill_between(LINKS, np.percentile(bands, 2.5, 0), np.percentile(bands, 97.5, 0), color=COL[m], alpha=0.15)
        ax_fmt(ax); ax.set_xlabel("D (n_links)"); ax.set_ylim(-0.02, 1.02)
        a = R["auc"]; ax.set_title(f"{nm}\nFM-MIP AUC slope {a[0]:+.3f} [{a[1]:+.3f},{a[2]:+.3f}]", fontsize=9)
    axs[0].set_ylabel("AUC over demo grid"); axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "v3_fig1_auc_vs_D.png", dpi=150); plt.close(fig)
    for tag, R in (("fixed", R3f), ("jit", R3j)):
        fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
        for j, L in enumerate(LINKS):
            ax = axs.flat[j]
            for i, m in enumerate(METHODS):
                ax.plot(GRID, R["P0"]["sb"][i, j], "-o", color=COL[m], label=LABEL[m], ms=4)
                ax.fill_between(GRID, R["S"][i, j].min(-1), R["S"][i, j].max(-1), color=COL[m], alpha=0.12)
            ax.axhline(0.9, color="k", lw=0.6, ls=":"); ax.set_xscale("log"); ax.set_title(f"D = {L}"); ax.set_xticks(GRID); ax.set_xticklabels(GRID, fontsize=8); ax.set_ylim(-0.02, 1.05)
        axs.flat[0].legend(fontsize=8); fig.suptitle(f"v3 {tag}: normalised success vs demos (band: seed min-max)", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / f"v3_fig2_success_vs_n_{tag}.png", dpi=150); plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for i, m in enumerate(METHODS):
            axs[0].plot(LINKS, R["MID"][i].mean((1, 2)), "-o", color=COL[m], label=LABEL[m])
        ax_fmt(axs[0]); axs[0].set_ylim(-0.02, 1.02); axs[0].set_xlabel("D"); axs[0].set_ylabel("probe middle (5-pt mean)"); axs[0].legend(fontsize=8)
        lo, hi = np.percentile(R["d_boot"], 2.5, 0), np.percentile(R["d_boot"], 97.5, 0)
        axs[1].plot(LINKS, R["d_full"], "-o", color="#d95f02"); axs[1].fill_between(LINKS, lo, hi, color="#d95f02", alpha=0.18); axs[1].axhline(A.H2_OPEN_LB, color="k", ls="--", lw=0.8)
        ax_fmt(axs[1]); axs[1].set_xlabel("D"); axs[1].set_ylabel("Δ = middle(MIP) − middle(FM)"); axs[1].set_title(f"slope {R['d_slope'][0]:+.3f} [{R['d_slope'][1]:+.3f},{R['d_slope'][2]:+.3f}]", fontsize=10)
        fig.suptitle(f"v3 {tag}: open-loop probe (nominal start)", fontsize=10); fig.tight_layout(); fig.savefig(OUT / f"v3_fig3_probe_{tag}.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for nm, R, st in (("v2 main_a (A/A)", R2, "--"), ("v3 fixed (shared)", R3f, "-"), ("v3 fixed, MIP=C (sensitivity)", Rsens, ":"), ("v3 J-train", R3j, "-.")):
        ax.plot(LINKS, R["P0"]["auc"][iF] - R["P0"]["auc"][iM], st, marker="o", label=f"{nm}: {R['auc'][0]:+.3f}")
    ax.axhline(0, color="gray", lw=0.6); ax_fmt(ax); ax.set_xlabel("D"); ax.set_ylabel("AUC(FM) - AUC(MIP)"); ax.legend(fontsize=7); ax.set_title("H1 difference vs D (legend: slope per ln D)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "v3_fig4_h1_diff_compare.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------ main
def selftest(boots):
    rows = A.load_rows(OUT / "main_a.jsonl"); R = analyze(rows, boots)
    ref = json.loads((OUT / "main_a_summary.json").read_text())
    ref.pop("meta", None)   # provenance metadata (git_sha, argv, ...) is not a result; the comparison below reads result keys only
    got = dict(auc=R["auc"], n90=R["n90"], d=R["d_slope"])
    exp = dict(auc=ref["auc_slope"], n90=ref["n90_slope"], d=ref["delta_slope"])
    ok = all(np.allclose(got[k], exp[k], atol=1e-9) for k in got) and (R["C1"], R["C2"], R["C3"]) == (ref["C1"], ref["C2"], ref["C3"])
    print("selftest vs main_a_summary.json:", "OK" if ok else f"MISMATCH {got} vs {exp}")
    return ok, R


def main():
    global MAIN_PREFIX
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=A.BOOT); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--main_prefix", default=MAIN_PREFIX)
    a = ap.parse_args()
    MAIN_PREFIX = a.main_prefix
    rng = np.random.default_rng(A.SEED_BASE); boots = [rng.integers(0, NSEED, NSEED) for _ in range(a.boot)]
    ok2, R2 = selftest(boots)
    if a.selftest:
        sys.exit(0 if ok2 else 1)
    assert ok2, "port of analyze_s1a does not reproduce v2 summary"
    rowsF, rowsJ = load_version("fixed"), load_version("jit")
    rowsS = load_version("fixed", mip_file="sens_v3_fixed_MIP_C.jsonl")
    RF, RJ, RS = analyze(rowsF, boots), analyze(rowsJ, boots), analyze(rowsS, boots)
    L = []; W = L.append
    cfg_note = "BC-MLP = B（lr 1e-3, minmax, 寬 512）；MIP = A（1e-3, minmax, 256）；DDPM-v = D（1e-3, zscore, 512）；FM = D（1e-3, zscore, 512）"
    W("# v3 主掃描分析報告（`main_v3_fixed`、`main_v3_jit`）\n")
    W("判定規則全部取自 `docs/ANALYSIS_PLAN_v3.md`（tag `analysis-plan-v3-frozen`）及其引用的 `docs/ANALYSIS_PLAN.md`（v2）；統計函式與常數直接 import 自 `scripts/analyze_s1a.py`（未修改），所以 v3 與 v2 判定口徑相同。"
      "`scripts/analyze_v3.py` 的 H1／H2／C／Y 區塊是 analyze_s1a.main() 的逐行移植，且每次執行都先在 `main_a.jsonl` 上重現 `main_a_summary.json`（斜率、區間、C1–C3 全部一致）才往下做。"
      "文中 section N 指 v3 計畫（標 v2 者指 v2 計畫）。標「推論」者為沒有直接檢定的判斷。\n")
    W("**v3 主結論的地位與限制（v3 section 0、section 6；以下 15 條照計畫 section 6 逐條寫進報告）**：\n"
      "1. 這是第二次凍結，屬事後修訂：動機與調參空間來自已看過的結果；選擇規則先於 v3 主掃描結果寫死，但不是先於全部資料。\n"
      "2. 調參空間很小：只有 8 組候選；z-score 加寬度 512 的組合在先前實驗未單獨測過，其他可能更好的設定未涵蓋。\n"
      "3. 候選空間是事後針對生成式方法的失敗設計的：雖加了 lr 軸，對回歸方法（BC、MIP）仍沒有同等探索（正則化、步數都沒調）；步數、深度、取樣步數也沒調，固定 24000 步對某些格可能偏低（FM D=8 的步數效應 +0.202）。\n"
      "4. H1 只能說成「在這個 8 組設定空間內調參之後」的結果，不能說成「各方法最佳化之後」。\n"
      "5. 驗證格覆蓋不足：只有 D∈{3,8,20}、n∈{50,800}，沒有 n=10、200、3200，也沒有 D=2、5、12；選到的設定在這些格上未經驗證。\n"
      "6. **調參只用 3 seeds**：每次敏感度檢定在虛無假設下約 16% 機率觸發（推論）；one-SE 的 SE 由 12 個格估計，格間相關使 SE 可能偏低（推論）；選擇仍可能被噪聲主導。\n"
      "7. 驗證和主掃描的任務分布相同，只有 seed 分開；選到的設定對這個任務族可能過擬合，不能直接推廣到其他任務。\n"
      "8. z-score 截在 ±3，可能改變 MIP 的插值噪聲相對尺度（推論；未直接檢定）。\n"
      "9. 裝置不同（v2 CPU、v3 GPU），約 0.02 的差無法分離；BC 和 MIP 的裝置效應沒有量過。\n"
      "10. v2 與 v3 無法逐 seed 配對，只能描述性比較。\n"
      "11. 各方法設定不同，H1 的 FM−MIP 差距含設定效應（section 4 補充 5）；C1–C3 是設定改變的後果，不是方法優劣的結論（section 4 補充 6）。\n"
      "12. J-train 崩潰的換邊機制仍未解釋；v3 不嘗試解釋。\n"
      "13. 沿用 v2 section 11 的全部詮釋限制：表面 D、末端禁區、零階保持探針的 y 放大、天花板類別。\n"
      "14. 調參與主掃描的 J-train 只用同一種抖動（σ=0.02 full）；其他 σ 未驗證。\n"
      "15. 「回歸方法恢復機制」中 BC 與 MIP 不一致，仍未解；v3 不處理，J-train 版回歸方法的結果須帶著此保留來讀。\n")
    W(f"**資料來源**：除 Y 線外所有數字讀 `{MAIN_PREFIX}_{{fixed,jit}}_*`（`main_v3_*` 的 `--mmd` 重跑，同設定同 seed，每檔 150 列）。已用程式驗證 `main_v3m_*` 與 `main_v3_*` 八檔 1200 格中，除 `mmd` 與計時欄位（`secs*`、`t_*`）外所有欄位（含 `success`、probe、loss）逐格相同（commit 770c5a3）。mmd 在 run 最後以獨立 torch seed 計算，只供 Y 線使用。\n")
    W("## 0. 資料完整性（v3 section 8 設定、section 2.3 seed、section 2.2 expert 門檻）\n")
    allok = True
    for ver, rows, nm in (("fixed", rowsF, "main_v3_fixed_*（4 檔）"), ("jit", rowsJ, "main_v3_jit_*（4 檔）")):
        W(f"**{nm}**\n")
        o, k = integrity(rows, ver, ver); allok &= k
        for t in o: W(t)
        W("")
    W("**sens_v3_fixed_MIP_C.jsonl（MIP 設定 C 的敏感度加跑）**\n")
    sens_rows = A.load_rows(OUT / "sens_v3_fixed_MIP_C.jsonl")
    keys = [(r["n_links"], r["n_demos"], r["seed_idx"]) for r in sens_rows]
    W(f"- 列數 {len(sens_rows)}（預期 150），重複 {len(keys) - len(set(keys))}；設定 {sorted({row_cfg(r) for r in sens_rows})}（預期 {SENS_MIP_FIXED} = C）；seed {sorted({r['seed'] for r in sens_rows})[0]}–{sorted({r['seed'] for r in sens_rows})[-1]}；q0_jitter {sorted({r['q0_jitter'] for r in sens_rows})}；expert 最小 {min(r['expert_success'] for r in sens_rows):.2f}；device {sorted({r['device'] for r in sens_rows})}。")
    o, k = integrity(rowsS, "fixed", "sens"); allok &= k
    W("\n**敏感度組合（fixed 版，MIP 換成 C 後的 600 列）**\n")
    for t in o: W(t)
    W(f"\n**完整性總判定：{'全部通過' if allok else '有不符項，見上'}**。v2 對照：`main_a.jsonl` 600 列、selftest 重現 summary（見上）；`jit_tr_a.jsonl` 216 列。")
    write_version(W, "固定起點（正式判定，共用設定）", RF, "fixed", cfg_note, 1)
    W("\n### 1.6 fixed 版 H1 敏感度（v3 section 2.4 d、e）\n")
    W("v3 section 8 登記：fixed 版只有 MIP 觸發（ē=0.2406／SE_e=0.0971，自選 C）；BC、DDPM-v、FM 未觸發（其中 BC 的 fixed 自選 B 即共用設定）。依 2.4 d，MIP 換成 C 的完整網格（`sens_v3_fixed_MIP_C.jsonl`），其他方法不變，重算 H1 斜率與三態。**不取代**正式判定（2.4 e）；H2 不做敏感度分析。\n")
    same_f = sensitivity_block(W, RF, RS, "fixed")
    write_version(W, "J-train（σ=0.02 full，訓練與評估起點都抖動；正式判定，共用設定）", RJ, "jit", cfg_note, 2)
    W("\n### 2.6 J-train 版 H1 敏感度（v3 section 2.4 d）\n")
    W("v3 section 8：J-train 版四個方法皆未觸發加跑（BC 自選 B＝共用、MIP 自選 A＝共用、DDPM-v 自選 D＝共用、FM 的 ē=−0.0061 ≤ 0 不觸發），因此依 2.4 d：**共用設定與自選設定無實質差異（或相同）**。本分析沒有 J-train 加跑資料，也不需要。\n")
    W("\n## 3. v2 對 v3：描述性並列（v3 section 5）\n")
    W("v3 為主結論；v2（`main_a`，CPU，共用 minmax/256/lr 1e-3，固定起點）是「共用 min-max」對照。v2 與 v3 的差混合 lr、act_norm、width、裝置四個因素加上 seed 不同（section 5 對照限制）；裝置效應約 0.02 內無法區分（section 3，FM、DDPM 量過 −0.020，BC、MIP 找不到）。")
    v2_vs_v3(W, R2, RF, None, rowsF, RJ)
    jit_v2_vs_v3(W, A.load_rows(OUT / "jit_tr_a.jsonl"), rowsJ)
    W("\n## 4. 摘要表（正式判定，共用設定）\n")
    W("| 項目 | fixed | J-train |\n|---|---|---|")
    W("| 每方法設定（v3 section 4 補充 5、section 8；lr, act_norm, width） | BC-MLP = B（1e-3, minmax, 512）；MIP = A（1e-3, minmax, 256）；DDPM-v = D（1e-3, zscore, 512）；FM = D（1e-3, zscore, 512）；H1 敏感度另跑 MIP = C（1e-3, zscore, 256） | 同左（無敏感度加跑） |")
    n90_dead = lambda R: R["n_cens"] == R["n_all"] and all(abs(v) < 1e-9 for v in R["n90"])
    for nm, f in (("H1 B（AUC 差斜率）", lambda R: f"{R['auc'][0]:+.4f} [{R['auc'][1]:+.4f}, {R['auc'][2]:+.4f}] {R['st_b']}"),
                  ("H1 A（ln N90 比斜率，輔助）", lambda R: f"{R['n90'][0]:+.4f} [{R['n90'][1]:+.4f}, {R['n90'][2]:+.4f}] {R['st_a']}" + ("（註：全數設限，區間寬 0，不含資訊，不可讀作「與 D 無關」的證據）" if n90_dead(R) else "")),
                  ("C1／C2／C3", lambda R: f"{'成立' if R['C1'] else '否'}／{'成立' if R['C2'] else '否'}／{'成立' if R['C3'] else '否'}（C3 {R['n_cens']}/{R['n_all']}）"),
                  ("H2 Δ 合併", lambda R: f"{R['d_pool'][0]:+.3f} [{R['d_pool'][1]:+.3f}, {R['d_pool'][2]:+.3f}]"),
                  ("H2 Δ 斜率", lambda R: f"{R['d_slope'][0]:+.4f} [{R['d_slope'][1]:+.4f}, {R['d_slope'][2]:+.4f}] {R['st_h2slope']}"),
                  ("H2 閉環合併 FM−MIP", lambda R: f"{R['closed_pool'][0]:+.3f}，閉環有差 {'是' if R['closed_pool'][3] else '否'}")):
        W(f"| {nm} | {f(RF)} | {f(RJ)} |")
    W(f"| H1 敏感度 | {'穩健' if same_f else '依設定而定'}（MIP: A→C）{'' if same_f else '；未反向、兩 95% 區間不重疊'} | 共用設定與自選設定無實質差異 |")
    W("\n## 5. 詮釋清單（計畫未明說、由本分析依最接近條文處理）\n")
    for t in [
        "共用設定 = v3 section 8 表（`ANALYSIS_PLAN_v3.md:252-255`）：BC=B、MIP=A、DDPM=D、FM=D；從列欄位驗證時，jsonl 只在非預設時才寫 lr／act_norm／width 欄（`PROGRESS` 與 run_s1 `--lr` 規格，v3:69），缺省視為 lr 1e-3、minmax、256；lr 欄在所有列都缺省，故 lr 只能驗證為「預設 1e-3」，3e-4 的列一列也沒有。",
        "C3 的格子口徑（v2 section 5.0 只寫「(n_links, 方法) 格子」，`ANALYSIS_PLAN.md:104`）：沿用 analyze_s1a，4 方法 × 6 D = 24 格為判定，另列 FM+MIP。",
        "H2 的 Δ 在哪個示範量取（v2 section 5 H2，`ANALYSIS_PLAN.md:126` 只寫 seed 平均；v3 section 4，`ANALYSIS_PLAN_v3.md:178` 只說沿用）：沿用 analyze_s1a 的 5 網格點等權平均為主，逐示範量另列；二者結論不同時應讀為「依示範量而異」。",
        "H1 敏感度「方向一致」（v3 section 2.4 d，`ANALYSIS_PLAN_v3.md:142`）：計畫沒定義一致的操作化。本分析以 AUC 差斜率的三態方向（正／負／無方向／等價）是否相同判定，並同時並列兩組斜率與區間，供審查者自行另判。",
        "H1 敏感度只重算了 B（AUC，主）與 A（輔助）斜率與 C1–C3；2.4 d 寫「重算 H1 斜率和三態」，故 H2 與 Y 不重算（「H2 不做敏感度分析」，v3:142）。",
        "v2 section 5.0 處置 1 的「無鑑別力」措辭只在 C1 或 C2 成立時使用（`ANALYSIS_PLAN.md:106-107`）；C3 單獨成立不使 H1 失效（`ANALYSIS_PLAN.md:104`），N90 因設限降為輔助、以 AUC 為主。",
        "Tobit 型設限敏感度（v2 section 5 設限退路，`ANALYSIS_PLAN.md:119`）：沿用 v2 的界限分析替代（`analyze_s1a.py:364` 附近），在每個版本的 H1 小節以界限分析報告，僅描述性（找不到 v3 對此的規定）。",
        "Y 線（v2 section 6）：v3 section 4 表（`ANALYSIS_PLAN_v3.md:177`）說各版各自做 Y 判定；沿用 analyze_s1a 的配對與平手規則，v3 的 mmd 來自 `main_v3m_*`（`main_v3_*` 加 `--mmd` 的重跑；`main_v3_*` 本身沒有 mmd 欄位），判讀門檻未新增。",
        "v2 的 J-train 對照：v3 section 5（`ANALYSIS_PLAN_v3.md:194`）指名 `jit_tr_a`（報告 section 12.1）；該檔實際含 6 個 D × 示範量 {50,200,800} × 4 方法 × 3 seeds（216 列），但 v3 section 5 只登記 D∈{3,8}、n=800 的描述性比較，所以只比這些格（5 seeds 對 3 seeds），不做配對；其他格存在但未登記，本報告不比較。",
        "J-train 版的 expert 成功率門檻 0.98（section 2.2，`ANALYSIS_PLAN_v3.md:88`）：兩個版本都檢查並列出，只有 J-train 版的門檻有計畫依據。",
        "v3 section 5 要求「同設定 A 的 FM−MIP 對照」（`ANALYSIS_PLAN_v3.md:199`）：以 v2 `main_a` 當作該對照（該行明說「v2 本身就是這組對照」），沒有為 J-train 另跑。",
    ]:
        W(f"- {t}")
    W("\n## 6. 圖\n")
    for t in ("v3_fig1_auc_vs_D.png：AUC 對 D（v3 fixed／v3 J-train／v2）", "v3_fig2_success_vs_n_fixed.png、v3_fig2_success_vs_n_jit.png：成功率對示範量",
              "v3_fig3_probe_fixed.png、v3_fig3_probe_jit.png：探針 middle 與 Δ", "v3_fig4_h1_diff_compare.png：FM−MIP AUC 差對 D（v2、v3 fixed、敏感度、v3 J-train）"):
        W(f"- `results/s1/{t}`")
    posthoc_A_vs_C(W, RF, RS, 7)
    W("\n## 8. 事後（非登記）替代分析（v3 section 7 步驟 6；以下全部不屬登記判定，不取代 section 4 的結論）\n")
    PH = dict(fixed=posthoc_alt(W, RF, boots, "main_v3_fixed", "8.1"), jit=posthoc_alt(W, RJ, boots, "main_v3_jit", "8.2"))
    (OUT / "main_v3_report.md").write_text("\n".join(L) + "\n\n" + provenance.footer() + "\n")
    figures(RF, RJ, R2, RS)
    js = lambda R: dict(auc=R["auc"], n90=R["n90"], C1=R["C1"], C2=R["C2"], C3=R["C3"], never=R["NEV"].mean((2, 3)).tolist(), top_plus_bottom=R["TB"].mean((2, 3)).tolist(), st_b=R["st_b"], d_pool=R["d_pool"], d_slope=R["d_slope"], st_h2slope=R["st_h2slope"] if "st_h2slope" in R else None, **({"Y": R["Y"]} if R.get("Y") else {}))
    (OUT / "main_v3_summary.json").write_text(json.dumps(dict(fixed=js(RF), jit=js(RJ), sens_fixed_mipC=js(RS), v2=js(R2), integrity_ok=bool(allok), sens_same_direction=bool(same_f), posthoc_alt=PH, meta=provenance.capture()), indent=1, default=float))
    print("wrote", OUT / "main_v3_report.md")


if __name__ == "__main__":
    main()
