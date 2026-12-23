"""diag34 analysis (docs/ANALYSIS_PLAN_diag34.md): Wave 0 reproduction + Wave 1 arms + the machine-gated Wave 2 arms.

Everything the report may say comes from the sentence templates TEMPLATES below (identical text is in the plan, s5; tests check this).
No rule is defined anywhere else.  Free-form judgement sentences are not produced; a slot no rule covers would print RULE_UNCOVERED
(tests enumerate all zone combinations and require that this never happens).

usage: .venv/bin/python scripts/analyze_diag34.py [--selftest] [--boot 2000] [--out results/diag34]
  --selftest : recompute the baseline numbers (G, Gamma, SE, tau) from the existing baseline rows, check zone() at its boundaries, check that every rule
               fires on a synthetic case and that no zone combination is uncovered.  Reads NO results/diag34 file.
  default    : integrity (N3 stops everything) -> selftest -> analysis -> results/diag34/diag34_report.md, diag34_summary.json.
Only results/diag34/dg34_*.jsonl and the baseline files can be read (scripts/diag34_arms.py whitelist).
"""
import argparse, itertools, json, math, re, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag34_arms as AR  # noqa: E402
import diag34_repro_check as RC  # noqa: E402
from analyze_s1a import pct  # noqa: E402  (same percentile helper as the other analyses)
from dpm import provenance  # noqa: E402

ROOT = AR.ROOT
PLAN_MD = ROOT / "docs/ANALYSIS_PLAN_diag34.md"
SEED, BOOT = 20261107, 2000
K1, K2 = 2.4, 4.0
GAMMA_FIXED = 0.3925
LOSS_DOWN, LOSS_VOID = 0.90, 2.0          # K6 'down' = mean ratio <= 0.90 ; N6 void = mean ratio > 2 (capacity / steps arms only)
RATIO_ARMS = {"W34", "S34", "W12", "S12", "WS34", "ALL34"}
RULE_ARMS = ["A1", "R1", "C34", "W34", "S34", "W12", "S12", "C12", "WS34", "ALL34"]      # arms the rule tables speak about (A1v/R1v are descriptive only)
SINGLES = ["A1", "W34", "S34", "C34"]
ZONES = ["2+", "1+", "0", "1-", "2-"]
STATES = ZONES + ["NC", "VOID", "NR"]
INFO = set(ZONES)
LABEL = {"2+": "Z2 上升", "1+": "Z1 上升", "0": "Z0", "1-": "Z1 下降", "2-": "Z2 下降", "NC": "不下結論", "VOID": "作廢", "NR": "未執行"}
# plan s4.2 constants (3 decimals): the recomputed baseline must agree or everything stops
PLAN_THR = {("G", 34): (0.073, 0.122), ("G", 12): (0.092, 0.153), ("FM", 34): (0.059, 0.098), ("MIP", 34): (0.061, 0.101),
            ("FM", 12): (0.041, 0.069), ("MIP", 12): (0.066, 0.110)}
PLAN_SD = {("G", 34): 0.0611, ("G", 12): 0.0765, ("FM", 34): 0.0488, ("MIP", 34): 0.0506, ("FM", 12): 0.0343, ("MIP", 12): 0.0549}
PLAN_MEAN = {("G", 34): -0.2069, ("G", 12): 0.1856}
PLAN_PERN_SE = {(34, 200): 0.0354, (34, 800): 0.0465, (12, 200): 0.0397, (12, 800): 0.0504}


# ================================================================== baseline statistics
def baseline_stats(tab):
    """per-seed vectors (seed_idx 0..7) of FM, MIP, G (mean over n in {200,800}), thresholds, per-n SE, Gamma"""
    S = list(AR.SEEDS)
    bs = dict(cell={}, F={}, M={}, G={}, thr={}, pern_se={}, pern_sd={})
    for m in (AR.METHODS_FM, AR.METHODS_MIP, AR.METHODS_DDPM):
        for D in (12, 34):
            for n in AR.NS:
                bs["cell"][(m, D, n)] = np.array([tab[(m, D, n, s)]["norm_success"] for s in S])
    for D in (12, 34):
        bs["F"][D] = np.mean([bs["cell"][(AR.METHODS_FM, D, n)] for n in AR.NS], 0)
        bs["M"][D] = np.mean([bs["cell"][(AR.METHODS_MIP, D, n)] for n in AR.NS], 0)
        bs["G"][D] = bs["F"][D] - bs["M"][D]
        for q, v in (("G", bs["G"][D]), ("FM", bs["F"][D]), ("MIP", bs["M"][D])):
            sd = float(v.std(ddof=1)); se = math.sqrt(2) * sd / math.sqrt(len(S))        # pairing NOT credited (plan s4.2)
            bs["thr"][(q, D)] = dict(mean=float(v.mean()), sd=sd, se=se, lo=K1 * se, hi=K2 * se)
        for n in AR.NS:
            g = bs["cell"][(AR.METHODS_FM, D, n)] - bs["cell"][(AR.METHODS_MIP, D, n)]
            bs["pern_sd"][(D, n)] = float(g.std(ddof=1))
            bs["pern_se"][(D, n)] = math.sqrt(2) * bs["pern_sd"][(D, n)] / math.sqrt(len(S))
    bs["gamma"] = bs["thr"][("G", 12)]["mean"] - bs["thr"][("G", 34)]["mean"]
    return bs


def check_baseline(bs):
    """differences between the recomputed baseline and the plan's constants (empty list = agrees)"""
    p = []
    for k, (lo, hi) in PLAN_THR.items():
        t = bs["thr"][k]
        if abs(t["lo"] - lo) > 5e-4 or abs(t["hi"] - hi) > 5e-4:
            p.append(f"門檻 {k}：重算 ({t['lo']:.4f},{t['hi']:.4f}) 與計畫 ({lo},{hi}) 不符")
        if abs(t["sd"] - PLAN_SD[k]) > 5e-5:
            p.append(f"sd {k}：重算 {t['sd']:.5f} 與計畫 {PLAN_SD[k]} 不符")
    for k, v in PLAN_MEAN.items():
        if abs(bs["thr"][k]["mean"] - v) > 5e-5:
            p.append(f"基準 G {k}：重算 {bs['thr'][k]['mean']:.5f} 與計畫 {v} 不符")
    if abs(bs["gamma"] - GAMMA_FIXED) > 5e-5:
        p.append(f"Gamma 重算 {bs['gamma']:.5f} 與固定常數 {GAMMA_FIXED} 不符")
    for k, v in PLAN_PERN_SE.items():
        if abs(bs["pern_se"][k] - v) > 5e-5:
            p.append(f"per-n SE {k}：重算 {bs['pern_se'][k]:.5f} 與計畫 {v} 不符")
    return p


# ================================================================== zone (the ONLY place that defines Z0/Z1/Z2; the gate imports this function)
def zone(x, lo, hi, tau_lo, tau_hi):
    """signed zone of an effect x with percentile CI [lo, hi]: '2+','1+','0','1-','2-'.
    Z2: |x|>=tau_hi and the CI excludes 0 (on the side of x). Z1: tau_lo<=|x|<tau_hi with the CI excluding 0, or |x|>=tau_hi with the CI containing 0. Else Z0."""
    if x == 0 or not math.isfinite(x):
        return "0"
    sg = "+" if x > 0 else "-"
    excl = (lo > 0) if x > 0 else (hi < 0)
    ax = abs(x)
    if ax >= tau_hi and excl:
        return "2" + sg
    if (ax >= tau_lo and excl) or ax >= tau_hi:
        return "1" + sg
    return "0"


def is_up(z, level=1):
    return z in (("1+", "2+") if level == 1 else ("2+",))


def is_down(z, level=1):
    return z in (("1-", "2-") if level == 1 else ("2-",))


# ================================================================== per-arm statistics
def boot_idx(n_boot=BOOT, nseed=len(AR.SEEDS)):
    return np.random.default_rng(SEED).integers(0, nseed, (n_boot, nseed))


def summ(v, idx):
    """mean and percentile CI of a per-seed vector; the same index matrix is used for every quantity (plan s4.1)"""
    lo, hi = pct(v[idx].mean(1))
    return float(v.mean()), lo, hi


def arm_stats(arm, rows, tab, bs, idx):
    """rows: {method: [rows]} for this arm.  Returns the per-arm record (zones, deltas, flags inputs)."""
    a = AR.ARMS[arm]; D = a["D"]
    fam = a["family"]
    S = list(AR.SEEDS)
    ser = {}
    for m, rr in rows.items():
        t = {(r["n_demos"], r["seed_idx"]): r for r in rr}
        ser[m] = {n: np.array([t[(n, s)]["norm_success"] for s in S]) for n in AR.NS}
    out = dict(name=arm, D=D, family=fam)
    if fam == "V":                                          # DDPM-v: descriptive only (no zone, no rule)
        m = AR.METHODS_DDPM
        dd = {n: ser[m][n] - bs["cell"][(m, D, n)] for n in AR.NS}
        dv = np.mean([dd[n] for n in AR.NS], 0)
        out.update(delta=summ(dv, idx), per_n={n: float(dd[n].mean()) for n in AR.NS},
                   loss=_loss_info(rows[m], tab, m, D))
        return out
    fm_arm = ser[AR.METHODS_FM]
    mp_arm = ser.get(AR.METHODS_MIP, {n: bs["cell"][(AR.METHODS_MIP, D, n)] for n in AR.NS})        # C arm: MIP not run = baseline
    Fa, Ma = np.mean([fm_arm[n] for n in AR.NS], 0), np.mean([mp_arm[n] for n in AR.NS], 0)
    dF, dM = Fa - bs["F"][D], Ma - bs["M"][D]
    dG = dF - dM
    dGn = {n: (fm_arm[n] - bs["cell"][(AR.METHODS_FM, D, n)]) - (mp_arm[n] - bs["cell"][(AR.METHODS_MIP, D, n)]) for n in AR.NS}
    thr = lambda q: (bs["thr"][(q, D)]["lo"], bs["thr"][(q, D)]["hi"])
    sG, sF, sM = summ(dG, idx), summ(dF, idx), summ(dM, idx)
    zG, zF = zone(sG[0], sG[1], sG[2], *thr("G")), zone(sF[0], sF[1], sF[2], *thr("FM"))
    zM = None if fam == "C" else zone(sM[0], sM[1], sM[2], *thr("MIP"))
    primary = "FM" if fam == "C" else "G"          # C arm: only FM moved (Delta G == Delta FM); its zone uses the FM thresholds
    out.update(primary=primary, dG=sG, dF=sF, dM=None if fam == "C" else sM, zG=zG, zF=zF, zM=zM,
               zP=zF if fam == "C" else zG, dP=sF if fam == "C" else sG, tauP=thr("FM" if fam == "C" else "G"),
               per_n={n: float(dGn[n].mean()) for n in AR.NS}, Garm=summ(Fa - Ma, idx),
               phi=(sF[0] if fam == "C" else sG[0]) / bs["gamma"] if D == 34 else None,
               loss={m: _loss_info(rows[m], tab, m, D) for m in rows})
    return out


def _loss_info(rr, tab, m, D):
    arm_l = np.array([r["final_loss"] for r in rr], float)
    base_l = np.array([tab[(m, D, r["n_demos"], r["seed_idx"])]["final_loss"] for r in rr], float)
    ok = bool(np.isfinite(arm_l).all())
    return dict(arm=float(arm_l.mean()) if ok else float("nan"), base=float(base_l.mean()), finite=ok,
                ratio=float(arm_l.mean() / base_l.mean()) if ok else float("nan"))


def arm_flags(arm, rows, tab, st):
    """N4 (expert), N6 (training failure), N5 (C arm not bit-identical to baseline training), N2 (per-n sign flip, G only)"""
    fl = dict(void4=False, void6=None, n5=None, n2=False)
    fl["void4"] = any(r["expert_success"] < AR.EXPERT_GATE for rr in rows.values() for r in rr)
    reasons = []
    for m, li in st.get("loss", {}).items():
        if not li["finite"]:
            reasons.append(f"{m} 的 final_loss 含 NaN／Inf")
        elif arm in RATIO_ARMS and li["ratio"] > LOSS_VOID:
            reasons.append(f"{m} 的 final_loss 均值為基準的 {li['ratio']:.2f} 倍（>2 倍）")
    fl["void6"] = "；".join(reasons) if reasons else None
    if AR.ARMS[arm]["family"] == "C":
        bad = 0
        for r in rows[AR.METHODS_FM]:
            b = tab[(AR.METHODS_FM, r["n_links"], r["n_demos"], r["seed_idx"])]
            if r["final_loss"] != b["final_loss"] or r["loss_curve"] != b["loss_curve"]:
                bad += 1
        fl["n5"] = bad if bad else None
    return fl


def n2_flag(st, bs):
    """N2 (plan s5): the two n have opposite signs and both |delta_n| >= k x the per-n SE; k = 2 when the arm's primary quantity is Z0 (null noise would otherwise
    trigger it ~18% of the time per arm, review r2 M6), k = 1 when the primary quantity is Z>=1."""
    d2, d8 = st["per_n"][200], st["per_n"][800]
    D = st["D"]
    k = 2.0 if st["zP"] == "0" else 1.0
    return d2 * d8 < 0 and abs(d2) >= k * bs["pern_se"][(D, 200)] and abs(d8) >= k * bs["pern_se"][(D, 800)]


def make_record(arm, st, fl, bs, nr_reason=None):
    r = dict(st); r.update(fl)
    r["run"] = True; r["nr_reason"] = None
    r["n2"] = n2_flag(st, bs)
    return r


def nr_record(arm, reason):
    return dict(name=arm, D=AR.ARMS[arm]["D"], family=AR.ARMS[arm]["family"], run=False, nr_reason=reason, void4=False, void6=None, n5=None, n2=False,
                zP=None, zG=None, zF=None, zM=None)


def eff_state(r):
    if not r["run"]:
        return "NR"
    if r["void4"] or r["void6"]:
        return "VOID"
    if r["n5"] or r["n2"]:
        return "NC"
    return r["zP"]


# ================================================================== gate (shared by scripts/diag34_gate.py and the analysis)
def wave2_decision(recs, cost=None):
    """recs: arm -> record for the Wave 1 main arms (A1,R1,C34,W34,S34). Uses RAW zones (N2 ignored; N4/N6/N5 voids count as 'not up').
    Returns {arm: dict(status, why)} with status RUN / GATE_FALSE / CAP_EXCLUDED, and the booleans that were evaluated (declared leakage, plan s2.4)."""
    def usable(a):
        r = recs[a]
        return r["run"] and not (r["void4"] or r["void6"] or r["n5"])
    def up(a, key):
        return usable(a) and is_up(recs[a][key])
    cond = {"W12": up("W34", "zG") or up("W34", "zF"), "S12": up("S34", "zG") or up("S34", "zF"), "C12": up("C34", "zG") or up("C34", "zF"),
            "WS34": up("W34", "zG") and up("S34", "zG"),
            "ALL34": not any(usable(a) and recs[a]["zP"] == "2+" for a in SINGLES)}
    out, cum = {}, 0.0
    # pre-written priority (plan s2.4): ALL34; then D=12 controls whose D=34 partner is Z2 up (they decide K1/K2/K8/K9), in order C12, W12, S12;
    # then WS34; then the remaining controls (descriptive only), in order C12, W12, S12.  Greedy admission by EXPECTED wall under the 2 h cap.
    partner = {"C12": "C34", "W12": "W34", "S12": "S34"}
    decisive = [c for c in ("C12", "W12", "S12") if cond[c] and usable(partner[c]) and recs[partner[c]]["zP"] == "2+"]
    order = ["ALL34"] + decisive + ["WS34"] + [c for c in ("C12", "W12", "S12") if c not in decisive]
    for arm in AR.WAVE2_ORDER:
        out[arm] = dict(status="GATE_FALSE", gate=False)
    for arm in order:
        if not cond[arm]:
            continue
        w = AR.arm_wall_hours(arm, cost)[0]
        if cum + w <= AR.WAVE2_CAP_H:
            cum += w
            out[arm] = dict(status="RUN", gate=True, wall_exp_h=w)
        else:
            out[arm] = dict(status="CAP_EXCLUDED", gate=True, wall_exp_h=w)
    out["_order"] = order
    return out


# ================================================================== sentence templates (plan s5; the plan file must contain each of these strings)
TEMPLATES = {
    "N3": "完整性或重現核對失敗：{項目}。本診斷不產生判讀。",
    "N4": "{臂} 的專家成功率不足，該臂作廢。",
    "N6": "{臂} 的訓練可能失敗（{原因}），該臂作廢，K5 不適用。",
    "N5": "C 臂的訓練與基準不逐位相同（{格數} 格），不能視為純取樣操縱；{臂} 不產生 C 句，不得歸因取樣步數。",
    "N1": "{臂}：Δ＝{Δ}，95% 區間 [{lo},{hi}]，與噪音不可分。這**不是**『沒有效應』：此設計不能排除 {τ_lo} 以下的效應。",
    "N2": "{臂}：n=200 與 n=800 方向不一致（{Δ200}、{Δ800}），不下結論；該臂的 J／K／C／M／X 句不產生。",
    "N7": "{臂} 未執行（{原因}）。",
    "J1": "A1（D=34，σ 0.02→0.0124）與 R1（D=12，σ 0.02→0.0324）雙向一致：σ 縮小時差上升 {Δ_A1}（φ＝{φ_A1}），σ 放大時差下降 {Δ_R1}。"
          "支持『起點抖動量 σ 是 D 軸上差轉負的貢獻因子之一』。σ、關節擾動量與末端散布在 D=12↔34 同比例變動（三種對齊只差約 4%），本診斷分不開這三者；"
          "機制（M-cue／M-norm）未分。其他因子不因此排除。",
    "J2": "σ 縮小（D=34）時差上升 {Δ_A1}（φ＝{φ_A1}），但 σ 放大（D=12）未使差下降到門檻（R1：{R1}）。因果證據不對稱，不得寫『起點抖動造成』，只能寫『縮小 σ 與差上升同時出現』。",
    "J3": "σ 放大（D=12）使差下降 {Δ_R1}，但 σ 縮小（D=34）未使差上升到門檻（A1：{A1}）。σ 足以使 D=12 變差；未顯示它是 D=34 差的必要來源。",
    "J4": "σ 縮為 0.62 倍（D=34）與放大為 1.62 倍（D=12）時，**差 G** 都沒有可辨識變化（A1：{A1}；R1：{R1}）。在 full 模式、此劑量範圍內，σ 不是本診斷能看見的『差』的因子"
          "（兩端各自的反應見 M 句）；小於 τ_lo（D=34：{τ_lo_A1}；D=12：{τ_lo_R1}）的貢獻不能排除（N1）。",
    "J5": "A1：{A1}；R1：{R1}。有跡象，未達校正門檻，不得寫『有效』或『無效』。",
    "J6": "方向與『σ 大使 FM 相對變差』的預期相反：A1 {Δ_A1}、R1 {Δ_R1}。照列，不解讀為支持；先看 M 歸因。",
    "J7": "A1：{A1}；R1：{R1}。至少一臂作廢、未執行或方向不一致，不產生 J1–J6 的雙向判讀；其餘臂的 Δ 與區照列。",
    "K1": "{X}（FM {FM_X}；MIP {MIP_X}）使 D=34 差上升 {Δ_X}（φ＝{φ_X}）；D=12 對照 {C}（FM {FM_C}；MIP {MIP_C}）兩端皆無可辨識變動。"
          "與『D=34 的{因子}不足』一致且為 D 特定。限制：D=12 的 FM 基準已達 0.909，FM 端可上升的餘地約 0.09，對照的偵測力受限（推論）。"
          "其他軸（深度、lr、act_norm、batch、EMA）未測，不能排除。",
    "K2": "{X}（FM {FM_X}；MIP {MIP_X}）使 D=34 差上升 {Δ_X}（φ＝{φ_X}），D=12 對照 {C} 也有同向變動（FM {FM_C}；MIP {MIP_C}）。"
          "這是一般性改善的跡象，不能用來解釋差隨 D 變。（D=12 對照以 Δ_FM、Δ_MIP 的區判斷，不用 G，以避開 FM 天花板。）",
    "K3": "寬度×4（W34：{W34}）與步數×3（S34：{S34}）各自在 D=34 都沒有可辨識變化{WS_子句}。在測試範圍內，單獨放大寬度或步數不是 D=34 差的主因"
          "（小於 τ_lo 的效應不能排除，N1）。深度、lr、act_norm、更大倍率未測。",
    "K4": "需要寬度與步數並用才有可辨識上升（W34：{W34}；S34：{S34}；WS34：{WS34}）。WS34 無 D=12 對照，不能分辨 D 特定或一般性改善。",
    "K5": "{X} 使 D=34 差下降 {Δ_X}。照列；先看 M 歸因。不推測原因。",
    "K6": "（描述）final_loss 均值：FM {FM_loss}；MIP {MIP_loss}。以『均值降幅≥10%（比值≤0.90）』為『下降』：FM {FM_判}；MIP {MIP_判}。"
          "final_loss 是最後一個 minibatch 的單點值，僅供描述，不給判語。",
    "K7": "{X}：{X全}。有跡象，未達校正門檻，不得寫『有效』或『無效』。{對照子句}",
    "K8": "{X}（FM {FM_X}；MIP {MIP_X}）使 D=34 差上升 {Δ_X}，但 D=12 對照 {C} 的變動使差下降（FM {FM_C}；MIP {MIP_C}）。方向相反；照列，不推測原因。",
    "K9": "{X} 使 D=34 差上升 {Δ_X}；D=12 對照 {C} 兩端有方向相反的可辨識變動（FM {FM_C}；MIP {MIP_C}）。不能分辨 D 特定或一般性改善。",
    "K10": "{X} 使 D=34 差上升 {Δ_X}（φ＝{φ_X}）；D=12 對照 {C} {原因}，因此不能分辨 D 特定或一般性改善。",
    "K11": "WS34 亦使差上升 {Δ_WS34}，但它同時含 W 與 S，不獨立計入 X3／X4。WS34 無 D=12 對照，不能分辨 D 特定或一般性改善。",
    "K12": "D=12 對照 {C}（描述，不下 D 特定判語）：ΔG {G_C}；FM {FM_C}；MIP {MIP_C}。",
    "C1": "FM 的 Euler 步數 20→100 使 D=34 差上升 {Δ_C34}（φ＝{φ_C34}；＝FM 自己的 Δ，MIP 未動）。訓練與基準逐位相同（已核對），為純取樣效應。DDPM-v 的 DDIM 步數未測。{C12子句}",
    "C2": "FM 取樣步數 20→100 無可辨識變化（{C34}）。在本設計能看見的範圍內（小於 τ_lo 的效應不能排除，N1），Euler 離散誤差不是 D=34 差的主因（僅限 FM）。",
    "C3": "更多取樣步數使 D=34 差下降 {Δ_C34}。照列，不解讀。",
    "C4": "FM 的 Euler 步數 20→100：{C34}。有跡象，未達校正門檻，不得寫『有效』或『無效』。{C12子句}",
    "M0": "{臂}：差的變動未落在任一端（Δ_FM {FM}；Δ_MIP {MIP}，皆未達 Z1）；不歸給任何一端。",
    "M1": "{臂}：差的變動來自 FM 端（Δ_FM＝{FM}；Δ_MIP＝{MIP}）。",
    "M2": "{臂}：差的變動來自 **MIP 端**（Δ_MIP＝{MIP}；Δ_FM＝{FM}）：是 MIP 對該改動的反應，不是 FM 缺陷被修好或加重。",
    "M3": "{臂}：兩端同向變動（Δ_FM＝{FM}；Δ_MIP＝{MIP}）；差的變動 {Δ} 是兩端相抵的結果，該改動對兩個方法都有影響，不得歸給單一方法。",
    "M4": "{臂}：兩端反向變動，差被放大（Δ_FM＝{FM}；Δ_MIP＝{MIP}）；不得歸給單一方法。",
    "M5": "MIP 端對 σ 有可辨識反應（Δ_MIP 達 Z2），因此 FM−MIP 差在 D 軸上的變化中，MIP 自己隨 σ 的變化可能是貢獻之一（推論，僅限 σ 軸；不改寫第一平台的凍結判讀）。",
    "M7": "{臂}：差本身為 Z0；端點有跡象（Δ_FM＝{FM}；Δ_MIP＝{MIP}），只描述，不歸因。",
    "M6": "ALL34 的 FM 端同時含取樣步數 100，MIP 端無對應項，兩端改動不對稱；Δ_FM 與 Δ_MIP 不是同一劑量的對稱比較。",
    "X1": "本診斷涵蓋的三類因子——起點抖動 σ（×0.62）、容量與訓練量（寬度×4、步數×3）、FM 取樣步數（20→100）——單獨與全部合併都沒有使 D=34 差上升到校正門檻（Z2）"
          "（ALL34：{ALL34}；φ＝{φ_ALL34}）。與『差的來源不在這三類因子內』一致。本設計對回升小於約 0.15 的效應檢定力不足（§4.4），Z0 不等於無效。**未測的軸**：深度、lr、act_norm 其他寫法、batch、EMA、調參本身、更大倍率、"
          "n≥3200、n≤50；BC-MLP；D=12 與 34 以外的 D；null 模式與其他抖動型式；DDPM-v 的 W／S／C。**不得寫成『方法對 D 的性質』。**",
    "X2": "僅在所有因子一起改動時才有可辨識上升（ALL34：{ALL34}；各單一臂：A1 {A1}；W34 {W34}；S34 {S34}；C34 {C34}）。不能歸因單一因子；加性與交互作用本設計分不開。",
    "X3": "{清單} 各自使 D=34 差上升（{Δ清單}）。**不排序、不給貢獻百分比。** 僅當兩臂 Δ 差 ≥0.122（＝τ_hi(G, D=34)＝4.0×0.0306）才可寫『甲大於乙』。{ALL34子句}",
    "X4": "{臂} 是唯一使 D=34 差上升到可辨識的單一因子（{Δ_臂}）。其餘單一因子：{其餘}。{ALL34子句}",
    "X5": "G(ALL34)＝{均值}，95% 區間 [{lo},{hi}]。{判語}（僅描述）",
    "X6": "多個因子各有同向跡象但均未達校正門檻（{清單}）。本設計檢定力不足以判斷是否累加（§4.4）；ALL34 為 {區}。",
    "X7": "ALL34（{ALL34}；φ＝{φ_ALL34}）有跡象，未達校正門檻；不得寫『差的來源不在這三類因子內』，也不得寫『有效』。單一因子皆未達 Z2。",
    "X9": "下列臂作廢、不下結論或未執行：{清單}。因此不產生 X1／X2 的組合判讀；已有的單臂 Δ 與區照列。",
}
X5_PHRASES = {"neg": "合併後 FM−MIP 在 D=34 仍為負", "zero": "合併後與 0 不可分", "pos": "合併後為正"}
X3_ALL34_RUN = "ALL34：{ALL34}；{比較}"
RULE_UNCOVERED = "規則未涵蓋"


# ================================================================== sentence engine
def f3(x):
    return f"{x:+.3f}"


def fmt_full(r, key="dP", zkey="zP"):
    d, lo, hi = r[key]
    return f"Δ＝{f3(d)}（95% [{f3(lo)}, {f3(hi)}]，{LABEL[r[zkey]]}）"


def fmt_end(r, key, zkey):
    if r.get(key) is None:
        return "不適用"
    d, lo, hi = r[key]
    return f"{f3(d)}（[{f3(lo)}, {f3(hi)}]，{LABEL[r[zkey]]}）"


def fmt_eff(r):
    """like fmt_full but labelled with the EFFECTIVE state (void / no conclusion / not run / zone) - used where the raw zone must not be shown (J7)"""
    if not r["run"]:
        return "未執行"
    d, lo, hi = r["dP"]
    return f"Δ＝{f3(d)}（95% [{f3(lo)}, {f3(hi)}]，有效狀態：{LABEL[eff_state(r)]}）"


def ctrl_cat(c):
    """D=12 control: 'NA' (not usable) or what its two ends did (plan s5 K): none / up / down / mixed. Uses Delta_FM and Delta_MIP zones, not G (FM ceiling at D=12)."""
    if c is None or eff_state(c) not in INFO:
        return "NA"
    up = is_up(c["zF"]) or is_down(c["zM"] or "0")
    dn = is_down(c["zF"]) or is_up(c["zM"] or "0")
    return "mixed" if up and dn else "up" if up else "down" if dn else "none"


def _ctx(R):
    c = {}
    for a, r in R.items():
        if not r["run"] or r.get("zP") is None:
            c[a] = "未執行"; c[f"Δ_{a}"] = "n/a"; c[f"φ_{a}"] = "n/a"; c[f"FM_{a}"] = "n/a"; c[f"MIP_{a}"] = "n/a"; c[f"G_{a}"] = "n/a"; c[f"τ_lo_{a}"] = "n/a"
            continue
        c[a] = fmt_full(r)
        c[f"Δ_{a}"] = f3(r["dP"][0])
        c[f"φ_{a}"] = "n/a" if r.get("phi") is None else f"{r['phi']:+.2f}"
        c[f"FM_{a}"] = fmt_end(r, "dF", "zF")
        c[f"MIP_{a}"] = fmt_end(r, "dM", "zM")
        c[f"G_{a}"] = fmt_end(r, "dG", "zG")
        c[f"τ_lo_{a}"] = f"{r['tauP'][0]:.3f}"
    return c


def loss_judge(li):
    return "下降" if li["finite"] and li["ratio"] <= LOSS_DOWN else "未下降"


def evaluate(R):
    """R: arm -> record (all of RULE_ARMS; non-executed arms via nr_record). Returns the list of sentences {id, arms, text}.
    Slots (every one must be non-empty for every zone combination): per-arm headline (N* or family sentence), J (A1,R1), X."""
    ctx0 = _ctx(R)
    out = []
    state = {a: eff_state(R[a]) for a in RULE_ARMS}
    def add(rid, arms, **loc):
        c = dict(ctx0); c.update(loc)
        out.append(dict(id=rid, arms=list(arms), text=TEMPLATES[rid].format_map(c)))

    # ---- N: data / validity, per arm (precedence: N before everything)
    for a in RULE_ARMS:
        r = R[a]
        if not r["run"]:
            add("N7", [a], 臂=a, 原因=r["nr_reason"] or "原因未記錄"); continue
        if r["void4"]:
            add("N4", [a], 臂=a)
        if r["void6"]:
            add("N6", [a], 臂=a, 原因=r["void6"])
        if r["void4"] or r["void6"]:
            continue
        if r["n5"]:
            add("N5", [a], 臂=a, 格數=r["n5"])
        elif r["n2"]:
            add("N2", [a], 臂=a, Δ200=f3(r["per_n"][200]), Δ800=f3(r["per_n"][800]))
        if r["zP"] == "0" and not r["n5"]:
            d, lo, hi = r["dP"]
            add("N1", [a], 臂=a, Δ=f3(d), lo=f3(lo), hi=f3(hi), τ_lo=f"{r['tauP'][0]:.3f}")

    # ---- J (A1, R1)
    sA, sR = state["A1"], state["R1"]
    if not (sA in INFO and sR in INFO):
        add("J7", ["A1", "R1"], A1=fmt_eff(R["A1"]), R1=fmt_eff(R["R1"]))
    else:
        j123 = False
        if sA == "2+" and sR == "2-":
            add("J1", ["A1", "R1"]); j123 = True
        elif sA == "2+":
            add("J2", ["A1", "R1"]); j123 = True
        elif sR == "2-":
            add("J3", ["A1", "R1"]); j123 = True
        if sA == "0" and sR == "0":
            add("J4", ["A1", "R1"])
        if not j123 and (sA in ("1+", "1-") or sR in ("1+", "1-")):
            add("J5", ["A1", "R1"])
        if is_down(sA) or is_up(sR):
            add("J6", ["A1", "R1"])

    # ---- K (W34, S34, WS34) and C (C34), with the D=12 controls
    def ctl_clause(c):
        r = R[c]
        if eff_state(r) in INFO:
            return f"D=12 對照 {c}：ΔG {ctx0['G_' + c]}；FM {ctx0['FM_' + c]}；MIP {ctx0['MIP_' + c]}（描述，不下 D 特定判語）。"
        return f"D=12 對照 {c} 未提供（{LABEL[eff_state(r)]}{'：' + r['nr_reason'] if r.get('nr_reason') else ''}）。"
    for X, C, factor in (("W34", "W12", "寬度"), ("S34", "S12", "訓練量（步數）")):
        s = state[X]
        if s == "2+":
            cat = ctrl_cat(R[C])
            loc = dict(X=X, C=C, 因子=factor, FM_X=ctx0["FM_" + X], MIP_X=ctx0["MIP_" + X], Δ_X=ctx0["Δ_" + X], φ_X=ctx0["φ_" + X],
                       FM_C=ctx0["FM_" + C], MIP_C=ctx0["MIP_" + C])
            if cat == "NA":
                add("K10", [X, C], X=X, C=C, Δ_X=ctx0["Δ_" + X], φ_X=ctx0["φ_" + X], 原因=("未執行：" + (R[C]["nr_reason"] or "原因未記錄")) if not R[C]["run"] else f"為{LABEL[eff_state(R[C])]}")
            else:
                add({"none": "K1", "up": "K2", "down": "K8", "mixed": "K9"}[cat], [X, C], **loc)
        elif s == "1+":
            add("K7", [X, C], X=X, X全=ctx0[X], 對照子句=ctl_clause(C))
        elif is_down(s):
            add("K5", [X], X=X, Δ_X=ctx0["Δ_" + X])
        if s in INFO:
            li = {m: R[X]["loss"][m] for m in (AR.METHODS_FM, AR.METHODS_MIP)}
            add("K6", [X], FM_loss=_loss_txt(li[AR.METHODS_FM]), MIP_loss=_loss_txt(li[AR.METHODS_MIP]),
                FM_判=loss_judge(li[AR.METHODS_FM]), MIP_判=loss_judge(li[AR.METHODS_MIP]))
        if R[C]["run"] and eff_state(R[C]) in INFO:
            add("K12", [C], C=C, G_C=ctx0["G_" + C], FM_C=ctx0["FM_" + C], MIP_C=ctx0["MIP_" + C])
    sW, sS, sWS = state["W34"], state["S34"], state["WS34"]
    if sW == "0" and sS == "0" and sWS in ("NR", "0"):
        add("K3", ["W34", "S34", "WS34"], WS_子句=("；兩者並用（WS34）依閘門未執行，並用的效果未測" if sWS == "NR" else f"；並用（WS34：{ctx0['WS34']}）亦無可辨識變化"))
    if sWS == "2+":
        if sW != "2+" and sS != "2+":
            add("K4", ["W34", "S34", "WS34"])
        else:
            add("K11", ["WS34"])
    elif sWS == "1+":
        add("K7", ["WS34"], X="WS34", X全=ctx0["WS34"], 對照子句="WS34 無 D=12 對照。")
    elif is_down(sWS):
        add("K5", ["WS34"], X="WS34", Δ_X=ctx0["Δ_WS34"])
    if sWS in INFO:
        li = {m: R["WS34"]["loss"][m] for m in (AR.METHODS_FM, AR.METHODS_MIP)}
        add("K6", ["WS34"], FM_loss=_loss_txt(li[AR.METHODS_FM]), MIP_loss=_loss_txt(li[AR.METHODS_MIP]),
            FM_判=loss_judge(li[AR.METHODS_FM]), MIP_判=loss_judge(li[AR.METHODS_MIP]))
    sC = state["C34"]
    c12 = ctl_clause("C12") if R["C12"]["run"] and eff_state(R["C12"]) in INFO else (
        f"C12 未執行或未提供（{R['C12']['nr_reason'] or LABEL[eff_state(R['C12'])]}），不能分辨 D 特定或一般性改善。")
    if sC == "2+":
        add("C1", ["C34", "C12"], C12子句=c12)
    elif sC == "1+":
        add("C4", ["C34", "C12"], C12子句=c12)
    elif sC == "0":
        add("C2", ["C34"])
    elif is_down(sC):
        add("C3", ["C34"])
    if R["C12"]["run"] and eff_state(R["C12"]) in INFO:
        add("K12", ["C12"], C="C12", G_C=ctx0["G_C12"], FM_C=ctx0["FM_C12"], MIP_C=ctx0["MIP_C12"])

    # ---- M (two-ends attribution) for informative non-C arms with any Z>=1
    for a in RULE_ARMS:
        r = R[a]
        if state[a] not in INFO or r["family"] == "C":
            continue
        zf, zm, zp = r["zF"], r["zM"], r["zP"]
        if zp == "0" and zf == "0" and zm == "0":
            continue
        loc = dict(臂=a, FM=ctx0["FM_" + a], MIP=ctx0["MIP_" + a], Δ=ctx0["Δ_" + a])
        if zf != "0" and zm != "0":
            mid = "M3" if (zf[1] == zm[1]) else "M4"
        elif zp == "0":                                    # primary Z0, exactly one end Z>=1: describe only (review r2 M4)
            mid = "M7"
        elif zf != "0":
            mid = "M1"
        elif zm != "0":
            mid = "M2"
        else:
            mid = "M0"
        add(mid, [a], **loc)
        if a in ("A1", "R1") and zm in ("2+", "2-") and mid in ("M2", "M3"):
            add("M5", [a])
    if state["ALL34"] in INFO:
        add("M6", ["ALL34"])

    # ---- X
    sing = {a: state[a] for a in SINGLES}
    ups = [a for a in SINGLES if sing[a] == "2+"]
    sALL = state["ALL34"]
    def all_clause():
        if sALL == "NR":
            return "ALL34 依閘門未執行（已有臂 Z2 上升）。"
        if sALL not in INFO:
            return f"ALL34 {LABEL[sALL]}，不比較。"
        mx = max(R[a]["dP"][0] for a in ups)
        d = R["ALL34"]["dP"][0]
        cmp_ = ("合併不比最佳單一臂更好，非加性" if d - mx < 0.122 else "合併明顯大於最佳單一臂（差≥0.122）")
        return X3_ALL34_RUN.format(ALL34=ctx0["ALL34"], 比較=cmp_)
    if len(ups) >= 2:
        add("X3", ups, 清單="、".join(ups), Δ清單="；".join(f"{a} {ctx0['Δ_' + a]}" for a in ups), ALL34子句=all_clause())
    elif len(ups) == 1:
        a = ups[0]
        rest = "；".join(f"{b} {LABEL[sing[b]]}" for b in SINGLES if b != a)
        add("X4", [a], 臂=a, 其餘=rest, ALL34子句=all_clause(), **{f"Δ_臂": ctx0["Δ_" + a]})
    else:
        all_info = all(sing[a] in INFO for a in SINGLES)
        if sALL == "2+" and all_info:
            add("X2", SINGLES + ["ALL34"])
        elif all_info and sALL in ("0", "1-", "2-"):
            add("X1", SINGLES + ["ALL34"])
        elif all_info and sALL == "1+":
            add("X7", SINGLES + ["ALL34"])
        else:                                              # incl. ALL34 Z2 up while some single arm is not informative (X5 is added below)
            bad = [a for a in SINGLES + ["ALL34"] if (sing.get(a, sALL)) not in INFO]
            add("X9", bad, 清單="、".join(f"{a}（{LABEL[state[a]]}）" for a in bad))
        n1p = [a for a in SINGLES if sing[a] == "1+"]
        n1m = [a for a in SINGLES if sing[a] == "1-"]
        for grp in (n1p, n1m):
            if len(grp) >= 2:
                add("X6", grp, 清單="、".join(grp), 區=LABEL[sALL])
    if sALL == "2+":
        lo, hi = R["ALL34"]["Garm"][1], R["ALL34"]["Garm"][2]
        ph = X5_PHRASES["neg"] if hi < 0 else X5_PHRASES["pos"] if lo > 0 else X5_PHRASES["zero"]
        add("X5", ["ALL34"], 均值=f3(R["ALL34"]["Garm"][0]), lo=f3(lo), hi=f3(hi), 判語=ph)

    # ---- coverage guard: every arm is mentioned (A1/R1 may be covered by the J slot), J slot and X slot non-empty
    mentioned = {a for s_ in out for a in s_["arms"]}
    has_j = any(s_["id"].startswith("J") for s_ in out)
    for a in RULE_ARMS:
        if a not in mentioned and not (a in ("A1", "R1") and has_j):
            out.append(dict(id="UNCOVERED", arms=[a], text=f"{RULE_UNCOVERED}：{a}（{state[a]}）"))
    if not has_j:
        out.append(dict(id="UNCOVERED", arms=["A1", "R1"], text=f"{RULE_UNCOVERED}：J（{sA}、{sR}）"))
    if not any(s_["id"].startswith("X") for s_ in out):
        out.append(dict(id="UNCOVERED", arms=["X"], text=f"{RULE_UNCOVERED}：X"))
    return out


def _loss_txt(li):
    return f"{li['arm']:.4g} vs 基準 {li['base']:.4g}（比值 {li['ratio']:.2f}）" if li["finite"] else "含 NaN／Inf"


# ================================================================== synthetic records (tests / selftest)
def synth_record(arm, zP="0", zF=None, zM=None, run=True, void4=False, void6=None, n5=None, n2=False, nr_reason="閘門條件未成立", loss_ratio=1.0):
    """record with representative numbers for a zone; zF/zM default to zP-compatible values"""
    if not run:
        return nr_record(arm, nr_reason)
    fam = AR.ARMS[arm]["family"]
    D = AR.ARMS[arm]["D"]
    q = lambda z, tl, th: {"0": 0.2 * tl, "1+": (tl + th) / 2, "2+": 1.2 * th, "1-": -(tl + th) / 2, "2-": -1.2 * th}[z]
    tauG, tauF, tauM = (0.073, 0.122), (0.059, 0.098), (0.061, 0.101)
    if D == 12:
        tauG, tauF, tauM = (0.092, 0.153), (0.041, 0.069), (0.066, 0.110)
    def ci(z, t):
        x = q(z, *t)
        return (x, -0.03, 0.03) if z == "0" else (x, x - 0.01, x + 0.01)
    zF = zF if zF is not None else (zP if fam == "C" else "0")
    if fam == "C":
        zM = None
    else:
        zM = zM if zM is not None else "0"
    li = lambda: dict(arm=0.62 * loss_ratio, base=0.62, finite=True, ratio=loss_ratio)
    tP = tauF if fam == "C" else tauG
    rec = dict(name=arm, D=D, family=fam, run=True, nr_reason=None, void4=void4, void6=void6, n5=n5, n2=n2,
               zP=zP, zG=zP if fam != "C" else zP, zF=zF, zM=zM, primary="FM" if fam == "C" else "G",
               dP=ci(zP, tP), tauP=tP, dG=ci(zP, tauG), dF=ci(zF, tauF), dM=None if fam == "C" else ci(zM, tauM),
               per_n={200: q(zP, *tP), 800: q(zP, *tP)}, Garm=(-0.1, -0.15, -0.05), phi=(q(zP, *tP) / GAMMA_FIXED) if D == 34 else None,
               loss={m: li() for m in AR.ARMS[arm]["methods"]})
    return rec


def synth_world(**states):
    """all RULE_ARMS records; states[arm] = zone string, or 'NC'/'VOID'/'NR', or (zP, zF, zM) tuple"""
    R = {}
    for a in RULE_ARMS:
        s = states.get(a, "0" if a in SINGLES + ["R1"] else "NR")
        zF = zM = None
        if isinstance(s, tuple):
            s, zF, zM = s
        if s == "NR":
            R[a] = synth_record(a, run=False)
        elif s == "VOID":
            R[a] = synth_record(a, "0", void4=True)
        elif s == "VOID6":
            R[a] = synth_record(a, "2+" if a != "R1" else "2-", void6="FlowMatching 的 final_loss 含 NaN／Inf")
        elif s == "NC5":
            R[a] = synth_record(a, "2+", n5=3)
        elif s == "NC":
            R[a] = synth_record(a, "1+", n2=True)
        else:
            R[a] = synth_record(a, s, zF=zF, zM=zM)
    return R


# ================================================================== integrity + pipeline
def pinned_sha():
    try:
        return subprocess.run(["git", "rev-parse", "-q", "--verify", f"{AR.PLAN_TAG}^{{commit}}"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
    except Exception:
        return None


def load_data():
    """all manifest files that exist (missing -> [])"""
    data = {tag: AR.read_rows(AR.tag_path(tag)) for tag, sp in AR.TAGSPEC.items() if sp["kind"] in ("arm", "repro")}
    return data


def unexpected_files():
    known = {AR.tag_path(t).name for t, sp in AR.TAGSPEC.items() if sp["kind"] in ("arm", "repro")}
    return sorted(p.name for p in AR.DG.glob("dg34_*.jsonl") if p.name not in known) if AR.DG.exists() else []


def _rows_of(data, arm):
    return {m: data.get(AR.tag_of(arm, m), []) for m in AR.ARMS[arm]["methods"]}


def wave1(data, tab, sha=None, n_boot=BOOT, extra_unexpected=(), tree_diff=()):
    """integrity (baseline, Wave 0 reproduction, Wave 1 rows) and the Wave 1 statistics. Returns dict(stop=[...]) or dict(stop=None, bs, idx, stats, recs).
    The expert gate is a per-arm void (N4) here, not a stop."""
    bs = baseline_stats(tab)
    probs = check_baseline(bs)
    probs += [f"未列入清單的檔案 {f}" for f in extra_unexpected]
    probs += [f"腳本與 tag 不同：{f}（plan s10.3：tag 之後腳本不得變更）" for f in tree_diff]
    rp, _ = RC.compare(data, tab)
    probs += rp
    if data.get(AR.REPRO2_TAG):                                       # the cell the w2 job re-ran at its start (plan s8.1)
        rp2, _ = RC.compare2(data[AR.REPRO2_TAG])
        p2, _ = AR.check_tag(AR.REPRO2_TAG, sha, rows=data[AR.REPRO2_TAG])
        probs += rp2 + p2
    for m in (AR.METHODS_FM, AR.METHODS_MIP):
        p, _ = AR.check_tag(f"dg34_repro_{m}", sha, rows=data.get(f"dg34_repro_{m}", []))
        probs += p
    for arm in AR.WAVE1_ORDER:
        for m, rr in _rows_of(data, arm).items():
            p, _ = AR.check_tag(AR.tag_of(arm, m), sha, rows=rr, expert=False)
            probs += p
    if probs:
        return dict(stop=probs, bs=bs)
    idx = boot_idx(n_boot)
    stats, recs = {}, {}
    for arm in AR.WAVE1_ORDER:
        rows = _rows_of(data, arm)
        stats[arm] = arm_stats(arm, rows, tab, bs, idx)
        if AR.ARMS[arm]["family"] != "V":
            recs[arm] = make_record(arm, stats[arm], arm_flags(arm, rows, tab, stats[arm]), bs)
    return dict(stop=None, bs=bs, idx=idx, stats=stats, recs=recs)


NR_REASONS = {"GATE_FALSE": "閘門條件未成立（事前寫定，由程式判斷）", "CAP_EXCLUDED": "閘門通過但超過 Wave 2 牆鐘上限 2 小時（事前排除）"}


def analyze(data, tab, sha=None, n_boot=BOOT, extra_unexpected=(), tree_diff=(), w2done=None):
    """data: {tag: rows}. w2done: the parsed wave2_done.json (None = file missing: w2 not finished -> interim report). Returns dict(stop=[problems]) or the full result.
    Reads no file itself."""
    w1 = wave1(data, tab, sha, n_boot, extra_unexpected, tree_diff)
    if w1["stop"]:
        return w1
    bs, idx, stats, recs = w1["bs"], w1["idx"], w1["stats"], w1["recs"]
    dec = wave2_decision({a: recs[a] for a in AR.WAVE1_MAIN})
    probs = []
    interim = w2done is None
    if w2done is not None and sha and w2done.get("sha") not in (None, "", sha):
        probs.append(f"wave2_done.json 的 sha {str(w2done.get('sha'))[:9]} 與釘住的 sha {sha[:9]} 不同")
    ran, skipped = set((w2done or {}).get("ran", [])), set((w2done or {}).get("skipped", []))
    for arm in AR.WAVE2_ORDER:
        rr = _rows_of(data, arm)
        n = sum(len(v) for v in rr.values())
        if dec[arm]["status"] != "RUN":
            if n:
                probs.append(f"{arm}：閘門判定不應執行（{dec[arm]['status']}），但存在 {n} 列")
            if arm in ran:
                probs.append(f"{arm}：wave2_done.json 記為已執行，但閘門判定不應執行（{dec[arm]['status']}）")
            recs[arm] = nr_record(arm, NR_REASONS[dec[arm]["status"]])
            continue
        want = 16 * len(AR.ARMS[arm]["methods"])
        if not interim:                                                   # w2 finished: its record says what happened to every gate-approved arm
            if arm in skipped and not n:
                recs[arm] = nr_record(arm, "閘門通過，但 w2 job 依牆鐘上限略過（SKIP；wave2_done.json 記錄）"); continue
            if arm in skipped:
                probs.append(f"{arm}：wave2_done.json 記為略過，但存在 {n} 列")
                continue
            if arm not in ran:
                probs.append(f"{arm}：閘門通過，但 wave2_done.json 既未記為已執行也未記為略過")
                continue
            if n < want:
                probs.append(f"{arm}：wave2_done.json 記為已執行，但只有 {n}/{want} 列")
                continue
        elif n == 0:
            recs[arm] = nr_record(arm, "閘門通過但 w2 尚未完成（wave2_done.json 缺：未送出、被中斷或仍在跑）")
            continue
        elif n < want:
            recs[arm] = nr_record(arm, f"閘門通過但未完成（{n}/{want} 格；wave2_done.json 缺：w2 被中斷或仍在跑）；不分析部分資料")
            continue
        for m, r_ in rr.items():
            p, _ = AR.check_tag(AR.tag_of(arm, m), sha, rows=r_, expert=False)
            probs += p
        if probs:
            continue
        stats[arm] = arm_stats(arm, rr, tab, bs, idx)
        recs[arm] = make_record(arm, stats[arm], arm_flags(arm, rr, tab, stats[arm]), bs)
    if probs:
        return dict(stop=probs, bs=bs)
    return dict(stop=None, bs=bs, recs=recs, stats=stats, decision=dec, sentences=evaluate({a: recs[a] for a in RULE_ARMS}), idx_n=n_boot,
                interim=interim, w2done=w2done)


# ================================================================== selftest
def plan_text():
    return PLAN_MD.read_text() if PLAN_MD.exists() else ""


def selftest(check_plan=True):
    """returns list of (name, ok, detail). Reads baseline rows only."""
    res = []
    ok = lambda name, cond, detail="": res.append((name, bool(cond), detail))
    tab = AR.baseline_table()
    ok("baseline rows: 3 methods x 2 D x 2 n x 8 seeds = 96", len(tab) == 96, str(len(tab)))
    bs = baseline_stats(tab)
    p = check_baseline(bs)
    ok("baseline G(34)=-0.2069, G(12)=+0.1856, Gamma=0.3925, SE/tau (plan s4.2, 3 decimals), per-n SE", not p, "; ".join(p))
    ok("Gamma is the fixed constant 0.3925", abs(bs["gamma"] - GAMMA_FIXED) < 5e-5, f"{bs['gamma']:.5f}")
    # zone boundaries
    t = (0.073, 0.122)
    cases = [((0.0, -0.1, 0.1), "0"), ((t[0] - 1e-9, 0.01, 0.2), "0"), ((t[0], 0.01, 0.2), "1+"), ((t[1] - 1e-9, 0.01, 0.2), "1+"), ((t[1], 0.01, 0.2), "2+"),
             ((t[1], -0.01, 0.3), "1+"), ((-t[0], -0.2, -0.01), "1-"), ((-t[1], -0.3, -0.01), "2-"), ((-t[1], -0.3, 0.01), "1-"), ((0.5, 0.4, 0.6), "2+"), ((t[0], -0.01, 0.2), "0")]
    bad = [(c, zone(*c[0], *t), c[1]) for c in cases if zone(*c[0], *t) != c[1]]
    ok("zone() at 0, tau_lo-eps, tau_lo, tau_hi-eps, tau_hi and CI-contains-0", not bad, str(bad))
    # rules: exhaustive enumeration, no uncovered slot, every rule fires
    unc, fired = enumerate_rules()
    ok("rule enumeration: no uncovered slot", not unc, str(unc[:3]))
    never = sorted(set(TEMPLATES) - fired - {"N3"})
    ok("every rule (except N3, raised by the pipeline) fires on a synthetic case", not never, str(never))
    if check_plan:
        txt = plan_text()
        miss = [k for k, v in TEMPLATES.items() if v not in txt and k not in ("X3",)]
        # X3 contains the plan's own clause text, checked separately
        ok("plan file contains every sentence template verbatim", not miss and TEMPLATES["X3"] in txt, str(miss))
    return res


def enumerate_rules():
    """enumerate zone combinations; returns (uncovered list, set of rule ids that fired)"""
    fired, unc = set(), []
    def run(R):
        s = evaluate(R)
        for x in s:
            fired.add(x["id"])
            if x["id"] == "UNCOVERED":
                unc.append((x["text"], {a: eff_state(R[a]) for a in RULE_ARMS}))
        return s
    # J slot: all 7 x 7 states of A1,R1
    for sa, sr in itertools.product(ZONES + ["NC", "VOID"], repeat=2):
        run(synth_world(A1=sa, R1=sr))
    # X slot: singles (7 states each, no NR) x ALL34 (8 states)
    sing_states = ZONES + ["NC", "VOID"]
    for ss in itertools.product(sing_states, repeat=4):
        for sa in STATES:
            run(synth_world(**dict(zip(SINGLES, ss)), ALL34=sa))
    # arm headline slot: W34 / S34 with their ends (5 x 5 zones), every state, and every kind of D=12 control
    controls = ["NR", "VOID", "NC", ("0", "0", "0"), ("0", "2+", "0"), ("0", "0", "2-"), ("0", "1-", "0"), ("0", "0", "1+"), ("0", "2+", "2+")]
    for X, C in (("W34", "W12"), ("S34", "S12")):
        for s_ in STATES:
            for zf, zm in itertools.product(ZONES, ZONES):
                for cv in controls:
                    run(synth_world(**{X: (s_, zf, zm) if s_ in ZONES else s_, C: cv}))
    for s_ in STATES:                                                        # WS34 with W34/S34 states, C34 with its control
        for sw, ss_ in itertools.product(ZONES, ZONES):
            run(synth_world(WS34=s_, W34=sw, S34=ss_))
        for cc in STATES:
            run(synth_world(C34=s_, C12=cc))
    for a in RULE_ARMS:                                                        # N6 on every arm, N5 on the C arms (alone and with the other arms informative)
        run(synth_world(**{a: "VOID6"}))
        if AR.ARMS[a]["family"] == "C":
            run(synth_world(**{a: "NC5"}))
            run(synth_world(**{a: "NC5", "A1": "2+", "R1": "2-"}))
    # M slot: A1/R1 with all (zP, zF, zM)
    for zp, zf, zm in itertools.product(ZONES, ZONES, ZONES):
        run(synth_world(A1=(zp, zf, zm), R1=(zm, zf, zp)))
    return unc, fired


# ================================================================== report
def table_row(r):
    if not r["run"]:
        return None
    return r


def report(res, bs, sha, n_boot, selftest_res):
    L = []
    W = L.append
    W("# diag34 診斷報告（探索性；docs/ANALYSIS_PLAN_diag34.md）\n")
    W(f"> 本報告由 scripts/analyze_diag34.py 產生；判語只來自計畫 §5 的句子模板。bootstrap {n_boot} 次、種子 {SEED}、同一組 seed 索引套用所有臂。\n")
    W("## A. 完整性與重現\n")
    W("- selftest：" + "；".join(f"{'OK' if ok else 'FAIL'} {n}" for n, ok, _ in selftest_res))
    if res["stop"]:
        W("\n**N3 觸發，本診斷不產生判讀：**\n")
        for p in res["stop"]:
            W(f"- {TEMPLATES['N3'].format(項目=p)}")
        W("\n" + provenance.footer())
        return "\n".join(L) + "\n"
    W(f"- 釘住的 sha：{sha or '（tag 不存在，未核對）'}；重現核對 8 格逐欄相同；各臂列數、欄位、seed 對應、git_dirty、torch_version、sha 一致檢查通過。"
      "專家成功率不在此處停止分析：任一列 <0.98 的臂由 N4 作廢（見 D 節）。")
    if res.get("interim"):
        W("- **w2 未完成，本報告為中間版**（`results/diag34/wave2_done.json` 缺；Wave 2 的臂可能尚未跑完或被中斷，N7 的原因句已標明）。")
    else:
        w2 = res["w2done"]
        W(f"- w2 已完成（wave2_done.json）：執行 {','.join(w2.get('ran', [])) or '無'}；因牆鐘上限略過 {','.join(w2.get('skipped', [])) or '無'}。")
    W("- Wave 2 閘門判定（事前寫定；布林值就是閘門洩漏的全部資訊）：\n")
    W("| 臂 | 狀態 | 備註 |\n|---|---|---|")
    for a in AR.WAVE2_ORDER:
        d = res["decision"][a]
        W(f"| {a} | {d['status']} | 預估牆鐘 {d.get('wall_exp_h', float('nan')):.2f} h |" if "wall_exp_h" in d else f"| {a} | {d['status']} | |")
    W("\n## B. 基準與門檻\n")
    W(f"Γ＝{bs['gamma']:.4f}（固定常數 {GAMMA_FIXED}）。\n")
    W("| 量 | 基準均值 | sd | SE | τ_lo | τ_hi |\n|---|---|---|---|---|---|")
    for (q, D), t in sorted(bs["thr"].items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        W(f"| {q}，D={D} | {t['mean']:.4f} | {t['sd']:.4f} | {t['se']:.4f} | {t['lo']:.3f} | {t['hi']:.3f} |")
    W("\nper-n 的 G SE（N2）：" + "；".join(f"D={D} n={n} {bs['pern_se'][(D, n)]:.4f}" for D in (34, 12) for n in AR.NS))
    W("\n## C. 各臂表\n")
    W("| 臂 | 主量 Δ（95% CI） | 區 | φ | Δ_FM（區） | Δ_MIP（區） | G(臂)（95% CI） | per-n Δ（200／800） | final_loss 比值 FM／MIP | 狀態 |\n|---|---|---|---|---|---|---|---|---|---|")
    for a in AR.WAVE1_MAIN + AR.WAVE2_ORDER:
        r = res["recs"].get(a)
        if r is None or not r["run"]:
            W(f"| {a} | 未執行 | | | | | | | | {r['nr_reason'] if r else ''} |")
            continue
        ls = r["loss"]
        lr_ = "／".join(f"{ls[m]['ratio']:.2f}" if m in ls else "—" for m in (AR.METHODS_FM, AR.METHODS_MIP))
        phi = "" if r["phi"] is None else f"{r['phi']:+.2f}"
        g = r["Garm"]
        W(f"| {a} | {fmt_end(r, 'dP', 'zP')} | {LABEL[r['zP']]} | {phi} | {fmt_end(r, 'dF', 'zF')} | {fmt_end(r, 'dM', 'zM')} | "
          f"{f3(g[0])} [{f3(g[1])}, {f3(g[2])}] | {f3(r['per_n'][200])}／{f3(r['per_n'][800])} | {lr_} | {LABEL[eff_state(r)]} |")
    W("\nDDPM-v（A1v：D=34 σ0.0124；R1v：D=12 σ0.0324）**只描述，不進任何規則**（Δ＝DDPM-v 對各自基準的 n 平均差，95% CI；無區、無判語）：\n")
    W("| 臂 | Δ_DDPM-v（95% CI） | per-n Δ（200／800） |\n|---|---|---|")
    for a in ("A1v", "R1v"):
        s = res["stats"][a]
        W(f"| {a} | {f3(s['delta'][0])} [{f3(s['delta'][1])}, {f3(s['delta'][2])}] | {f3(s['per_n'][200])}／{f3(s['per_n'][800])} |")
    W("\n## D. 套用的規則句\n")
    for s in res["sentences"]:
        W(f"- **{s['id']}**（{'、'.join(s['arms'])}）　{s['text']}")
    W("\n## E. 結論界線（計畫 §6 逐字）\n")
    txt = plan_text()
    m = re.search(r"## 6\. 結論界線.*?(?=\n## 7\.)", txt, re.S)
    W(m.group(0) if m else "（計畫檔找不到 §6）")
    W("\n## F. 未涵蓋／再事後項目\n")
    unc = [s for s in res["sentences"] if s["id"] == "UNCOVERED"]
    W("- 規則未涵蓋：" + ("；".join(s["text"] for s in unc) if unc else "無。"))
    W("\n" + provenance.footer())
    return "\n".join(L) + "\n"


def to_json(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    raise TypeError(type(o))


def build_summary(res, bs, n_boot, st):
    out = dict(meta=provenance.capture(), plan_tag=AR.PLAN_TAG, boot=n_boot, boot_seed=SEED, stop=res["stop"], selftest=[(n, ok) for n, ok, _ in st])
    if not res["stop"]:
        out.update(interim=res["interim"], w2done=res["w2done"], decision=dict(res["decision"]), arms={k: {kk: vv for kk, vv in v.items() if kk != "loss"} for k, v in res["recs"].items()},
                   ddpm={k: res["stats"][k] for k in ("A1v", "R1v")}, sentences=res["sentences"], gamma=bs["gamma"],
                   thresholds={f"{q}_D{D}": v for (q, D), v in bs["thr"].items()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out", default=str(AR.DG))
    a = ap.parse_args(argv)
    st = selftest()
    for n, ok, d in st:
        print(f"[{'ok' if ok else 'FAIL'}] {n}{'  ' + d if (d and not ok) else ''}")
    if not all(ok for _, ok, _ in st):
        print("selftest 未通過，停止，不讀 results/diag34。", file=sys.stderr)
        return 1
    if a.selftest:
        return 0
    tab = AR.baseline_table()
    sha = pinned_sha()
    res = analyze(load_data(), tab, sha, a.boot, unexpected_files(), AR.pinned_diff(), AR.read_wave2_done())
    bs = res["bs"]
    txt = report(res, bs, sha, a.boot, st)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "diag34_report.md").write_text(txt)
    (out / "diag34_summary.json").write_text(json.dumps(build_summary(res, bs, a.boot, st), indent=1, default=to_json, ensure_ascii=False))
    print("wrote", out / "diag34_report.md", "| N3 stop" if res["stop"] else "")
    return 2 if res["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
