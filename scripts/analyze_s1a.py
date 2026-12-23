"""S1-a main-sweep analysis, strictly following docs/ANALYSIS_PLAN.md (tag analysis-plan-frozen).
No decision rule is defined here: every constant below is copied from the plan and tagged with its section.
Whatever the plan does not fix is listed in the report under 'plan not covered' and handled by the closest clause.

usage: .venv/bin/python scripts/analyze_s1a.py [--tag main_a] [--out results/s1] [--boot 2000]
Outputs: results/s1/<tag>_report.md and results/s1/figs/{fig1_auc_vs_D,fig2_success_vs_n,fig3_probe_middle_vs_D}.png
"""
import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import provenance  # noqa: E402

# ---------------------------------------------------------------- constants copied from ANALYSIS_PLAN
METHODS = ["BC-MLP", "MIP", "Diffusion", "FlowMatching"]
LABEL = {"BC-MLP": "BC-MLP", "MIP": "MIP", "Diffusion": "DDPM[v]", "FlowMatching": "FM"}
LINKS = [2, 3, 5, 8, 12, 20]
GRID = [10, 50, 200, 800, 3200]                    # s9B / s10.5
NSEED = 5                                           # s3
BOOT = 2000                                         # s3
BAR_HALF = 0.16                                     # s9B frozen task setting
DELTA_AUC, DELTA_N90, DELTA_H2 = 0.0217, 0.176, 0.0434   # s5.0
C1_AUC, C2_WIDTH_MULT = 0.95, 4                     # s5.0
H2_OPEN_LB, H2_CLOSED_GAP = 0.20, 0.10              # s5 H2
Y_RHO, Y_TIE_FRAC, Y_MIN_PAIRS = 0.5, 0.25, 24      # s6
D1_HI, D1_NEAR, D1_BIG, D1_LO = 0.3, 0.2, 0.2, 0.1  # s12
SEED_BASE = 20261030


# ---------------------------------------------------------------- statistics helpers
def n90(ns, sb):
    """s5 H1 A: smallest grid point n* with s>=0.9 at n* and every larger point; linear interpolation in log n between
    the previous grid point and n*. Returns (value used in arithmetic, flag) with flag 'L' (<=min), 'R' (>max) or ''."""
    ok = np.asarray(sb) >= 0.9
    if not ok[-1]:
        return float(ns[-1]), "R"
    k = len(ns) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    if k == 0:
        return float(ns[0]), "L"
    x0, x1, y0, y1 = math.log(ns[k - 1]), math.log(ns[k]), sb[k - 1], sb[k]
    return float(math.exp(x0 + (0.9 - y0) / (y1 - y0) * (x1 - x0))), ""


def auc(ns, sb):
    """s5 H1 B: trapezoid of clipped s over log2 n, divided by log2(max/min)."""
    x = np.log2(ns)
    return float(np.trapezoid(np.clip(sb, 0, 1), x) / (x[-1] - x[0]))


def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())


def pct(a, lo=2.5, hi=97.5):
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


def tri(lo, hi, delta):
    """s5.0 three-state reading of a slope interval."""
    if -delta < lo and hi < delta:
        if lo > 0:
            return "方向存在（正），幅度在容忍帶內"
        if hi < 0:
            return "方向存在（負），幅度在容忍帶內"
        return "與 D 無關（等價）"
    if lo > 0 or hi < 0:
        return "有方向（正）" if lo > 0 else "有方向（負）"
    return "不能判定"


def f3(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


# ---------------------------------------------------------------- data
def load_rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def check_integrity(rows):
    keys = [(r["method"], r["n_links"], r["n_demos"], r["seed_idx"]) for r in rows]
    exp = {(m, l, n, s) for m in METHODS for l in LINKS for n in GRID for s in range(NSEED)}
    return dict(n_rows=len(rows), n_unique=len(set(keys)), duplicates=len(keys) - len(set(keys)),
                missing=sorted(exp - set(keys)), extra=sorted(set(keys) - exp),
                bar_half_values=sorted({r["bar_half"] for r in rows}), T_values=sorted({r["T"] for r in rows}),
                steps_values=sorted({r["steps"] for r in rows}), eval_eps=sorted({r["eval_eps"] for r in rows}),
                expert_min=min(r["expert_success"] for r in rows))


def tensors(rows, field="norm_success"):
    T = np.full((len(METHODS), len(LINKS), len(GRID), NSEED), np.nan)
    for r in rows:
        T[METHODS.index(r["method"]), LINKS.index(r["n_links"]), GRID.index(r["n_demos"]), r["seed_idx"]] = r[field]
    return T


# ---------------------------------------------------------------- H1 statistics for one seed resample
def h1_pack(S, idx):
    """S [m,l,n,seed]. Returns dict of arrays computed on seed multiset idx."""
    sb = S[..., idx].mean(-1)                                    # [m,l,n]
    A = np.zeros((len(METHODS), len(LINKS))); N = np.zeros_like(A); F = np.empty(A.shape, object)
    for i in range(len(METHODS)):
        for j in range(len(LINKS)):
            A[i, j] = auc(GRID, sb[i, j])
            N[i, j], F[i, j] = n90(GRID, sb[i, j])
    return dict(sb=sb, auc=A, n90=N, flag=F)


def h1_slopes(p, a, b):
    """slopes vs ln D of AUC_a - AUC_b (B) and ln(N90_a/N90_b) (A), a,b = method names."""
    ia, ib = METHODS.index(a), METHODS.index(b)
    x = np.log(LINKS)
    return (slope(x, p["auc"][ia] - p["auc"][ib]), slope(x, np.log(p["n90"][ia] / p["n90"][ib])))


# ---------------------------------------------------------------- diagnostics (s12)
def load_diag(out):
    d = {}
    for t in ("diag_base", "diag_d1", "diag_d3", "diag_d4"):
        f = out / f"{t}.jsonl"
        d[t] = load_rows(f) if f.exists() else []
    return d


def cell_mean(rows, field="norm_success", **flt):
    v = [r[field] for r in rows if all(r[k] == x for k, x in flt.items())]
    return (float(np.mean(v)), len(v)) if v else (float("nan"), 0)


def classify_side(y, h=BAR_HALF):
    if y is None or (isinstance(y, float) and math.isnan(y)):
        return "never"
    return "top" if y >= h else "bottom" if y <= -h else "mid"


def diag_report(out, W):
    d = load_diag(out)
    base, d1, d3, d4 = d["diag_base"], d["diag_d1"], d["diag_d3"], d["diag_d4"]
    W("\n## 7. 診斷消融 D1–D4（依據：ANALYSIS_PLAN §12；只用於詮釋，不併入 H1/H2 判定）\n")
    W("診斷 seed：訓練 108000+s、評估 108500+s（s=0,1,2），每格 100 條閉環；對照組在診斷 seed 重跑（diag_base），不借用 pilot。norm_success 即 s̄ 的單位。\n")
    res = {}
    # ---- D1
    W("### D1 goal 雜湊（§12 D1）\n")
    if d1 and base:
        W("| 方法 | n_links | 示範數 | s̄_orig | s̄_D1 | s̄_big(100/400 平均) | orig−D1 | \\|D1−big\\| | 判讀（§12 D1 規則） |\n|---|---|---|---|---|---|---|---|---|")
        verd = []
        for m in ("BC-MLP", "MIP"):
            for nl in (3, 8):
                for nd in (10, 25):
                    o, no = cell_mean(base, method=m, n_links=nl, n_demos=nd)
                    x, nx = cell_mean(d1, method=m, n_links=nl, n_demos=nd)
                    b = np.mean([cell_mean(base, method=m, n_links=nl, n_demos=k)[0] for k in (100, 400)])
                    if no < 3 or nx < 3:
                        v = "資料不全"
                    elif o - x >= D1_HI and abs(x - b) <= D1_BIG:
                        v = "goal 當雜湊"
                    elif abs(o - x) <= D1_LO:
                        v = "不是 goal 雜湊"
                    else:
                        v = "部分／不確定"
                    verd.append(v)
                    W(f"| {LABEL[m]} | {nl} | {nd} | {f3(o)} | {f3(x)} | {f3(b)} | {f3(o - x)} | {f3(abs(x - b))} | {v} |")
        c = {k: verd.count(k) for k in sorted(set(verd))}
        W("\n**混淆警告（推論，非計畫規則）**：D1 把 obs 的 goal 換成常數，但成功仍以「末端到真實 goal 距離 <0.02」判定。goal 的範圍是 0.06×0.1，對一個完全看不到 goal 的策略，最佳成功率約為 π·0.02²/(0.06×0.1) ≈ 0.21（幾何推論，假設策略瞄準範圍中心）。因此 s̄_D1 趨近 0–0.2 在「不是雜湊」的情況下也會出現；表中「orig−D1 ≥0.3」幾乎必然成立，D1 在此形式下鑑別力有限。下列判讀是對計畫規則的字面套用。")
        W(f"\n8 格的判讀計數：{c}。（§12 只給逐格規則，沒有規定 8 格如何合成一句總結；本報告不合成，只列計數。）")
        res["D1"] = c
    else:
        W("（資料不存在）")
    # ---- D2
    W("\n### D2 逐 goal 探針（§12 D2）\n")
    b10 = [r for r in base if r["n_demos"] == 10 and "d2_own_y" in r]
    if b10:
        W("開環類別以 §4.2 規則（|y|<BAR_HALF 為 middle）逐 goal 判定；BC/MIP 為確定性方法（每 goal 一條）。「非 middle」含 never。2×2 為 3 seed 合併 300 個 (goal, seed)。\n")
        W("| 方法 | n_links | 開環mid∧閉環成 | 開環mid∧閉環敗 | 非mid∧閉環成 | 非mid∧閉環敗 | 非mid 中閉環成功率 | 其中 never 數 / top-bottom 數 | top/bottom 中閉環成功率 | corr(goal_y, 側別) | 側別一致率(common 100 goals，可比對數) | 判讀（§12 D2，字面套用） |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m in ("BC-MLP", "MIP"):
            for nl in (3, 8):
                rs = sorted([r for r in b10 if r["method"] == m and r["n_links"] == nl], key=lambda r: r["seed_idx"])
                if len(rs) < 2:
                    continue
                c = np.zeros((2, 2), int); gy = []; sd = []; n_never = 0; tb_ok = []
                for r in rs:
                    for g, yv, ok in zip(r["d2_own_goals"], r["d2_own_y"], r["success_each"]):
                        cl = classify_side(yv[0])
                        c[0 if cl == "mid" else 1, 0 if ok else 1] += 1
                        n_never += cl == "never"
                        if cl in ("top", "bottom"):
                            gy.append(g[1]); sd.append(1.0 if cl == "top" else -1.0); tb_ok.append(ok)
                nm_succ = c[1, 0] / max(c[1].sum(), 1)
                corr = float(np.corrcoef(gy, sd)[0, 1]) if len(gy) > 2 and np.std(sd) > 0 else float("nan")
                cls = [[classify_side(v[0]) for v in r["d2_common_y"]] for r in rs]
                agree = []
                for i in range(len(rs)):
                    for j in range(i + 1, len(rs)):
                        for a, b in zip(cls[i], cls[j]):
                            if a in ("top", "bottom") and b in ("top", "bottom"):
                                agree.append(a == b)
                cons = float(np.mean(agree)) if agree else float("nan")
                if not np.isnan(cons) and nm_succ >= 0.8 and cons < 0.7 and c[1].sum() > 0:
                    v = "支持雜湊解釋"
                elif not np.isnan(cons) and cons >= 0.9:
                    v = "支持依 goal 幾何選側"
                else:
                    v = "不確定"
                W(f"| {LABEL[m]} | {nl} | {c[0,0]} | {c[0,1]} | {c[1,0]} | {c[1,1]} | {f3(nm_succ)} | {n_never} / {len(tb_ok)} | {f3(float(np.mean(tb_ok)) if tb_ok else float('nan'))} | {f3(corr)} | {f3(cons)}（{len(agree)} 對） | {v} |")
        W("\n**注意**：n=10 時多數 goal 的開環探針是 never（60 步開環內末端沒到 x=0.8；「非 middle」包含 never），top/bottom 的樣本少，跨 seed 可比對數只有個位數到十幾對，側別一致率的估計很不穩；上表判讀是對 §12 D2 規則的字面套用，證據力弱。")
    else:
        W("（資料不存在）")
    # ---- D3
    W("\n### D3 起點抖動（§12 D3）\n")
    chk = out / "diag_d3_expert_check.json"
    if chk.exists():
        ec = json.loads(chk.read_text())
        W(f"前置檢查（訓練前做，100 條抖動示範、評估 seed 108500–108502、n_links 3 與 8）：expert 成功率最小值 {min(x[2] for x in ec):.2f}（門檻 0.98）-> {'通過' if min(x[2] for x in ec) >= 0.98 else '**不通過，D3 作廢**'}。\n")
    if d3 and base:
        W("| 方法 | n_links | s̄_nojit | s̄_jit | jit−nojit | 判讀（§12 D3） |\n|---|---|---|---|---|---|")
        verd = []
        for m in ("BC-MLP", "MIP", "FlowMatching"):
            for nl in (3, 8):
                o, no = cell_mean(base, method=m, n_links=nl, n_demos=400)
                j, nj = cell_mean(d3, method=m, n_links=nl, n_demos=400)
                df = j - o
                if m == "FlowMatching":
                    v = "（對照）FM 下降 >0.1：抖動本身使任務更難" if df < -0.1 else "（對照）FM 未明顯下降"
                elif df >= 0.3:
                    v = "回歸崩潰依賴起點無抖動"; verd.append(v)
                elif df <= 0.1:
                    v = "崩潰不依賴起點無抖動"; verd.append(v)
                else:
                    v = "不確定"; verd.append(v)
                W(f"| {LABEL[m]} | {nl} | {f3(o)} | {f3(j)} | {f3(df)} | {v} |")
        res["D3"] = {k: verd.count(k) for k in sorted(set(verd))}
        W(f"\nBC/MIP 四格計數：{res['D3']}。")
    else:
        W("（資料不存在）")
    # ---- D4
    W("\n### D4 欠擬合（§12 D4）\n")
    if d4 and base:
        W("| n_links | s̄(24000 步) | s̄(96000 步) | 差 | final loss 24000 | final loss 96000 | probe middle 24000 | 96000 | 判讀（§12 D4） |\n|---|---|---|---|---|---|---|---|---|")
        verd = []
        for nl in (3, 8):
            o, _ = cell_mean(base, method="BC-MLP", n_links=nl, n_demos=400)
            x, _ = cell_mean(d4, method="BC-MLP", n_links=nl, n_demos=400)
            lo_, _ = cell_mean(base, "final_loss", method="BC-MLP", n_links=nl, n_demos=400)
            lx, _ = cell_mean(d4, "final_loss", method="BC-MLP", n_links=nl, n_demos=400)
            po, _ = cell_mean(base, "probe_mid", method="BC-MLP", n_links=nl, n_demos=400)
            px, _ = cell_mean(d4, "probe_mid", method="BC-MLP", n_links=nl, n_demos=400)
            df = x - o
            if df >= 0.3:
                v = "崩潰主要是欠擬合"
            elif lx >= lo_:
                v = "loss 沒有下降：優化問題（另行註記）"
            elif df <= 0.1:
                v = "崩潰不是欠擬合"
            else:
                v = "不確定"
            verd.append(v)
            W(f"| {nl} | {f3(o)} | {f3(x)} | {f3(df)} | {lo_:.4f} | {lx:.4f} | {f3(po)} | {f3(px)} | {v} |")
        res["D4"] = {k: verd.count(k) for k in sorted(set(verd))}
        W("\n（判讀順序：§12 把「差 ≥0.3」放第一，「差 ≤0.1 且 loss 下降」放第二，「loss 沒下降」放第三；本報告依此順序，差 ≥0.3 優先，其次檢查 loss 是否下降。）")
    else:
        W("（資料不存在）")
    return res


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main_a")
    ap.add_argument("--out", default="results/s1")
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()
    out = ROOT / a.out
    figd = out / "figs"; figd.mkdir(parents=True, exist_ok=True)
    rows = load_rows(out / f"{a.tag}.jsonl")
    lines = []
    W = lines.append
    integ = check_integrity(rows)
    S = tensors(rows)
    MID = tensors(rows, "probe_mid")
    have_mmd = all("mmd" in r for r in rows)
    MMD = tensors(rows, "mmd") if have_mmd else None
    complete = not integ["missing"] and not integ["duplicates"] and not integ["extra"]
    assert complete, f"main sweep not complete: {integ}"
    rng = np.random.default_rng(SEED_BASE)
    boots = [rng.integers(0, NSEED, NSEED) for _ in range(a.boot)]
    full = np.arange(NSEED)
    P0 = h1_pack(S, full)
    PB = [h1_pack(S, b) for b in boots]
    x = np.log(LINKS)

    W(f"# S1-a 主掃描分析報告（{a.tag}）\n")
    W("判定規則全部取自 `docs/ANALYSIS_PLAN.md`（tag `analysis-plan-frozen`），本報告與 `scripts/analyze_s1a.py` 沒有新增任何判準；"
      "每條結論標明所依據的節。標「計畫未涵蓋」處，是計畫沒有明說、由最接近的條文處理的情況（見第 8 節）。標「推論」的是沒有直接檢定的判斷。\n")

    # ------------------------------------------------ 0 integrity
    W("## 0. 資料完整性（依據：§9B 網格、§3 seed 編號）\n")
    W(f"- 列數 {integ['n_rows']}（預期 600），不重複的格 {integ['n_unique']}，重複 {integ['duplicates']}，缺格 {len(integ['missing'])}，多餘 {len(integ['extra'])}。")
    W(f"- bar_half 取值 {integ['bar_half_values']}（預期 [0.16]）；T {integ['T_values']}；steps {integ['steps_values']}；eval_eps {integ['eval_eps']}；expert 成功率最小值 {integ['expert_min']:.2f}。")
    W(f"- 每格 seed 數：{NSEED}；網格 {GRID}；n_links {LINKS}；方法 {[LABEL[m] for m in METHODS]}。")
    W(f"- bootstrap：{a.boot} 次 percentile，同時重抽 seed 編號（對所有 D、方法、示範量一起重抽，保留配對；§3）。\n")

    # ------------------------------------------------ 1 descriptive
    W("## 1. 描述性：s̄（seed 平均正規化成功率）、AUC、N90（依據：§5 H1 的定義）\n")
    W("N90 旗標：`≤10` 左設限（運算時用 10），`>3200` 右設限（運算時用 3200）。\n")
    W("| n_links | 方法 | " + " | ".join(f"n={n}" for n in GRID) + " | AUC | N90 |\n|---|---|" + "---|" * (len(GRID) + 2))
    for j, L in enumerate(LINKS):
        for i, m in enumerate(METHODS):
            fl = P0["flag"][i, j]; nv = P0["n90"][i, j]
            ns_ = "≤10" if fl == "L" else ">3200" if fl == "R" else f"{nv:.0f}"
            W(f"| {L} | {LABEL[m]} | " + " | ".join(f3(v) for v in P0["sb"][i, j]) + f" | {P0['auc'][i, j]:.3f} | {ns_} |")

    # ------------------------------------------------ 2 ceiling
    W("\n## 2. 天花板／無鑑別力類別 C1–C3（依據：§5.0）\n")
    iF, iM = METHODS.index("FlowMatching"), METHODS.index("MIP")
    c1_min = float(min(P0["auc"][iF].min(), P0["auc"][iM].min()))
    C1 = bool((P0["auc"][iF] > C1_AUC).all() and (P0["auc"][iM] > C1_AUC).all())
    sl_auc_b = np.array([h1_slopes(p, "FlowMatching", "MIP")[0] for p in PB])
    sl_n90_b = np.array([h1_slopes(p, "FlowMatching", "MIP")[1] for p in PB])
    s_auc, s_n90 = h1_slopes(P0, "FlowMatching", "MIP")
    lo_a, hi_a = pct(sl_auc_b); lo_n, hi_n = pct(sl_n90_b)
    width = hi_a - lo_a
    C2 = bool(width > C2_WIDTH_MULT * DELTA_AUC)
    cens = (P0["flag"] != "")
    n_cens = int(cens.sum()); n_all = cens.size
    C3 = bool(n_cens > n_all / 2)
    n_cens_fm_mip = int(cens[[iF, iM]].sum())
    W(f"| 類別 | 條件 | 觀察值 | 成立？ |\n|---|---|---|---|")
    W(f"| C1 天花板 | 每個 n_links 的 FM 與 MIP AUC 都 >{C1_AUC} | FM、MIP 的最小 AUC = {c1_min:.3f} | **{'成立' if C1 else '不成立'}** |")
    W(f"| C2 解析力不足 | AUC 斜率 95% 區間寬 > 4δ = {C2_WIDTH_MULT * DELTA_AUC:.4f} | 寬 = {width:.4f}（[{lo_a:.4f}, {hi_a:.4f}]） | **{'成立' if C2 else '不成立'}** |")
    W(f"| C3 設限過多 | 超過一半 (n_links, 方法) 格子的 N90 設限 | {n_cens}/{n_all} 格設限（只看 FM+MIP：{n_cens_fm_mip}/{2 * len(LINKS)}） | **{'成立' if C3 else '不成立'}** |")
    ceiling = C1 or C2
    W(f"\n處置（§5.0）：C1 或 C2 成立 -> {'**成立，H1 結論必須寫成「此任務在此設定下無鑑別力（天花板）」，不得寫成「與 D 無關」「回歸就夠」**' if ceiling else '未觸發，H1 照三態判讀下結論'}。"
      f" C3{'成立' if C3 else '不成立'}；C1 與 C3 同時成立時需標出：{'是' if (C1 and C3) else '否'}。")
    W(f"（C3 計算口徑「計畫未涵蓋」：§5.0 只說「(n_links, 方法) 格子」，本報告用全部 4 方法 × 6 n_links = {n_all} 格為主，並另列 FM+MIP。）")

    # ------------------------------------------------ 3 H1
    W("\n## 3. H1：FM 對 MIP 的差距隨 D 的變化（依據：§5 H1、§5.0）\n")
    W("D 取 n_links，斜率對 ln D（x=ln n_links）做 OLS；區間 = seed 重抽 95% percentile。**符號意義相反**：AUC_FM−AUC_MIP 的斜率 >0 = 隨 D 增大 diffusion 越有利；ln(N90_FM/N90_MIP) 的斜率 >0 = 越吃虧。\n")
    any_cens = n_cens > 0
    W("| 判定量 | 斜率（每 ln D） | 95% CI | δ | 三態判讀（§5.0） |\n|---|---|---|---|---|")
    st_b = tri(lo_a, hi_a, DELTA_AUC); st_a = tri(lo_n, hi_n, DELTA_N90)
    W(f"| B 主：AUC_FM − AUC_MIP | {s_auc:+.4f} | [{lo_a:+.4f}, {hi_a:+.4f}] | {DELTA_AUC} | {st_b} |")
    W(f"| A：ln(N90_FM/N90_MIP) | {s_n90:+.4f} | [{lo_n:+.4f}, {hi_n:+.4f}] | {DELTA_N90} | {st_a}（{'有設限，依 §5 設限退路降為輔助' if any_cens else '無設限'}） |")
    W("\n逐 n_links 的差（seed 平均）：\n")
    W("| n_links | AUC_FM | AUC_MIP | AUC 差 | N90_FM | N90_MIP | 固定 200 條 s̄_FM−s̄_MIP（輔助） |\n|---|---|---|---|---|---|---|")
    for j, L in enumerate(LINKS):
        def nstr(i): return ("≤10" if P0["flag"][i, j] == "L" else ">3200" if P0["flag"][i, j] == "R" else f"{P0['n90'][i, j]:.0f}")
        W(f"| {L} | {P0['auc'][iF, j]:.3f} | {P0['auc'][iM, j]:.3f} | {P0['auc'][iF, j] - P0['auc'][iM, j]:+.3f} | {nstr(iF)} | {nstr(iM)} | {P0['sb'][iF, j, GRID.index(200)] - P0['sb'][iM, j, GRID.index(200)]:+.3f} |")
    # auxiliary DDPM / MIP
    iD = METHODS.index("Diffusion")
    sd = [h1_slopes(p, "Diffusion", "MIP") for p in PB]; s0 = h1_slopes(P0, "Diffusion", "MIP")
    la, ha = pct([v[0] for v in sd]); ln_, hn = pct([v[1] for v in sd])
    W(f"\n輔助（DDPM/MIP，分開報告，不併入主結論；§5 H1 輔助）：AUC 斜率 {s0[0]:+.4f} [{la:+.4f}, {ha:+.4f}] -> {tri(la, ha, DELTA_AUC)}；ln N90 比斜率 {s0[1]:+.4f} [{ln_:+.4f}, {hn:+.4f}] -> {tri(ln_, hn, DELTA_N90)}。")
    # Tobit-type sensitivity: bounds
    W("\n設限敏感度（§5 設限退路要求 Tobit 型區間設限回歸；細節「計畫未涵蓋」，此處以界限分析替代，僅描述性）：")
    def bound_slope(lo_val, hi_val):
        r = []
        for j in range(len(LINKS)):
            v = []
            for i in (iF, iM):
                fl = P0["flag"][i, j]
                v.append(lo_val if fl == "L" else hi_val if fl == "R" else P0["n90"][i, j])
            r.append(math.log(v[0] / v[1]))
        return slope(x, r)
    W(f"- 左設限用 10、右設限用 3200（計畫的運算值）：{bound_slope(10, 3200):+.4f}。")
    W(f"- 左設限用 1（極端）、右設限用 32000（極端）：{bound_slope(1, 32000):+.4f}；左設限用 10、右設限用 32000：{bound_slope(10, 32000):+.4f}；左用 1、右用 3200：{bound_slope(1, 3200):+.4f}。")
    W("- 「1」「32000」是本報告為界限分析任選的極端值，不是計畫的判準。")
    # H1 conclusion
    W("\n### H1 結論\n")
    if ceiling:
        W("- **此任務在此設定下無鑑別力（天花板）**（C1 或 C2 觸發；§5.0 處置 1）。N90、AUC、斜率、區間照報，僅屬描述性（§5.0 處置 2）。")
    else:
        W(f"- AUC 斜率（B，主）：{st_b}（§5.0）。")
        W(f"- N90 比斜率（A）：{st_a}（§5.0）；{'因有設限，A 降為輔助，以 B 為判定依據（§5 設限退路）' if any_cens else '無設限，A 與 B 並列'}。")
        if (st_a.split('（')[0] != st_b.split('（')[0]) and not any_cens:
            W("- 兩個主指標結論不同 -> 照 §5 寫成「指標依賴」，不挑一個。")
    gmin = float(min(P0['auc'][iF].min(), P0['auc'][iM].min()))
    W(f"- G1 條件（§5.0 處置 5）：要宣稱「回歸就夠」須同時 (i) 階段 0 通過難度校準（是：§9B K1–K3 全過）、(ii) 主掃描未觸發 C1/C2（{'未觸發' if not ceiling else '已觸發'}）、(iii) FM 與 MIP 差距小於 seed 變異。本報告不下「回歸就夠」的結論。")

    # ------------------------------------------------ 4 H2
    W("\n## 4. H2：開環探針 middle（依據：§5 H2、§4.2）\n")
    W("探針 middle = |y|<BAR_HALF(0.16) 的比例（1000 樣本；BC/MIP 為確定性單點，故是 0 或 1）。Δ = middle(MIP) − middle(FM)，seed 平均。\n")
    W("**計畫未涵蓋（H2 在哪個示範量下取 Δ）**：§5 H2 只寫「seed 平均」，沒指定示範量。最接近的條文：§5 H1 的 AUC 以實際網格等權平均、§5 H1 輔助以「固定 200 條」比較。因此本報告**事前**定下：主 = 對 5 個網格點等權平均（每個 seed 先平均再 seed 重抽），並列出每個示範量的結果；兩者結論若不同，照實寫為「依示範量而異」。\n")
    mid_sb = MID[..., :].mean(-1)                                  # [m,l,n]
    def delta_stats(idxset, nsel):
        M = MID[..., idxset]
        return (M[METHODS.index("MIP")][:, nsel].mean(1) - M[iF][:, nsel].mean(1)).mean(-1)      # [l]
    nsel_all = list(range(len(GRID)))
    d_full = delta_stats(full, nsel_all)
    d_boot = np.array([delta_stats(b, nsel_all) for b in boots])    # [B, l]
    W("### 4.1 Δ 的逐 D 結果（5 網格點平均）\n")
    W("| n_links | middle(MIP) | middle(FM) | Δ | Δ 95% CI | 開環有差？(CI 下界>0.20) | 閉環：FM−MIP 成功率 | FM seed 最低 | MIP seed 最高 | 閉環有差？ | 三分判讀 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    h2_rows = []
    for j, L in enumerate(LINKS):
        lo, hi = pct(d_boot[:, j])
        mm = MID[METHODS.index("MIP"), j].mean(); mf = MID[iF, j].mean()
        fm_s = S[iF, j].mean(0); mip_s = S[iM, j].mean(0)         # per-seed grid mean, [seed]
        gap = fm_s.mean() - mip_s.mean()
        closed = bool(gap >= H2_CLOSED_GAP and fm_s.min() > mip_s.max())
        openb = lo > H2_OPEN_LB
        v = "多模態重要" if openb and closed else "平均化存在但被閉環回授吸收（部分成立，附條件：起點對稱性）" if openb else "多模態不重要（兩者都沒差）" if not closed else "開環沒差、閉環有差（計畫未涵蓋此組合）"
        h2_rows.append((L, openb, closed, v))
        W(f"| {L} | {mm:.3f} | {mf:.3f} | {d_full[j]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {'是' if openb else '否'} | {gap:+.3f} | {fm_s.min():.3f} | {mip_s.max():.3f} | {'是' if closed else '否'} | {v} |")
    d_pool = d_boot.mean(1); lo_p, hi_p = pct(d_pool)
    W(f"\n跨 D 合併（6 個 n_links 等權）：Δ = {d_full.mean():+.3f}，95% CI [{lo_p:+.3f}, {hi_p:+.3f}]；開環有差 = {'是' if lo_p > H2_OPEN_LB else '否'}（§5 H2：CI 下界 > 0.20）。")
    fm_pool = S[iF].mean((0, 1)); mip_pool = S[iM].mean((0, 1))
    closed_pool = bool(fm_pool.mean() - mip_pool.mean() >= H2_CLOSED_GAP and fm_pool.min() > mip_pool.max())
    W(f"閉環合併：FM−MIP = {fm_pool.mean() - mip_pool.mean():+.3f}（FM seed 最低 {fm_pool.min():.3f}，MIP seed 最高 {mip_pool.max():.3f}）-> 閉環有差 = {'是' if closed_pool else '否'}。")
    # slope
    sl_b = np.array([slope(x, d) for d in d_boot]); s_d = slope(x, d_full); lo_s, hi_s = pct(sl_b)
    W(f"\nΔ 對 ln D 的斜率：{s_d:+.4f}，95% CI [{lo_s:+.4f}, {hi_s:+.4f}]，δ={DELTA_H2} -> {tri(lo_s, hi_s, DELTA_H2)}（§5.0、§5 H2）。")
    W("\n### 4.2 逐示範量（計畫未涵蓋之處的穩健性）\n")
    W("| n_demos | 跨 D 平均 Δ | 95% CI | 開環有差？ | 閉環 FM−MIP（跨 D 平均） | 閉環有差？ |\n|---|---|---|---|---|---|")
    per_n = []
    for k, n in enumerate(GRID):
        dn = np.array([delta_stats(b, [k]).mean() for b in boots]); d0 = delta_stats(full, [k]).mean()
        lo, hi = pct(dn)
        fm_s = S[iF][:, k].mean(0); mip_s = S[iM][:, k].mean(0)
        gap = fm_s.mean() - mip_s.mean(); closed = bool(gap >= H2_CLOSED_GAP and fm_s.min() > mip_s.max())
        per_n.append((n, lo > H2_OPEN_LB, closed))
        W(f"| {n} | {d0:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {'是' if lo > H2_OPEN_LB else '否'} | {gap:+.3f} | {'是' if closed else '否'} |")
    W("\n探針 middle 全表（seed 平均；BC/MIP 為 0/1 比例的 seed 平均）：\n")
    W("| n_links | 方法 | " + " | ".join(f"n={n}" for n in GRID) + " | 5 點平均 |\n|---|---|" + "---|" * (len(GRID) + 1))
    for j, L in enumerate(LINKS):
        for i, m in enumerate(METHODS):
            W(f"| {L} | {LABEL[m]} | " + " | ".join(f3(v) for v in mid_sb[i, j]) + f" | {mid_sb[i, j].mean():.3f} |")
    # H2 conclusion
    W("\n### H2 結論\n")
    types = sorted({r[3] for r in h2_rows})
    W(f"- 逐 D 的三分判讀（5 網格點平均）：{ {L: v for L, _, _, v in h2_rows} }。")
    pn_types = {n: ("開環有差" if o else "開環無差") + "、" + ("閉環有差" if c else "閉環無差") for n, o, c in per_n}
    W(f"- 逐示範量（跨 D 平均）：{pn_types}。")
    W("- BC 的 middle 只作分布描述（§5 H2 末段：回歸方法的代表是 MIP）。TV 未計算（§5 H2：僅描述，不作判定）。")

    # ------------------------------------------------ 5 Y line
    W("\n## 5. Y 線：開環分布品質（−MMD）與閉環成功率的 Spearman（依據：§6）\n")
    if not have_mmd:
        W("MMD 欄位不存在 -> 無法計算（錯誤，主掃描應有 mmd）。")
    else:
        W("MMD 定義：held-out 專家示範（評估 seed 目標）上取 64 個 obs，每個 obs 取策略 16 個 chunk，與該 obs 的示範 chunk 比較；RBF 核、median heuristic、unbiased MMD²。特徵 = [標準化 obs, chunk/示範動作標準差]。**計畫未涵蓋**：§6 沒指定「held-out obs」在手臂任務中的來源、參考分布的取法與特徵映射；這裡的選擇在跑主掃描之前定下，見 dpm/arm_eval.py `chunk_mmd`。分析用 −MMD（越大越好）。\n")
        def y_pairs(idxset, per_n_pairs):
            Ssb = S[..., idxset].mean(-1); Msb = MMD[..., idxset].mean(-1)       # [m,l,n]
            if per_n_pairs:
                return Ssb.reshape(-1), -Msb.reshape(-1)
            return Ssb.mean(-1).reshape(-1), -Msb.mean(-1).reshape(-1)
        for name, pn in (("主：配對 = (方法, D)，對 seed 與 5 個示範量平均 = 24 對", False), ("補充（計畫未涵蓋）：配對 = (方法, D, 示範量)，對 seed 平均 = 120 對", True)):
            sx, my = y_pairs(full, pn)
            npairs = len(sx)
            def max_tie(v, dec):
                vals, cnt = np.unique(np.round(v, dec), return_counts=True)
                return int(cnt.max())
            tie_s = max_tie(sx, 3); tie_m = max_tie(my, 12)
            thr = Y_TIE_FRAC * npairs
            na = tie_s > thr or tie_m > thr
            rho = spearmanr(sx, my).statistic
            rb = []
            for b in boots:
                bx, by = y_pairs(b, pn)
                rb.append(spearmanr(bx, by).statistic)
            rb = np.array(rb)
            ub, lb = float(np.percentile(rb, 95)), float(np.percentile(rb, 5))
            W(f"**{name}**")
            W(f"- 配對數 {npairs}（最少配對 {Y_MIN_PAIRS}：{'滿足' if npairs >= Y_MIN_PAIRS else '不足，不報告 ρ'}）；平手檢查（§6）：成功率（三位小數）最大相同值群組 {tie_s}/{npairs}，−MMD 最大群組 {tie_m}/{npairs}，門檻 {Y_TIE_FRAC:.0%}×{npairs}={thr:.1f} -> {'**ρ 不適用**（改報散佈圖與分層表）' if na else '可用'}。")
            if npairs >= Y_MIN_PAIRS and not na:
                verdict = "控制不能只看分布品質（上界 <0.5）" if ub < Y_RHO else "開環可預測閉環（下界 ≥0.5）" if lb >= Y_RHO else "不下結論（inconclusive）"
                W(f"- Spearman ρ = {rho:+.3f}；seed 重抽單邊 95% 上界 = {ub:+.3f}，下界 = {lb:+.3f} -> **{verdict}**（§6 判準：上界<0.5 / 下界≥0.5）。")
            elif npairs >= Y_MIN_PAIRS:
                W(f"- （參考，不適用判準）ρ = {rho:+.3f}，單邊上界 {ub:+.3f}。")
            W("")
        seed_sd = float(np.sqrt(np.mean(MMD.var(-1, ddof=1))))
        cell_sd = float(MMD.mean(-1).std())
        W(f"MMD 解析度檢查（描述性）：所有 MMD 的範圍 [{MMD.min():.4f}, {MMD.max():.4f}]（unbiased 估計量可為負）；同一格 5 個 seed 的合併標準差 {seed_sd:.4f}，120 個格平均值之間的標準差 {cell_sd:.4f}（比值 seed/格間 = {seed_sd / cell_sd:.2f}）。比值越接近或超過 1，MMD 越不能分辨格與格。\n")
        W("分層（按方法）表，成功率與 MMD 皆為 5 示範量、5 seed 平均：\n")
        W("| 方法 | " + " | ".join(f"L={L} 成功率/MMD" for L in LINKS) + " |\n|---|" + "---|" * len(LINKS))
        for i, m in enumerate(METHODS):
            W(f"| {LABEL[m]} | " + " | ".join(f"{S[i, j].mean():.3f}/{MMD[i, j].mean():.4f}" for j in range(len(LINKS))) + " |")
        W("\n[推論] 同一方法跨 D 共享方法效應，有效樣本數低於名目配對數（§6 已說明區間以 seed 重抽為準）。")

    # ------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"BC-MLP": "#7f7f7f", "MIP": "#d95f02", "Diffusion": "#1b9e77", "FlowMatching": "#3366cc"}
    # fig1 AUC vs D
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for i, m in enumerate(METHODS):
        mean = P0["auc"][i]
        bands = np.array([p["auc"][i] for p in PB])
        lo, hi = np.percentile(bands, 2.5, 0), np.percentile(bands, 97.5, 0)
        ax.plot(LINKS, mean, "-o", color=COL[m], label=LABEL[m]); ax.fill_between(LINKS, lo, hi, color=COL[m], alpha=0.15)
    ax.set_xscale("log"); ax.set_xticks(LINKS); ax.set_xticklabels(LINKS); ax.minorticks_off()
    ax.set_xlabel("D (n_links)"); ax.set_ylabel("AUC over demo-count grid"); ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"AUC vs D (band: 95% seed bootstrap)\nFM-MIP slope {s_auc:+.3f} [{lo_a:+.3f},{hi_a:+.3f}] per ln D", fontsize=10)
    ax.legend(); fig.tight_layout(); fig.savefig(figd / "fig1_auc_vs_D.png", dpi=150); plt.close(fig)
    # fig2 success vs n, one panel per D
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for j, L in enumerate(LINKS):
        ax = axs.flat[j]
        for i, m in enumerate(METHODS):
            ax.plot(GRID, P0["sb"][i, j], "-o", color=COL[m], label=LABEL[m], ms=4)
            ax.fill_between(GRID, S[i, j].min(-1), S[i, j].max(-1), color=COL[m], alpha=0.12)
        ax.axhline(0.9, color="k", lw=0.6, ls=":"); ax.set_xscale("log"); ax.set_title(f"D = {L}")
        ax.set_xticks(GRID); ax.set_xticklabels(GRID, fontsize=8); ax.set_ylim(-0.02, 1.05)
        if j % 3 == 0: ax.set_ylabel("normalised success")
        if j >= 3: ax.set_xlabel("demonstrations")
    axs.flat[0].legend(fontsize=8)
    fig.suptitle("Success vs demonstration count (line: seed mean; band: seed min-max; dotted: 0.9)", fontsize=10)
    fig.tight_layout(); fig.savefig(figd / "fig2_success_vs_n.png", dpi=150); plt.close(fig)
    # fig3 probe middle vs D
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axs[0]
    for i, m in enumerate(METHODS):
        mean = MID[i].mean((1, 2))
        bands = np.array([MID[i][..., b].mean((1, 2)) for b in boots])
        ax.plot(LINKS, mean, "-o", color=COL[m], label=LABEL[m])
        ax.fill_between(LINKS, np.percentile(bands, 2.5, 0), np.percentile(bands, 97.5, 0), color=COL[m], alpha=0.15)
    ax.set_xscale("log"); ax.set_xticks(LINKS); ax.set_xticklabels(LINKS); ax.minorticks_off(); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("D (n_links)"); ax.set_ylabel("probe middle (mean over 5 grid points)"); ax.legend(fontsize=8)
    ax.set_title("Open-loop probe middle vs D", fontsize=10)
    ax = axs[1]
    lo_d = np.percentile(d_boot, 2.5, 0); hi_d = np.percentile(d_boot, 97.5, 0)
    ax.plot(LINKS, d_full, "-o", color="#d95f02"); ax.fill_between(LINKS, lo_d, hi_d, color="#d95f02", alpha=0.18)
    ax.axhline(H2_OPEN_LB, color="k", ls="--", lw=0.8); ax.text(LINKS[0], H2_OPEN_LB + 0.015, "0.20 (CI lower bound must exceed)", fontsize=8)
    ax.set_xscale("log"); ax.set_xticks(LINKS); ax.set_xticklabels(LINKS); ax.minorticks_off(); ax.set_ylim(-0.05, 1.02)
    ax.set_xlabel("D (n_links)"); ax.set_ylabel("Δ = middle(MIP) − middle(FM)"); ax.set_title(f"Δ vs D; slope {s_d:+.3f} [{lo_s:+.3f},{hi_s:+.3f}]", fontsize=10)
    fig.tight_layout(); fig.savefig(figd / "fig3_probe_middle_vs_D.png", dpi=150); plt.close(fig)
    W("\n## 6. 圖\n")
    W("- `results/s1/figs/fig1_auc_vs_D.png`：AUC 對 D（帶 = seed bootstrap 95%）。")
    W("- `results/s1/figs/fig2_success_vs_n.png`：示範數對正規化成功率，每個 D 一個 panel（帶 = seed 最小到最大）。")
    W("- `results/s1/figs/fig3_probe_middle_vs_D.png`：探針 middle 對 D（左）與 Δ 對 D（右）。")

    dres = diag_report(out, W)

    # ------------------------------------------------ not covered
    W("\n## 8. 計畫未涵蓋的情況與處理\n")
    for t in [
        "H2 的 Δ 要在哪個示範量取：§5 H2 沒寫。處理：事先定為 5 網格點等權平均，並逐示範量列出（§4.2 表）。",
        "Y 線的配對單位在多示範量網格下：§6 寫「(方法, D) 的 seed 平均」。處理：主 = 對 seed 與 5 示範量平均（24 對，剛好是最少配對數）；補充 120 對僅供參考。",
        "手臂版 MMD 的 held-out obs、參考分布與特徵映射：§6 未定義。處理見第 5 節；MMD 是在主掃描前加入 runner 的新欄位，其他欄位逐位不變（Modal 回歸檢查）。",
        "§5 設限退路要求的 Tobit 型回歸：未規定實作。處理：改為界限分析（第 3 節），僅描述性。",
        "C3 的計算口徑（哪些格子）：見第 2 節。",
        "D2 的「側別一致率」跨 seed：各 seed 的評估目標不同（評估 seed 不同），無法逐 goal 比較。處理：另加 100 個固定的 common goals（seed 108900）對每個策略做同一探針，一致率 = 非 middle 的 seed 配對中側別相同的比例。",
        "D1–D4 各自 8／4／6／2 格的判讀沒有總合規則：只逐格列出並計數，不自行合成總結。",
    ]:
        W(f"- {t}")
    W("\n## 9. 限制（依據：§11、§9B）\n")
    for t in [
        "表面 D：掃描 A 量到的是冗餘維度的效應，不能直接推到內在維度隨 D 增加的任務（§11）。",
        "障礙只對末端有效（§11）；探針的零階保持對 top/bottom 的 y 數值有放大，middle 判定不受影響（§11）。",
        "K1 在 n=3 的邊際很薄（§9B）；BC／MIP 在示範多時反而崩潰的機制，見第 7 節診斷（只作詮釋）。",
        "生成式方法在高 D 明顯變差（FM 在 n_links=20 的 AUC≈0.17、DDPM≈0.42；final loss 隨 D 單調上升：FM 0.02→0.58、DDPM 0.008→0.29，與示範量幾乎無關）。這與 §2 的 [推論]（24000 步在 D=2 定的，高 D 可能訓練不足）一致，但本掃描沒有針對它的對照實驗（§12 沒有登記對 FM/DDPM 的步數消融），所以「高 D 變差是訓練預算不足」只是推論，不是結論。H1 的斜率因此主要由 D=12、20 的生成式崩潰驅動，且曲線不是線性的（見 fig1）。",
        "D1 的鑑別力有限（goal-blind 策略成功率上限約 0.21，見 D1 節）；D2 在 n=10 時多數探針是 never，可比對的 top/bottom 配對數很少。",
        "Modal CPU 不是逐位可重現：回歸檢查中 FM 與 pilot_r1 逐位相同，但 BC-MLP 同一格 final_loss 差 1.4e-7、成功率差 0.01（loss 曲線逐點相同）。推論：不同 Modal 主機的 CPU 浮點差異。含意：個別格的成功率可能有 ±0.01 級的主機噪聲，遠小於 seed 變異。",
        "5 個 seed、每格 100 條閉環 episode：成功率的 episode 層級誤差約 ±0.03 或更大（§9A 不確定與未做）。",
    ]:
        W(f"- {t}")
    # ------------------------------------------------ 10 post-hoc (descriptive only; not part of any frozen verdict)
    iBC = METHODS.index("BC-MLP")
    def ph_slope(P, sel):
        d = P["auc"][iF] - P["auc"][iM]
        return slope(x[sel], d[sel])
    sel_lo = np.array([L <= 8 for L in LINKS]); sel_all = np.ones(len(LINKS), bool)
    ph = {}
    for nm, sel in (("D<=8", sel_lo), ("all D", sel_all)):
        v0 = ph_slope(P0, sel); lo_, hi_ = pct([ph_slope(p, sel) for p in PB]); ph[nm] = (v0, lo_, hi_)
    figs_dl = np.array([P0["auc"][iF][j] - P0["auc"][iM][j] for j in range(len(LINKS))])
    W("\n## 10. 事後附註（凍結後加入，不改變 §3–§5 的判定）\n")
    W("**以下全部是事後（post-hoc）、描述性分析，不參與任何判定。** CI 沿用 §3 的 seed bootstrap（同一組重抽）。\n")
    W("### 10.1 分段斜率（FM−MIP 的 AUC 差對 ln D）\n")
    W("| 範圍 | D 點 | 斜率（每 ln D） | 95% CI |\n|---|---|---|---|")
    W(f"| 只用 D≤8 | {[L for L in LINKS if L <= 8]} | {ph['D<=8'][0]:+.4f} | [{ph['D<=8'][1]:+.4f}, {ph['D<=8'][2]:+.4f}] |")
    W(f"| 全部 D | {LINKS} | {ph['all D'][0]:+.4f} | [{ph['all D'][1]:+.4f}, {ph['all D'][2]:+.4f}] |")
    W("\n各 D 的 AUC(FM)−AUC(MIP)：" + "，".join(f"D={L}: {figs_dl[j]:+.3f}" for j, L in enumerate(LINKS)) + "。圖：`results/s1/figs/fig1b_auc_vs_D_segmented.png`。\n")
    W("- H1 的負斜率主要由 D=12、20 驅動，且是在固定預算（24000 步）、固定容量下得到的。")
    W("- 生成式方法在高 D 變差的原因尚未區分，可能是訓練步數、正規化、取樣步數或網路寬度；本掃描沒有對照實驗。")
    W("\n### 10.2 D3 抖動的含意\n")
    W("見 §7 D3 表（核對值）：D=3 時 BC 0.947、MIP 0.877、FM 0.483；D=8 時 BC 0.673、MIP 0.757、FM 0.583（有抖動的 s̄）。")
    W("因此 D=2–8 的 FM 正向優勢是「固定起點」條件下的結果，不能推廣到有抖動的任務；能否推廣，待抖動版主掃描決定（尚未執行）。")
    W("\n### 10.3 未解釋的異常\n")
    W(f"- D=20 時 BC-MLP 的 AUC 是 {P0['auc'][iBC][LINKS.index(20)]:.2f}，MIP 是 {P0['auc'][iM][LINKS.index(20)]:.2f}，兩者在高 D 分家。列為未解釋的異常，本報告不提出未經驗證的解釋。")
    # fig1b (original fig1 untouched)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (nm, sel) in zip(axs, (("D<=8", sel_lo), ("all D", sel_all))):
        dall = np.array([p["auc"][iF] - p["auc"][iM] for p in PB])
        ax.plot(LINKS, figs_dl, "-o", color="#3366cc"); ax.fill_between(LINKS, np.percentile(dall, 2.5, 0), np.percentile(dall, 97.5, 0), color="#3366cc", alpha=0.15)
        xs = np.array(LINKS)[sel]; v0 = ph[nm][0]
        yfit = figs_dl[sel].mean() + v0 * (np.log(xs) - np.log(xs).mean())
        ax.plot(xs, yfit, "--", color="k", lw=1.2)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_xscale("log"); ax.set_xticks(LINKS); ax.set_xticklabels(LINKS); ax.minorticks_off()
        ax.set_xlabel("D (n_links)")
        ax.set_title(f"[post-hoc] fit on {nm}: slope {v0:+.3f} [{ph[nm][1]:+.3f},{ph[nm][2]:+.3f}]", fontsize=9)
    axs[0].set_ylabel("AUC(FM) - AUC(MIP)")
    fig.tight_layout(); fig.savefig(figd / "fig1b_auc_vs_D_segmented.png", dpi=150); plt.close(fig)
    W("- `results/s1/figs/fig1b_auc_vs_D_segmented.png`：事後分段擬合（描述性）。")

    rep = out / f"{a.tag}_report.md"
    rep.write_text("\n".join(lines) + "\n\n" + provenance.footer() + "\n")
    print(f"wrote {rep}")
    summary = dict(integrity={k: v for k, v in integ.items() if k != "missing"}, C1=C1, C2=C2, C3=C3, auc_slope=[s_auc, lo_a, hi_a],
                   n90_slope=[s_n90, lo_n, hi_n], delta_slope=[s_d, lo_s, hi_s], diag=dres, meta=provenance.capture())
    (out / f"{a.tag}_summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
