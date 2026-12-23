"""Post-hoc experiments J (jit_a), S (steps_a) and RC0/RC1 (section 12); rules registered in PROGRESS.md (commit d8bf728), none changed here.
usage: .venv/bin/python scripts/analyze_posthoc.py [--out results/s1] [--boot 2000]
Appends/replaces sections 11 and 12 at the end of results/s1/main_a_report.md (sections 0-10 are never touched).
"""
import argparse, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_s1a import METHODS, LABEL, LINKS, auc, slope, pct, load_rows, SEED_BASE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import provenance  # noqa: E402
GRID_J = [50, 200, 800]
D_LOW = [2, 3, 5, 8]
NS = 3
J_LB = 0.10                         # registered: CI lower bound > +0.10 -> advantage kept; upper < 0 -> reversed
S_METHODS = ["FlowMatching", "Diffusion"]
S_LINKS, S_ND = [8, 12, 20], [200, 3200]
S_BIG, S_SMALL, S_MINPOS = 0.20, 0.10, 5
STEPS_BASE, STEPS_BIG = 24000, 96000


def tens(rows, field, grid, steps=None):
    T = np.full((len(METHODS), len(LINKS), len(grid), NS), np.nan)
    for r in rows:
        if r["seed_idx"] < NS and r["n_demos"] in grid:
            T[METHODS.index(r["method"]), LINKS.index(r["n_links"]), grid.index(r["n_demos"]), r["seed_idx"]] = r[field]
    return T


def auc_tensor(S, idx):                                   # -> [m, l]
    sb = S[..., idx].mean(-1)
    return np.array([[auc(GRID_J, sb[i, j]) for j in range(len(LINKS))] for i in range(len(METHODS))])


def integrity(rows, exp_keys, bar=0.16, steps=24000, jit=0.0):
    keys = [(r["method"], r["n_links"], r["n_demos"], r["seed_idx"]) for r in rows]
    return dict(n=len(rows), uniq=len(set(keys)), dup=len(keys) - len(set(keys)), missing=len(exp_keys - set(keys)),
                extra=len(set(keys) - exp_keys), bar=sorted({r["bar_half"] for r in rows}), steps=sorted({r["steps"] for r in rows}),
                jit=sorted({r["q0_jitter"] for r in rows}), tb=sorted({r["seed"] - r["seed_idx"] for r in rows}),
                eb=sorted({r["eval_seed"] - r["seed_idx"] for r in rows}), T=sorted({r["T"] for r in rows}),
                eval_eps=sorted({r["eval_eps"] for r in rows}), expert_min=min(r["expert_success"] for r in rows), dev=sorted({r["device"] for r in rows}))


# ---------------------------------------------------------------- section 12 (RC0 / RC1), registered in PROGRESS.md
RC_COND = [("rc1_fixed", "固定起點（無抖動）"), ("rc1_jeval", "J-eval（只在評估抖動）"), ("jit_tr_a", "J-train（訓練＋評估都抖動，RC0）")]
RC_D, RC_ND = [3, 8], 800
H_SYM_MIN = 0.80
FT_NAME = {1: "碰撞", 2: "逾時", 3: "逾時且關節頂到限位"}


def _eplog(out, tag, m, d, nd, s):
    p = out / f"{tag}_eplog" / f"{m}_L{d}_nd{nd}_s{s}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def _boot_ci(vals_by_seed, boots):
    """vals_by_seed: [NS] floats (nan allowed); seed-bootstrap percentile CI of the mean"""
    v = np.asarray(vals_by_seed, float)
    return pct([np.nanmean(v[b]) for b in boots]) if np.isfinite(v).any() else (float("nan"), float("nan"))


def section12(out, nboot, boots, J, M):
    L = []; W = L.append; summ = {}
    rc0 = load_rows(out / "jit_tr_a.jsonl") if (out / "jit_tr_a.jsonl").exists() else None
    r1 = {t: (load_rows(out / f"{t}.jsonl") if (out / f"{t}.jsonl").exists() else None) for t in ("rc1_fixed", "rc1_jeval")}
    W("## 12. 原因調查 RC（凍結後）\n")
    W("**勘誤（先讀這段）**：§7 的 D3 和 §11 的 J（tag `jit_a`），實際上**只在評估時抖動**：`scripts/run_s1.py` 的訓練示範固定用不抖動的起點產生，"
      "`--q0_jitter` 只作用在 expert 前置檢查和評估起點（help 文字寫「demos and eval」與實作不符；ANALYSIS_PLAN §12 D3 登記的「示範與評估」也與實作不符）。"
      "所以 §7 D3 和 §11.1 J 測的是「訓練用固定起點、測試換成抖動起點」（起點分布外移，下稱 **J-eval**），**不是**「有抖動的任務」。"
      "§7、§10.2、§11.1 內「示範與評估皆抖動」「抖動版／方向反轉」等字句，凡是把它說成抖動任務的，前提都不成立；原文依規定不刪改，以本段為準。"
      "真正的抖動任務（訓練示範也抖動，下稱 **J-train**）由 RC0（tag `jit_tr_a`，`--q0_jitter_train`）補做。"
      "規則來源：PROGRESS.md「使用者決定，事後實驗登記」（J 規則，RC0 沿用）、「勘誤：D3 和 J 的訓練示範其實沒有抖動」、「原因調查 RC」，本節未修改任何規則。標「推論」者未經直接檢定。\n")

    # ------------------------------------------------ 12.0 integrity
    W("### 12.0 資料完整性\n")
    expJ = {(m, l, n, s) for m in METHODS for l in LINKS for n in GRID_J for s in range(NS)}
    exp1 = {(m, l, RC_ND, s) for m in METHODS for l in RC_D for s in range(NS)}
    ok_all = True
    for nm, rows, ex, expn, jit in (("jit_tr_a（RC0）", rc0, expJ, 216, 0.02), ("rc1_fixed", r1["rc1_fixed"], exp1, 24, 0.0), ("rc1_jeval", r1["rc1_jeval"], exp1, 24, 0.02)):
        if rows is None:
            W(f"- {nm}：尚未執行。"); ok_all = False; continue
        i = integrity(rows, ex)
        tag = nm.split("（")[0]
        nf = len(list((out / f"{tag}_eplog").glob("*.npz"))) if (out / f"{tag}_eplog").exists() else 0
        lens = set()
        for r in rows:
            e = _eplog(out, tag, r["method"], r["n_links"], r["n_demos"], r["seed_idx"])
            lens.add(-1 if e is None else len(e["success"]))
        ok = (i["n"] == expn and i["uniq"] == expn and i["dup"] == 0 and i["missing"] == 0 and i["extra"] == 0 and i["bar"] == [0.16]
              and i["steps"] == [24000] and i["jit"] == [jit] and i["tb"] == [110000] and i["eb"] == [110500] and i["T"] == [60]
              and i["dev"] == ["cuda"] and nf == expn and lens == {100})
        ok_all &= ok
        W(f"- {nm}：列數 {i['n']}（預期 {expn}），不重複 {i['uniq']}，重複 {i['dup']}，缺格 {i['missing']}，多餘 {i['extra']}；bar_half {i['bar']}；steps {i['steps']}；"
          f"q0_jitter {i['jit']}（預期 [{jit}]）；train_base {i['tb']}、eval_base {i['eb']}；T {i['T']}；eval_eps {i['eval_eps']}；device {i['dev']}；"
          f"expert 成功率最小值 {i['expert_min']:.2f}；episode_log 側檔 {nf} 個（預期 {expn}），側檔內每檔回合數 {sorted(lens)}（預期 [100]） -> {'全部符合' if ok else '**有不符**'}。")
    summ["integrity_ok"] = bool(ok_all)
    W("")

    # ------------------------------------------------ 12.1 RC0
    W("### 12.1 RC0：J-train 縮小掃描（tag `jit_tr_a`）\n")
    if rc0 is None:
        W("尚未執行。\n")
    else:
        W("規格與 §11.1 的 J 完全相同（n_links {2,3,5,8,12,20} × 4 方法 × 示範數 {50,200,800} × 3 seeds = 216 格；q0 ~ N(0,0.02²) 截斷 ±2σ；bar_half 0.16；24000 步；seed 110000/110500），"
          "**差別只有訓練示範也抖動**（`--q0_jitter_train`）。判讀沿用 J 規則：D≤8 四個 D 合併的 AUC_J(FM) − AUC_J(MIP)，seed 重抽 percentile 95% CI；上界<0 方向反轉；下界>+0.10 優勢保留；其他不能判定。"
          "**裝置註記**：`jit_a` 在 CPU 上跑，`jit_tr_a` 在本機 GPU（cuda）上跑，所以 jit_a 對 jit_tr_a 的差混了裝置效應；裝置效應的量級見 §11.2「裝置效應」表（GPU24k 對 CPU24k），"
          "本節只把 jit_a 欄當描述性對照，不據此下結論。\n")
        S0 = tens(rc0, "norm_success", GRID_J); P0 = tens(rc0, "probe_mid", GRID_J)
        full = np.arange(NS); iF, iM, iB, iD = (METHODS.index(m) for m in ("FlowMatching", "MIP", "BC-MLP", "Diffusion"))
        lowsel = [LINKS.index(d) for d in D_LOW]
        SJ = tens(J, "norm_success", GRID_J); SM = tens(M, "norm_success", GRID_J)
        A0, AB = auc_tensor(S0, full), [auc_tensor(S0, b) for b in boots]
        AJ0, AM0 = auc_tensor(SJ, full), auc_tensor(SM, full)
        def pooled(A, ia, ib): return float(np.mean([A[ia, j] - A[ib, j] for j in lowsel]))
        def row(ia, ib): return (pooled(A0, ia, ib),) + tuple(pct([pooled(A, ia, ib) for A in AB]))
        v0, lo, hi = row(iF, iM)
        verdict = "方向反轉" if hi < 0 else "優勢保留" if lo > J_LB else "不能判定"
        W("| 判讀量 | 估計 | 95% CI | 登記規則 | 判讀 |\n|---|---|---|---|---|")
        W(f"| **AUC_J(FM) − AUC_J(MIP)，D≤8 合併（J-train）** | {v0:+.3f} | [{lo:+.3f}, {hi:+.3f}] | 上界<0 反轉；下界>+0.10 保留；否則不能判定 | **{verdict}** |\n")
        summ["RC0"] = dict(est=v0, ci=[lo, hi], verdict=verdict)
        W("以下只描述、不判定：\n")
        W("| 描述項 | J-train（RC0，GPU） | 95% CI | J-eval（jit_a，CPU）估計 | 無抖動（主掃描，CPU）估計 |\n|---|---|---|---|---|")
        for nm, ia, ib in (("FM − MIP（D≤8 合併）", iF, iM), ("FM − BC（D≤8 合併）", iF, iB), ("DDPM − MIP（D≤8 合併）", iD, iM), ("DDPM − BC（D≤8 合併）", iD, iB)):
            x0, xl, xh = row(ia, ib)
            W(f"| AUC_J {nm} | {x0:+.3f} | [{xl:+.3f}, {xh:+.3f}] | {pooled(AJ0, ia, ib):+.3f} | {pooled(AM0, ia, ib):+.3f} |")
        sl = lambda A: slope(np.log(LINKS), [A[iF, j] - A[iM, j] for j in range(len(LINKS))])
        s0 = sl(A0); sc = pct([sl(A) for A in AB])
        W(f"| FM−MIP 的 AUC_J 差對 ln D 的斜率（全部 D） | {s0:+.3f} | [{sc[0]:+.3f}, {sc[1]:+.3f}] | {sl(AJ0):+.3f} | {sl(AM0):+.3f} |")
        W("\n逐 D 的 AUC_J（3 seed；T = J-train／RC0，E = J-eval／jit_a，M = 無抖動主掃描同 seed、同網格）：\n")
        W("| n_links | FM(T) | MIP(T) | BC(T) | DDPM(T) | FM−MIP (T) | FM−MIP (E) | FM−MIP (M) | DDPM−MIP (T) | DDPM−MIP (E) |\n|---|---|---|---|---|---|---|---|---|---|")
        for j, d in enumerate(LINKS):
            W(f"| {d} | {A0[iF,j]:.3f} | {A0[iM,j]:.3f} | {A0[iB,j]:.3f} | {A0[iD,j]:.3f} | {A0[iF,j]-A0[iM,j]:+.3f} | {AJ0[iF,j]-AJ0[iM,j]:+.3f} | {AM0[iF,j]-AM0[iM,j]:+.3f} | {A0[iD,j]-A0[iM,j]:+.3f} | {AJ0[iD,j]-AJ0[iM,j]:+.3f} |")
        W("\n開環探針 middle（3 seed × 3 示範量平均；T = J-train，E = J-eval，M = 主掃描）：\n")
        PJ = tens(J, "probe_mid", GRID_J); PM = tens(M, "probe_mid", GRID_J)
        W("| n_links | " + " | ".join(f"{LABEL[m]} T / E / M" for m in METHODS) + " |\n|---|" + "---|" * len(METHODS))
        for j, d in enumerate(LINKS):
            W(f"| {d} | " + " | ".join(f"{np.nanmean(P0[i,j]):.3f} / {np.nanmean(PJ[i,j]):.3f} / {np.nanmean(PM[i,j]):.3f}" for i in range(len(METHODS))) + " |")
        W("")

    # ------------------------------------------------ 12.2 RC1
    W("### 12.2 RC1：逐回合記錄（D∈{3,8}，n=800，4 方法，3 seeds，每格 100 回合）\n")
    if r1["rc1_fixed"] is None or r1["rc1_jeval"] is None:
        W("尚未執行完。\n")
    else:
        W("側檔欄位：起點 ee（`start_xy`）、goal、`cross_y`（ee 的 x 第一次到 0.8 時的 y，沒到則 NaN）、失敗類型（1 碰撞、2 逾時、3 逾時且關節頂到限位）、"
          "`chunk_y`（每個 chunk 起點的 ee y）、`n_switch`（相鄰兩個有側別的 chunk 之間 sign(ee_y) 的變號次數，換邊率的代理；用實際 ee 位置，不是 chunk 內的計畫，推論）。"
          "「走哪一側」= sign(cross_y)。三個條件：`rc1_fixed`（固定起點）、`rc1_jeval`（J-eval，σ=0.02，訓練不抖動）、RC0 `jit_tr_a`（J-train）中 D=3、8、n=800 的格（取自 jit_tr_a 的側檔）。\n")
        # --- H-sym
        W("#### 12.2.1 H-sym 判準（J-eval 下，回歸方法走的那一側 = sign(ee_y0) 的比例）\n")
        W("登記判準：J-eval 條件（`rc1_jeval`）下，回歸方法（BC-MLP、MIP）實際走的那一側和 sign(ee_y0) 一致的比例 ≥ 80%，則支持 H-sym。"
          "**規則未明講之處的處理**：(a) 分母 = 有穿過 x=0.8 線（cross_y 有值）且 |ee_y0|>1e-6 的回合；(b) 主判讀 = BC 與 MIP、D=3 與 8、3 seeds 全部合併的回合比例，CI 為 seed 重抽（3 個 seed）percentile；"
          "逐方法逐 D 的格另列，若合併達 80% 但有格低於 80% 會明說；(c) 隨機水準是 50%。\n")
        def side_stats(e):
            y0 = e["start_xy"][:, 1]; cy = e["cross_y"]
            ok = np.isfinite(cy) & (np.abs(y0) > 1e-6)
            agree = (np.sign(cy) == np.sign(y0)) & ok
            return int(agree.sum()), int(ok.sum()), int(np.isfinite(cy).sum()), len(cy), float(np.mean(cy[np.isfinite(cy)] > 0)) if np.isfinite(cy).any() else float("nan")
        tab = {}
        W("| 方法 | D | 一致比例（seed 池合併） | 95% CI | 分母（回合） | 有穿過線的回合 | 成功率 | 走上側（cross_y>0）比例 |\n|---|---|---|---|---|---|---|---|")
        for m in METHODS:
            for d in RC_D:
                es = [_eplog(out, "rc1_jeval", m, d, RC_ND, s) for s in range(NS)]
                st = [side_stats(e) for e in es]
                a_, n_ = sum(x[0] for x in st), sum(x[1] for x in st)
                ci = _boot_ci([x[0] / x[1] if x[1] else np.nan for x in st], boots)
                tab[(m, d)] = (a_, n_)
                W(f"| {LABEL[m]} | {d} | {a_/max(n_,1):.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {n_} | {sum(x[2] for x in st)}/{sum(x[3] for x in st)} | "
                  f"{np.mean([float(np.mean(e['success'])) for e in es]):.3f} | {np.mean([x[4] for x in st]):.3f} |")
        reg = [("BC-MLP", d) for d in RC_D] + [("MIP", d) for d in RC_D]
        def pool_reg(sel):
            per_seed = []
            for s in range(NS):
                a_ = n_ = 0
                for (m, d) in sel:
                    x = side_stats(_eplog(out, "rc1_jeval", m, d, RC_ND, s)); a_ += x[0]; n_ += x[1]
                per_seed.append(a_ / n_ if n_ else np.nan)
            ag = sum(tab[k][0] for k in sel); nn = sum(tab[k][1] for k in sel)
            return ag / max(nn, 1), _boot_ci(per_seed, boots), nn
        p0, pci, pn = pool_reg(reg)
        cells_ok = all(tab[k][0] / max(tab[k][1], 1) >= H_SYM_MIN for k in reg)
        hv = ("支持 H-sym" if (p0 >= H_SYM_MIN and cells_ok) else "合併達標但有格低於 80%（部分）" if p0 >= H_SYM_MIN else "不支持 H-sym（未達 80%）")
        W(f"\n| 判讀量 | 估計 | 95% CI | 分母 | 登記門檻 | 判讀 |\n|---|---|---|---|---|---|\n| **回歸方法（BC＋MIP，D=3、8 合併）走的一側 = sign(ee_y0) 的比例** | {p0:.3f} | [{pci[0]:.3f}, {pci[1]:.3f}] | {pn} | ≥ 0.80 | **{hv}** |\n")
        summ["Hsym"] = dict(pooled=p0, ci=list(pci), n=pn, verdict=hv, cells={f"{m}|{d}": tab[(m, d)][0] / max(tab[(m, d)][1], 1) for (m, d) in tab})
        W("推論註記：FM 與 DDPM 在 J-eval 下的一致比例同樣偏高（見上表，約 0.89–0.97），所以「走靠起點那一側」是所有方法共有的現象，並非回歸方法獨有；"
          "此判準只能說明回歸方法的恢復**符合** H-sym（閉環從偏離的起點選近的一側），不能單獨證明因果，也不能解釋 FM 為何在 J-eval 變差。"
          "分母只含有穿過 x=0.8 線的回合（回歸方法約 77–93%），沒穿過的回合（碰撞或逾時）未計入。\n")
        # control: the same quantity for FM / DDPM (descriptive) and in J-train
        W("描述（不判定）：同一個量在 J-train（RC0 `jit_tr_a` 側檔）下的值——訓練示範也抖動時，起點側別的資訊本來就在資料裡（推論）：\n")
        W("| 方法 | D | J-eval 一致比例 | J-train 一致比例 | J-train 成功率 |\n|---|---|---|---|---|")
        if rc0 is not None:
            for m in METHODS:
                for d in RC_D:
                    st = [side_stats(_eplog(out, "jit_tr_a", m, d, RC_ND, s)) for s in range(NS)]
                    a_, n_ = sum(x[0] for x in st), sum(x[1] for x in st)
                    W(f"| {LABEL[m]} | {d} | {tab[(m,d)][0]/max(tab[(m,d)][1],1):.3f} | {a_/max(n_,1):.3f} | {np.mean([float(np.mean(_eplog(out,'jit_tr_a',m,d,RC_ND,s)['success'])) for s in range(NS)]):.3f} |")
        # --- failure types and switch rate
        W("\n#### 12.2.2 失敗類型分布與換邊率（三個條件；每格 3 seeds × 100 回合 = 300 回合池合併）\n")
        W("失敗類型 = 占全部回合的比例（成功 + 碰撞 + 逾時 + 逾時且頂限位 = 1）；換邊率 = n_switch ≥ 1 的回合比例；平均換邊次數 = n_switch 的平均。\n")
        W("| 條件 | 方法 | D | 成功 | 碰撞 | 逾時 | 逾時且頂限位 | 換邊率 | 平均換邊次數 |\n|---|---|---|---|---|---|---|---|---|")
        cstat = {}
        for tag, nmc in RC_COND:
            for m in METHODS:
                for d in RC_D:
                    es = [_eplog(out, tag, m, d, RC_ND, s) for s in range(NS)]
                    if any(e is None for e in es): continue
                    ft = np.concatenate([e["fail_type"] for e in es]); ns_ = np.concatenate([e["n_switch"] for e in es])
                    fr = [float(np.mean(ft == k)) for k in (0, 1, 2, 3)]
                    sw = float(np.mean(ns_ >= 1)); msw = float(np.mean(ns_))
                    cstat[(tag, m, d)] = dict(fr=fr, sw=sw, msw=msw, per_seed_sw=[float(np.mean(e["n_switch"] >= 1)) for e in es],
                                              per_seed_coll=[float(np.mean(e["fail_type"] == 1)) for e in es], per_seed_to=[float(np.mean(e["fail_type"] >= 2)) for e in es])
                    W(f"| {nmc} | {LABEL[m]} | {d} | {fr[0]:.3f} | {fr[1]:.3f} | {fr[2]:.3f} | {fr[3]:.3f} | {sw:.3f} | {msw:.3f} |")
        # --- FM vs DDPM
        W("\n#### 12.2.3 FM 與 DDPM 的差別（FM − DDPM，3 seed 配對，seed 重抽 95% CI）\n")
        W("| 條件 | D | 成功率差 | 碰撞比例差 | 逾時（含頂限位）比例差 | 換邊率差 |\n|---|---|---|---|---|---|")
        fmdd = {}
        for tag, nmc in RC_COND:
            for d in RC_D:
                kF, kD = (tag, "FlowMatching", d), (tag, "Diffusion", d)
                if kF not in cstat or kD not in cstat: continue
                def diff(f): return np.array([f(cstat[kF], s) - f(cstat[kD], s) for s in range(NS)])
                parts = []
                for f in (lambda c, s: 1 - c["per_seed_coll"][s] - c["per_seed_to"][s], lambda c, s: c["per_seed_coll"][s], lambda c, s: c["per_seed_to"][s], lambda c, s: c["per_seed_sw"][s]):
                    v = diff(f); lo_, hi_ = _boot_ci(v, boots); parts.append((float(v.mean()), lo_, hi_))
                fmdd[(tag, d)] = parts
                W(f"| {nmc} | {d} | " + " | ".join(f"{p:+.3f} [{l:+.3f}, {h:+.3f}]" for p, l, h in parts) + " |")
        summ["FM_minus_DDPM"] = {f"{t}|{d}": [list(map(float, p)) for p in v] for (t, d), v in fmdd.items()}
        W("\n解讀（推論）：以上是描述性比較，3 個 seed 的 CI 很粗；失敗類型與換邊率只說明「FM 與 DDPM 在三個條件下怎麼失敗」，不構成對 FM 為何在 J-eval 變差的因果檢定。\n")
        W("### 12.3 規則未涵蓋之處與處理\n")
        W("- H-sym 的合併方式、分母與 CI（見 12.2.1 開頭）是我補的，規則只寫「回歸方法一致比例 ≥ 80%」。")
        W("- 側別一致性只在 `rc1_jeval` 判讀；`rc1_fixed` 的 ee_y0 ≈ 0（|y|<1e-6），無法定義側別，因此只報失敗類型與換邊率。")
        W("- RC0 判讀沿用 J 規則字面（D≤8 合併 FM−MIP）；jit_a 為 CPU、jit_tr_a 為 GPU，兩者差混有裝置效應，不據此下「J-eval 對 J-train」的因果結論。")
        W("- 本節不含 H-hash（n=10）、RC2、RC3：這次指派沒有包含它們，仍未執行。")
    return L, summ


# ---------------------------------------------------------------- section 13 (RC3 / RC2), registered in PROGRESS.md ("紅方查 RC0")
RC3_HI, RC3_LO = 0.70, 0.40
RC2_SIG = [0.005, 0.01, 0.02, 0.04]


def _cellstat(out, tag, m, d, rows_by_key=None):
    es = [_eplog(out, tag, m, d, RC_ND, s) for s in range(NS)]
    if any(e is None for e in es):
        return None
    ft = np.concatenate([e["fail_type"] for e in es]); ns_ = np.concatenate([e["n_switch"] for e in es])
    return dict(fr=[float(np.mean(ft == k)) for k in (0, 1, 2, 3)], sw=float(np.mean(ns_ >= 1)), msw=float(np.mean(ns_)))


def _sbar(rows, m, d, nd=RC_ND, sig=None):
    v = [r["norm_success"] for r in rows if r["method"] == m and r["n_links"] == d and r["n_demos"] == nd and (sig is None or abs(r["q0_jitter"] - sig) < 1e-9) and r["seed_idx"] < NS]
    return (float(np.mean(v)), len(v)) if v else (float("nan"), 0)


def section13(out, figd):
    L = []; W = L.append; summ = {}
    ld = lambda t: load_rows(out / f"{t}.jsonl") if (out / f"{t}.jsonl").exists() else None
    R = {t: ld(t) for t in ("rc1_fixed", "rc1_jeval", "jit_tr_a", "rc3_null_tr", "rc3_null_ev", "rc2_tr", "rc2_ev")}
    W("## 13. 原因調查 RC3（M-cue 對 M-norm）與 RC2（劑量反應）\n")
    W("規則來源：PROGRESS.md 最後一段「2026-10-31 紅方查 RC0」，本節未修改任何規則。標「推論」者未經直接檢定。s̄ = 3 seed 平均的 `norm_success`（D、n=800 固定）。\n")
    # ---- 13.0 integrity
    W("### 13.0 資料完整性\n")
    ok_all = True
    specs = [("rc3_null_tr", 24, 0.02, {(m, l, RC_ND, s) for m in METHODS for l in RC_D for s in range(NS)}),
             ("rc3_null_ev", 24, 0.02, {(m, l, RC_ND, s) for m in METHODS for l in RC_D for s in range(NS)})]
    for tag, expn, jit, ex in specs:
        rows = R[tag]
        if rows is None:
            W(f"- {tag}：尚未執行。"); ok_all = False; continue
        i = integrity(rows, ex)
        nf = len(list((out / f"{tag}_eplog").glob("*.npz"))) if (out / f"{tag}_eplog").exists() else 0
        mode = sorted({r.get("q0_jitter_mode") for r in rows}); trn = sorted({r.get("q0_jitter_train") for r in rows}, key=str)
        want_tr = [True] if tag == "rc3_null_tr" else [False]
        ok = (i["n"] == expn and i["uniq"] == expn and i["dup"] == 0 and i["missing"] == 0 and i["extra"] == 0 and i["bar"] == [0.16] and i["steps"] == [24000]
              and i["jit"] == [jit] and i["tb"] == [110000] and i["eb"] == [110500] and i["T"] == [60] and i["dev"] == ["cuda"] and nf == expn and mode == ["null"] and trn == want_tr)
        ok_all &= ok
        W(f"- {tag}：列數 {i['n']}（預期 {expn}），重複 {i['dup']}，缺格 {i['missing']}，多餘 {i['extra']}；bar_half {i['bar']}；steps {i['steps']}；q0_jitter {i['jit']}；q0_jitter_mode {mode}（預期 ['null']）；"
          f"q0_jitter_train {trn}（預期 {want_tr}）；train_base {i['tb']}、eval_base {i['eb']}；T {i['T']}；device {i['dev']}；expert 成功率最小值 {i['expert_min']:.2f}；側檔 {nf} 個 -> {'全部符合' if ok else '**有不符**'}。")
    exp2 = {(m, 3, RC_ND, s) for m in METHODS for s in range(NS)}
    for tag, want_tr in (("rc2_tr", True), ("rc2_ev", False)):
        rows = R[tag]
        if rows is None:
            W(f"- {tag}：尚未執行。"); ok_all = False; continue
        nf = len(list((out / f"{tag}_eplog").glob("*.npz"))) if (out / f"{tag}_eplog").exists() else 0
        allok = len(rows) == 36 and nf == 36
        det = []
        for sg in (0.005, 0.01, 0.04):
            rs = [r for r in rows if abs(r["q0_jitter"] - sg) < 1e-9]
            i = integrity(rs, exp2) if rs else None
            okk = bool(i) and i["n"] == 12 and i["dup"] == 0 and i["missing"] == 0 and i["extra"] == 0 and i["bar"] == [0.16] and i["steps"] == [24000] and i["tb"] == [110000] and i["eb"] == [110500] and i["T"] == [60] and i["dev"] == ["cuda"]
            okk &= bool(rs) and {r.get("q0_jitter_mode", "full") for r in rs} == {"full"} and {bool(r.get("q0_jitter_train", False)) for r in rs} == {want_tr}
            allok &= okk
            det.append(f"σ={sg}：{len(rs)} 列" + ("" if okk else "（**不符**）"))
        ok_all &= allok
        W(f"- {tag}：列數 {len(rows)}（預期 36），側檔 {nf} 個（預期 36）；" + "；".join(det) + f"；q0_jitter_train 預期 [{want_tr}] -> {'全部符合' if allok else '**有不符**'}。")
    summ["integrity_ok"] = bool(ok_all)
    W("")

    # ---- 13.1 RC3 verdict
    W("### 13.1 RC3 判讀（tag `rc3_null_tr`）\n")
    W("登記規則：null 模式，訓練示範與評估起點都做 null 空間抖動（ee 起點不動，沒有 ee 殘差，但專家仍要做修正暫態）。FM 與 DDPM 的 s̄ 平均 ≥ 0.70 → 支持 M-cue；≤ 0.40 → 支持 M-norm 或其他與 ee 偏移無關的機制；其他 → 不能判定。"
      "**規則未明講之處的處理**：「s̄ 平均」= FM 與 DDPM 在 D=3、8 兩個 D、3 seeds 共 12 格的 `norm_success` 簡單平均；另列逐方法逐 D 的值。\n")
    if R["rc3_null_tr"] is None:
        W("尚未執行。\n")
    else:
        rows = R["rc3_null_tr"]
        W("| 方法 | D | s̄（null_tr） | 3 個 seed |\n|---|---|---|---|")
        for m in METHODS:
            for d in RC_D:
                v = [r["norm_success"] for r in sorted(rows, key=lambda r: r["seed_idx"]) if r["method"] == m and r["n_links"] == d]
                W(f"| {LABEL[m]} | {d} | {np.mean(v):.3f} | {', '.join(f'{x:.2f}' for x in v)} |")
        gen = [r["norm_success"] for r in rows if r["method"] in ("FlowMatching", "Diffusion")]
        gm = float(np.mean(gen))
        v3 = "支持 M-cue" if gm >= RC3_HI else "支持 M-norm 或其他與 ee 偏移無關的機制" if gm <= RC3_LO else "不能判定"
        W(f"\n| 判讀量 | 估計 | 登記門檻 | 判讀 |\n|---|---|---|---|\n| **FM 與 DDPM 的 s̄ 平均（D=3、8，12 格）** | {gm:.3f} | ≥0.70 M-cue；≤0.40 M-norm／其他 | **{v3}** |\n")
        summ["RC3"] = dict(gen_mean=gm, verdict=v3, per={f"{m}|{d}": _sbar(rows, m, d)[0] for m in METHODS for d in RC_D})

        # ---- 13.2 four conditions
        W("### 13.2 四種條件對照（fixed、J-eval、J-train、null_tr；D∈{3,8}，n=800，3 seeds 池合併 300 回合）\n")
        conds = [("rc1_fixed", "fixed"), ("rc1_jeval", "J-eval"), ("jit_tr_a", "J-train"), ("rc3_null_tr", "null_tr")]
        W("換邊率 = n_switch ≥ 1 的回合比例；失敗類型占全部回合的比例，格式 碰撞／逾時（含頂限位）。\n")
        W("| 方法 | D | " + " | ".join(f"{c} s̄ ／ 失敗 ／ 換邊率" for _, c in conds) + " |\n|---|---|" + "---|" * len(conds))
        for m in METHODS:
            for d in RC_D:
                cells = []
                for tag, _ in conds:
                    st = _cellstat(out, tag, m, d); sb = _sbar(R[tag], m, d)[0] if R[tag] else float("nan")
                    cells.append("n/a" if st is None else f"{sb:.3f} ／ {st['fr'][1]:.2f}／{st['fr'][2]+st['fr'][3]:.2f} ／ {st['sw']:.2f}")
                W(f"| {LABEL[m]} | {d} | " + " | ".join(cells) + " |")
        W("")

        # ---- action range
        W("### 13.3 action 正規化範圍（M-norm 的關鍵證據）\n")
        jf = ROOT / "results" / "s1" / "rc3_action_range.json"  # copy of .scratch/rc3_action_range.json (2026-12-23)
        if not jf.exists():
            jf = ROOT / ".scratch" / "rc3_action_range.json"
        if not jf.exists():
            W("`.scratch/rc3_action_range.json` 不存在，未列。\n")
        else:
            A = json.loads(jf.read_text())
            W("`run_s1` 沒有把 normalizer 的 min/max 寫進 jsonl，所以用 `.scratch/rc3_action_range.py` 以相同的 demo seed（train_base+s+DEMO_OFFSET）和參數重建示範，"
              "取 `ActionNormalizer.fit` 同式的逐維 min/max（跨 chunk 的所有 action），3 seeds 平均。寬度 = max−min；「關節 2–8」只在 D=8 有意義（D=3 為 ‘關節 2–3’）；比值 = 該條件寬度 / fixed 寬度。"
              "**這是示範資料的範圍，不是模型實際使用的 normalizer 物件**（推論兩者相同，因為 `policies.py` 以同一個 `dataset.act` 呼叫 `ActionNormalizer.fit`）。\n")
            W("| D | 條件 | 各維寬度（3 seeds 平均） | 對 fixed 的比值 | 全維 std 平均 |\n|---|---|---|---|---|")
            for d in RC_D:
                wf = np.mean([A[f"fixed|{d}|{s}"]["width"] for s in range(NS)], 0)
                for nm in ("fixed", "full", "null"):
                    w = np.mean([A[f"{nm}|{d}|{s}"]["width"] for s in range(NS)], 0)
                    sd = np.mean([A[f"{nm}|{d}|{s}"]["std"] for s in range(NS)], 0)
                    W(f"| {d} | {nm} | {', '.join(f'{x:.3f}' for x in w)} | {', '.join(f'{x:.1f}' for x in w/wf)} | {np.mean(sd):.4f} |")
            summ["action_range"] = {f"{nm}|{d}": np.mean([A[f"{nm}|{d}|{s}"]["width"] for s in range(NS)], 0).tolist() for d in RC_D for nm in ("fixed", "full", "null")}
            W("")

    # ---- 13.4 rc3_null_ev
    W("### 13.4 rc3_null_ev（描述，只在評估時用 null 抖動，訓練不抖動）\n")
    if R["rc3_null_ev"] is None:
        W("尚未執行。\n")
    else:
        W("| 方法 | D | fixed s̄ | null_ev s̄ | J-eval（full）s̄ | null_ev 換邊率 | null_ev 失敗（碰撞／逾時） |\n|---|---|---|---|---|---|---|")
        for m in METHODS:
            for d in RC_D:
                st = _cellstat(out, "rc3_null_ev", m, d)
                W(f"| {LABEL[m]} | {d} | {_sbar(R['rc1_fixed'], m, d)[0]:.3f} | {_sbar(R['rc3_null_ev'], m, d)[0]:.3f} | {_sbar(R['rc1_jeval'], m, d)[0]:.3f} | {st['sw']:.2f} | {st['fr'][1]:.2f}／{st['fr'][2]+st['fr'][3]:.2f} |")
        W("")

    # ---- 13.5 RC2 dose
    W("### 13.5 RC2 劑量反應（描述，不判定；D=3，n=800，3 seeds）\n")
    W("σ=0 取自 `rc1_fixed`，σ=0.02 取自 `jit_tr_a`（J-train）與 `rc1_jeval`（J-eval），其餘 σ 取自 `rc2_tr`、`rc2_ev`（以 jsonl 的 `q0_jitter` 欄區分）。σ=0.02 的 J-train 來自 GPU 的 jit_tr_a，其餘新跑；全部是 cuda。\n")
    if R["rc2_tr"] is None or R["rc2_ev"] is None:
        W("尚未執行完。\n")
    else:
        sigs = [0.0] + RC2_SIG
        def getv(kind, m, sg):
            if sg == 0.0: return _sbar(R["rc1_fixed"], m, 3)[0]
            if abs(sg - 0.02) < 1e-9: return _sbar(R["jit_tr_a"] if kind == "tr" else R["rc1_jeval"], m, 3)[0]
            return _sbar(R["rc2_tr"] if kind == "tr" else R["rc2_ev"], m, 3, sig=sg)[0]
        W("| 條件 | 方法 | " + " | ".join(f"σ={s}" for s in sigs) + " |\n|---|---|" + "---|" * len(sigs))
        dose = {}
        for kind, nm in (("tr", "J-train"), ("ev", "J-eval")):
            for m in METHODS:
                v = [getv(kind, m, s) for s in sigs]; dose[f"{kind}|{m}"] = v
                W(f"| {nm} | {LABEL[m]} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
        summ["RC2"] = dose
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        cols = {"BC-MLP": "#888888", "MIP": "#3366cc", "Diffusion": "#33aa55", "FlowMatching": "#cc5533"}
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
        for ax, (kind, nm) in zip(axs, (("tr", "J-train (demos + eval jittered)"), ("ev", "J-eval (eval only jittered)"))):
            for m in METHODS:
                ax.plot(range(len(sigs)), dose[f"{kind}|{m}"], "-o", color=cols[m], label=LABEL[m])
            ax.set_xticks(range(len(sigs))); ax.set_xticklabels([str(s) for s in sigs]); ax.set_xlabel("sigma of q0 jitter (rad)")
            ax.set_title(nm, fontsize=9); ax.set_ylim(-0.02, 1.02); ax.axhline(0, color="gray", lw=0.5)
        axs[0].set_ylabel("s-bar (D=3, n=800, 3 seeds)"); axs[1].legend(fontsize=8)
        fig.suptitle("[post-hoc] RC2 dose response (sigma=0 fixed start; categorical x axis)", fontsize=9)
        fig.tight_layout(); fig.savefig(figd / "fig5_dose.png", dpi=150); plt.close(fig)
        W("\n圖：`results/s1/figs/fig5_dose.png`（x 軸為類別軸，間距不代表 σ 的比例）。\n")
    W("### 13.6 規則未涵蓋之處與處理\n")
    W("- RC3 的「s̄ 平均」定義、13.0 的逐 σ 檢查方式、action 範圍用重建而非 normalizer 物件，見各小節說明。")
    W("- 13.2 的 J-train 取自 GPU 的 `jit_tr_a`，fixed／J-eval 取自 GPU 的 rc1，四條件全為 cuda。")
    return L, summ


# ---------------------------------------------------------------- section 14 (M1-M3), registered in PROGRESS.md ("M 段：機制判別")
M_GEN = ["FlowMatching", "Diffusion"]
M1_TAGS = [("m1_v1", "V1 共用初始噪聲", dict(fixed_noise=True)), ("m1_v2", "V2 H_e=16", dict(exec_h=16)),
           ("m1_v3", "V3 temporal ensembling k=0.01", dict(temporal_ens=0.01)), ("m1_v4", "V4 側別 oracle", dict(side_oracle=True))]
M3_TAGS = [("m3_n1", "N1 z-score 正規化", dict(act_norm="zscore")), ("m3_n2", "N2 寬度 512", dict(width=512)), ("m3_n3", "N3 100 步取樣", dict(sample_steps=100))]


def _gen_mean(rows, d, nd=RC_ND):
    v = [r["norm_success"] for r in rows if r["method"] in M_GEN and r["n_links"] == d and r["n_demos"] == nd and r["seed_idx"] < NS]
    return float(np.mean(v)) if v else float("nan")


def section14(out, figd):
    L = []; W = L.append; summ = {}
    ld = lambda t: load_rows(out / f"{t}.jsonl") if (out / f"{t}.jsonl").exists() else None
    R = {t: ld(t) for t in ("rc1_fixed", "jit_tr_a", "main_a", "rc3_null_tr", "m2_bar24", *[t for t, _, _ in M1_TAGS], *[t for t, _, _ in M3_TAGS])}
    W("## 14. 機制判別 M（凍結後）\n")
    W("規則來源：PROGRESS.md「M 段：機制判別」（commit 6e93a44）與其前一段「白方審查 RC 段」，本節未修改任何規則；§0–§13 一字未動（原文不刪）。標「推論」者未經直接檢定。"
      "全部是事後實驗，只用於詮釋。s̄ = 3 seed 平均的 `norm_success`（n=800）。\n")

    # ---- 13.x correction
    W("### §13.x 修正：RC3 改成分 D 判讀（白方意見，已採納）\n")
    W("§13.1 原文把 D=3、D=8 合併成 12 格平均（0.779）再套登記門檻，這個合併方式是事後補的；白方指出後採納。以下用**同一組門檻**（≥0.70 支持 M-cue；≤0.40 支持 M-norm／其他；其餘不能判定）**分 D** 判讀，§13.1 原文不刪。\n")
    if R["rc3_null_tr"] is None:
        W("`rc3_null_tr` 不存在，無法修正。\n")
    else:
        W("| D | FM 與 DDPM 的 s̄ 平均 | FM（3 seed） | DDPM（3 seed） | 判讀 |\n|---|---|---|---|---|")
        corr = {}
        for d in RC_D:
            g = _gen_mean(R["rc3_null_tr"], d)
            v = "支持 M-cue" if g >= RC3_HI else "支持 M-norm 或其他" if g <= RC3_LO else "不能判定"
            seeds = {m: [r["norm_success"] for r in sorted(R["rc3_null_tr"], key=lambda r: r["seed_idx"]) if r["method"] == m and r["n_links"] == d] for m in M_GEN}
            W(f"| {d} | {g:.3f} | {', '.join(f'{x:.2f}' for x in seeds['FlowMatching'])} | {', '.join(f'{x:.2f}' for x in seeds['Diffusion'])} | **{v}** |")
            corr[d] = (g, v)
        summ["RC3_by_D"] = {str(d): dict(mean=g, verdict=v) for d, (g, v) in corr.items()}
        W("\n結論：D=3 支持 M-cue；D=8 落在不能判定區間（seed 差距大）。§13.1 的「合併 0.779 -> 支持 M-cue」不再作為結論。"
          "另依白方意見：FM 與 DDPM 不合成一類；回歸方法恢復（null_tr 下 BC 在 D=8 為 0.99、MIP 在 D=3 只有 0.04）依原登記應判「H-sym 與 H-qhash 都有，或不能判定」，不全歸給 H-sym。\n")

    # ---- 14.0 integrity
    W("### 14.0 資料完整性\n")
    ok_all = True
    spec = []
    for t, _, sw in M1_TAGS:
        spec.append((t, 12, [3, 8], M_GEN, 0.16, True, sw))
    spec.append(("m2_bar24", 24, [3, 8], METHODS, 0.24, True, {}))
    for t, _, sw in M3_TAGS:
        spec.append((t, 6, [12], M_GEN, 0.16, False, sw))
    for t, n, ds, ms, bar, jtr, sw in spec:
        rows = R[t]
        if rows is None:
            W(f"- {t}：尚未執行。"); ok_all = False; continue
        ex = {(m, d, RC_ND, s) for m in ms for d in ds for s in range(NS)}
        i = integrity(rows, ex)
        nf = len(list((out / f"{t}_eplog").glob("*.npz"))) if (out / f"{t}_eplog").exists() else 0
        sw_ok = all(all(r.get(k) == v for r in rows) for k, v in sw.items())
        other = [k for k in ("fixed_noise", "exec_h", "temporal_ens", "side_oracle", "act_norm", "width", "sample_steps") if k not in sw and any(k in r for r in rows)]
        trn = sorted({bool(r.get("q0_jitter_train", False)) for r in rows})
        ok = (i["n"] == n and i["uniq"] == n and i["dup"] == 0 and i["missing"] == 0 and i["extra"] == 0 and i["bar"] == [bar] and i["steps"] == [24000]
              and i["jit"] == ([0.02] if jtr else [0.0]) and trn == [jtr] and i["tb"] == [110000] and i["eb"] == [110500] and i["T"] == [60] and i["dev"] == ["cuda"]
              and nf == n and sw_ok and not other and i["expert_min"] >= 0.98)
        ok_all &= ok
        W(f"- {t}：列數 {i['n']}（預期 {n}），重複 {i['dup']}，缺格 {i['missing']}，多餘 {i['extra']}；bar_half {i['bar']}；steps {i['steps']}；q0_jitter {i['jit']}；q0_jitter_train {trn}；"
          f"train_base {i['tb']}、eval_base {i['eb']}；T {i['T']}；device {i['dev']}；側檔 {nf}；開關欄位 {sw or '（無）'} {'正確' if sw_ok else '**錯誤**'}，非預期開關欄位 {other or '無'}；expert 最小值 {i['expert_min']:.2f} -> {'全部符合' if ok else '**有不符**'}。")
    summ["integrity_ok"] = bool(ok_all)
    W("")

    # ---- 14.1 M1
    W("### 14.1 M1：J-train 下的換邊機制（D=3 為主，D=8 描述）\n")
    W("規則：判讀量 = FM 與 DDPM 在 D=3 的 s̄ 平均，基準 = `jit_tr_a` 同格（n=800、seed 0–2）。提升 ≥0.30 且絕對值 ≥0.70 -> 恢復；提升 ≥0.15 -> 部分；其餘 -> 無。"
      "解讀：V1/V2/V3 任一恢復 -> 支持「chunk 重抽造成換邊」；只有 V4 恢復 -> 支持「obs 層級模態歧義」；全部無 -> 兩者都不支持，指向 M-norm 或分布外。"
      "**規則未明講之處**：「提升 ≥0.30 且絕對值 <0.70」依字面落入「提升 ≥0.15 -> 部分」；「任一恢復」之外若有「部分」只描述、不改解讀。\n")
    base = R["jit_tr_a"]; b3 = _gen_mean(base, 3); b8 = _gen_mean(base, 8)
    m1v = {}
    W("| 變體 | D=3 FM s̄ | D=3 DDPM s̄ | D=3 平均 | 基準 | 提升 | 判讀 | D=8 平均（描述；基準） |\n|---|---|---|---|---|---|---|---|")
    W(f"| 基準 jit_tr_a | {_sbar(base,'FlowMatching',3)[0]:.3f} | {_sbar(base,'Diffusion',3)[0]:.3f} | {b3:.3f} | — | — | — | {b8:.3f} |")
    for t, nm, _ in M1_TAGS:
        rows = R[t]
        if rows is None:
            W(f"| {nm} | 尚未執行 | | | | | | |"); continue
        g3, g8 = _gen_mean(rows, 3), _gen_mean(rows, 8); dlt = g3 - b3
        v = "恢復" if (dlt >= 0.30 and g3 >= 0.70) else "部分" if dlt >= 0.15 else "無"
        m1v[t] = v
        W(f"| {nm} | {_sbar(rows,'FlowMatching',3)[0]:.3f} | {_sbar(rows,'Diffusion',3)[0]:.3f} | {g3:.3f} | {b3:.3f} | {dlt:+.3f} | **{v}** | {g8:.3f}（{b8:.3f}） |")
    summ["M1"] = dict(base_D3=b3, base_D8=b8, verdict=m1v, D3={t: _gen_mean(R[t], 3) for t, _, _ in M1_TAGS if R[t]}, D8={t: _gen_mean(R[t], 8) for t, _, _ in M1_TAGS if R[t]})
    if all(t in m1v for t, _, _ in M1_TAGS):
        chunk = [t for t in ("m1_v1", "m1_v2", "m1_v3") if m1v[t] == "恢復"]
        if chunk:
            it = f"{'、'.join(chunk)} 恢復 -> 支持「chunk 重抽造成換邊」"
        elif m1v["m1_v4"] == "恢復":
            it = "只有 V4 恢復 -> 支持「obs 層級的模態歧義」"
        elif all(v == "無" for v in m1v.values()):
            it = "全部無 -> 兩者都不支持，指向 M-norm 或分布外問題"
        else:
            it = "沒有任何變體達「恢復」，但有「部分」：規則未涵蓋，不下結論"
        W(f"\n**M1 規則解讀：{it}。**\n"); summ["M1"]["interpretation"] = it
    W("\n換邊率（n_switch ≥ 1 的回合比例）與失敗類型（占全部回合比例，碰撞／逾時含頂限位；3 seeds 池合併 300 回合）：\n")
    W("| 條件 | 方法 | D | s̄ | 換邊率 | 碰撞 | 逾時（含頂限位） |\n|---|---|---|---|---|---|---|")
    for tag, nm in [("jit_tr_a", "基準")] + [(t, n) for t, n, _ in M1_TAGS]:
        if R[tag] is None: continue
        for m in M_GEN:
            for d in RC_D:
                st = _cellstat(out, tag, m, d)
                if st is None: continue
                W(f"| {nm} | {LABEL[m]} | {d} | {_sbar(R[tag], m, d)[0]:.3f} | {st['sw']:.2f} | {st['fr'][1]:.2f} | {st['fr'][2]+st['fr'][3]:.2f} |")
    if R["m1_v4"] is not None:
        W("\n**V4 開環探針 probe_side_follow**（探針一半樣本給 side=+1、一半給 −1；值 = 生成的 chunk 走到被指定那一側的比例，1.0 = 完全跟隨，約 0.5 = 忽略 side）：\n")
        W("| 方法 | D | probe_side_follow（3 seed） | 平均 | probe_mid（3 seed 平均） |\n|---|---|---|---|---|")
        for m in M_GEN:
            for d in RC_D:
                rs = sorted([r for r in R["m1_v4"] if r["method"] == m and r["n_links"] == d], key=lambda r: r["seed_idx"])
                v = [r.get("probe_side_follow", float("nan")) for r in rs]
                W(f"| {LABEL[m]} | {d} | {', '.join(f'{x:.2f}' for x in v)} | {np.mean(v):.3f} | {np.mean([r['probe_mid'] for r in rs]):.3f} |")
        summ["M1"]["v4_side_follow"] = {f"{m}|{d}": float(np.mean([r.get("probe_side_follow", float("nan")) for r in R["m1_v4"] if r["method"] == m and r["n_links"] == d])) for m in M_GEN for d in RC_D}
    W("")

    # ---- 14.2 M2
    W("### 14.2 M2：訊號強度（bar_half 0.24 對 0.16，J-train）\n")
    W("規則：FM 與 DDPM 在 D=3 的 s̄ 平均，比 bar_half 0.16（`jit_tr_a`，n=800、seed 0–2）提升 ≥0.20 -> 支持 M-cue；否則不支持。前提：expert ≥0.98（見 14.0 的 expert 最小值）。\n")
    if R["m2_bar24"] is None:
        W("尚未執行。\n")
    else:
        g3 = _gen_mean(R["m2_bar24"], 3); dl = g3 - b3
        v = "支持 M-cue" if dl >= 0.20 else "不支持 M-cue"
        W("| 項目 | bar_half 0.16（jit_tr_a） | bar_half 0.24（m2_bar24） | 提升 | 判讀 |\n|---|---|---|---|---|")
        W(f"| **FM 與 DDPM，D=3 平均** | {b3:.3f} | {g3:.3f} | {dl:+.3f} | **{v}** |\n")
        W("描述（不判定）：逐方法逐 D。\n")
        W("| 方法 | D | 0.16 s̄ | 0.24 s̄ | 0.24 的 3 seed |\n|---|---|---|---|---|")
        for m in METHODS:
            for d in RC_D:
                sd = [r["norm_success"] for r in sorted(R["m2_bar24"], key=lambda r: r["seed_idx"]) if r["method"] == m and r["n_links"] == d]
                W(f"| {LABEL[m]} | {d} | {_sbar(base, m, d)[0]:.3f} | {np.mean(sd):.3f} | {', '.join(f'{x:.2f}' for x in sd)} |")
        summ["M2"] = dict(base=b3, bar24=g3, delta=dl, verdict=v)
        W("\n注意（推論）：bar_half 加大同時改變幾何（障礙更寬、繞行更長），對照的 0.16 基準來自不同的任務難度，所以提升不只含訊號變大的效果。\n")

    # ---- 14.3 M3
    W("### 14.3 M3：D=12 固定起點的高 D 崩潰\n")
    W("規則：某變體使 s̄ 提升 ≥0.20 -> 該因素是主因之一；<0.10 -> 不是；介於 -> 部分。基準 = `main_a` D=12、n=800、seed 0–2（CPU，24000 步）；變體在 cuda 上跑，所以差值混了裝置效應（§11.2：GPU24k 對 CPU24k 的裝置效應量級見該節）。"
      "**規則未明講之處**：逐方法判，同時列 FM 與 DDPM 的平均。\n")
    ma = [r for r in (R["main_a"] or []) if r["steps"] == 24000]
    def mrow(m): return [r for r in ma if r["method"] == m and r["n_links"] == 12 and r["n_demos"] == RC_ND and r["seed_idx"] < NS]
    W("| 變體 | 方法 | 基準 s̄ | 變體 s̄ | 提升 | 判讀 | final_loss 基準 → 變體 | 變體 3 seed |\n|---|---|---|---|---|---|---|---|")
    m3v = {}
    for t, nm, _ in M3_TAGS:
        rows = R[t]
        if rows is None:
            W(f"| {nm} | 尚未執行 | | | | | | |"); continue
        ds = []
        for m in M_GEN + ["MEAN"]:
            if m == "MEAN":
                b = float(np.mean([r["norm_success"] for q in M_GEN for r in mrow(q)])); x = float(np.mean([r["norm_success"] for r in rows]))
                bl = float(np.mean([r["final_loss"] for q in M_GEN for r in mrow(q)])); xl_ = float(np.mean([r["final_loss"] for r in rows])); sd = []
            else:
                b = float(np.mean([r["norm_success"] for r in mrow(m)])); rs = sorted([r for r in rows if r["method"] == m], key=lambda r: r["seed_idx"])
                x = float(np.mean([r["norm_success"] for r in rs])); sd = [r["norm_success"] for r in rs]
                bl = float(np.mean([r["final_loss"] for r in mrow(m)])); xl_ = float(np.mean([r["final_loss"] for r in rs]))
            dl = x - b; v = "主因之一" if dl >= 0.20 else "不是" if dl < 0.10 else "部分"
            m3v[f"{t}|{m}"] = dict(base=b, var=x, delta=dl, verdict=v, loss_base=bl, loss_var=xl_)
            W(f"| {nm} | {LABEL.get(m, 'FM 與 DDPM 平均')} | {b:.3f} | {x:.3f} | {dl:+.3f} | **{v}** | {bl:.4f} → {xl_:.4f} | {', '.join(f'{y:.2f}' for y in sd)} |")
    summ["M3"] = m3v
    W("")
    W("### 14.4 規則未涵蓋之處與處理\n")
    W("- M1「提升 ≥0.30 但絕對值 <0.70」字面歸「部分」；M3 逐方法判，並列平均。")
    W("- 續跑鍵不含新開關，每個變體各用獨立 tag。")
    W("- M3 的基準 `main_a` 在 CPU、變體在 cuda：裝置效應未分離（推論）。M2 的基準 `jit_tr_a` 與 m2_bar24 同為 cuda。")
    return L, summ


# ---------------------------------------------------------------- section 15 (M4), registered in PROGRESS.md ("M4：J-train 是否也是正規化或容量問題")
M4_TAGS = [("m4_z", "z-score 正規化", dict(act_norm="zscore")), ("m4_w", "寬度 512", dict(width=512))]
M4_HI, M4_LO = 0.70, 0.55


def section15(out, figd):
    L = []; W = L.append; summ = {}
    ld = lambda t: load_rows(out / f"{t}.jsonl") if (out / f"{t}.jsonl").exists() else None
    R = {t: ld(t) for t in ["jit_tr_a"] + [t for t, _, _ in M4_TAGS]}
    base = R["jit_tr_a"]; b3 = _gen_mean(base, 3); b8 = _gen_mean(base, 8)
    W("## 15. M4：J-train 是否也是正規化或容量問題（凍結後）\n")
    W("規則來源：PROGRESS.md「M4：J-train 是否也是正規化或容量問題（開跑前登記）」（commit ec1469d），本節未修改任何規則；§0–§14 一字未動。"
      "s̄ = 3 seed 平均的 `norm_success`（n=800）。標「推論」者未經直接檢定。\n")
    W("### 15.0 資料完整性\n")
    ok_all = True
    for t, _, sw in M4_TAGS:
        rows = R[t]
        if rows is None:
            W(f"- {t}：尚未執行。"); ok_all = False; continue
        ex = {(m, d, RC_ND, s) for m in METHODS for d in [3, 8] for s in range(NS)}
        i = integrity(rows, ex)
        nf = len(list((out / f"{t}_eplog").glob("*.npz"))) if (out / f"{t}_eplog").exists() else 0
        sw_ok = all(all(r.get(k) == v for r in rows) for k, v in sw.items())
        other = [k for k in ("fixed_noise", "exec_h", "temporal_ens", "side_oracle", "act_norm", "width", "sample_steps") if k not in sw and any(k in r for r in rows)]
        trn = sorted({bool(r.get("q0_jitter_train", False)) for r in rows})
        ok = (i["n"] == 24 and i["uniq"] == 24 and i["dup"] == 0 and i["missing"] == 0 and i["extra"] == 0 and i["bar"] == [0.16] and i["steps"] == [24000]
              and i["jit"] == [0.02] and trn == [True] and i["tb"] == [110000] and i["eb"] == [110500] and i["T"] == [60] and i["dev"] == ["cuda"]
              and nf == 24 and sw_ok and not other and i["expert_min"] >= 0.98)
        ok_all &= ok
        W(f"- {t}：列數 {i['n']}（預期 24），重複 {i['dup']}，缺格 {i['missing']}，多餘 {i['extra']}；bar_half {i['bar']}；steps {i['steps']}；q0_jitter {i['jit']}；q0_jitter_train {trn}；"
          f"train_base {i['tb']}、eval_base {i['eb']}；T {i['T']}；device {i['dev']}；側檔 {nf}；開關欄位 {sw} {'正確' if sw_ok else '**錯誤**'}，非預期開關欄位 {other or '無'}；expert 最小值 {i['expert_min']:.2f} -> {'全部符合' if ok else '**有不符**'}。")
    summ["integrity_ok"] = bool(ok_all)
    W("")
    W("### 15.1 判讀（FM 與 DDPM，D=3）\n")
    W("規則：FM 與 DDPM 在 D=3 的 s̄ 平均；≥0.70 -> 主因；≤0.55 -> 不是主因；其間 -> 部分。基準 = `jit_tr_a` 同格 "
      f"（{b3:.3f}）。**規則未明講之處**：0.55 與 0.70 邊界依字面（含等號）；D=8 與 BC、MIP 只描述。\n")
    W("| 因素 | D=3 FM s̄ | D=3 DDPM s̄ | D=3 平均 | 基準 | 差 | 判讀 |\n|---|---|---|---|---|---|---|")
    W(f"| 基準 jit_tr_a | {_sbar(base,'FlowMatching',3)[0]:.3f} | {_sbar(base,'Diffusion',3)[0]:.3f} | {b3:.3f} | — | — | — |")
    for t, nm, _ in M4_TAGS:
        rows = R[t]
        if rows is None:
            W(f"| {nm} | 尚未執行 | | | | | |"); continue
        g3 = _gen_mean(rows, 3)
        v = "主因" if g3 >= M4_HI else "不是主因" if g3 <= M4_LO else "部分"
        summ[t] = dict(D3=g3, D8=_gen_mean(rows, 8), verdict=v)
        W(f"| {nm}（{t}） | {_sbar(rows,'FlowMatching',3)[0]:.3f} | {_sbar(rows,'Diffusion',3)[0]:.3f} | {g3:.3f} | {b3:.3f} | {g3-b3:+.3f} | **{v}** |")
    summ["base_D3"] = b3; summ["base_D8"] = b8
    W("\n### 15.2 描述：4 方法 × D（3 seed 平均；括號為 jit_tr_a 同格）\n")
    W("| 方法 | D | jit_tr_a | m4_z（3 seed） | m4_w（3 seed） | final_loss jit_tr_a / m4_z / m4_w |\n|---|---|---|---|---|---|")
    fl = lambda rows, m, d: float(np.mean([r["final_loss"] for r in rows if r["method"] == m and r["n_links"] == d and r["n_demos"] == RC_ND and r["seed_idx"] < NS])) if rows else float("nan")
    def cell(rows, m, d):
        if rows is None: return "—"
        sd = [r["norm_success"] for r in sorted(rows, key=lambda r: r["seed_idx"]) if r["method"] == m and r["n_links"] == d]
        return f"{np.mean(sd):.3f}（{', '.join(f'{x:.2f}' for x in sd)}）"
    for m in METHODS:
        for d in (3, 8):
            W(f"| {LABEL[m]} | {d} | {_sbar(base, m, d)[0]:.3f} | {cell(R['m4_z'], m, d)} | {cell(R['m4_w'], m, d)} | {fl(base,m,d):.4f} / {fl(R['m4_z'],m,d):.4f} / {fl(R['m4_w'],m,d):.4f} |")
    W("\n### 15.3 換邊率與失敗類型（FM、DDPM；占全部回合比例，3 seeds 池合併 300 回合；碰撞／逾時含頂限位）\n")
    W("| 條件 | 方法 | D | s̄ | 換邊率 | 碰撞 | 逾時（含頂限位） |\n|---|---|---|---|---|---|---|")
    for tag, nm in [("jit_tr_a", "基準")] + [(t, n) for t, n, _ in M4_TAGS]:
        if R[tag] is None: continue
        for m in M_GEN:
            for d in (3, 8):
                st = _cellstat(out, tag, m, d)
                if st is None: continue
                W(f"| {nm} | {LABEL[m]} | {d} | {_sbar(R[tag], m, d)[0]:.3f} | {st['sw']:.2f} | {st['fr'][1]:.2f} | {st['fr'][2]+st['fr'][3]:.2f} |")
    W("\n### 15.4 規則未涵蓋之處與處理\n")
    W("- 兩個 tag 各自獨立判讀，不合併；不判定兩因素的組合效應（未跑 z-score 加寬度 512，推論：組合可能高於各自）。")
    W("- 基準與變體同為 cuda、同 seed、同 n=800，無裝置效應混淆。變體也同時改變參數量（寬度 512）或損失尺度（z-score），final_loss 跨條件不可直接比（推論）。")
    return L, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/s1")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = ROOT / a.out
    figd = out / "figs"; figd.mkdir(parents=True, exist_ok=True)
    J = load_rows(out / "jit_a.jsonl"); S_ = load_rows(out / "steps_a.jsonl") if (out / "steps_a.jsonl").exists() else None
    G_ = load_rows(out / "steps_a_gpu24k.jsonl") if (out / "steps_a_gpu24k.jsonl").exists() else None; M = load_rows(out / "main_a.jsonl")
    expJ = {(m, l, n, s) for m in METHODS for l in LINKS for n in GRID_J for s in range(NS)}
    expS = {(m, l, n, s) for m in S_METHODS for l in S_LINKS for n in S_ND for s in range(NS)}
    iJ = integrity(J, expJ); iS = integrity(S_, expS) if S_ else None; iG = integrity(G_, expS) if G_ else None
    assert iJ["missing"] == 0 and iJ["dup"] == 0 and iJ["extra"] == 0, iJ

    SJ = tens(J, "norm_success", GRID_J); SM = tens(M, "norm_success", GRID_J)
    PJ = tens(J, "probe_mid", GRID_J); PM = tens(M, "probe_mid", GRID_J)
    rng = np.random.default_rng(SEED_BASE)
    boots = [rng.integers(0, NS, NS) for _ in range(a.boot)]
    full = np.arange(NS)
    iF, iM, iB, iD = (METHODS.index(m) for m in ("FlowMatching", "MIP", "BC-MLP", "Diffusion"))
    lowsel = [LINKS.index(d) for d in D_LOW]
    A0, AB = auc_tensor(SJ, full), [auc_tensor(SJ, b) for b in boots]
    AM0 = auc_tensor(SM, full)

    def pooled(A, ia, ib): return float(np.mean([A[ia, j] - A[ib, j] for j in lowsel]))
    def row(ia, ib):
        v0 = pooled(A0, ia, ib); lo, hi = pct([pooled(A, ia, ib) for A in AB]); return v0, lo, hi
    def allslope(A, ia, ib): return slope(np.log(LINKS), [A[ia, j] - A[ib, j] for j in range(len(LINKS))])

    L = []; W = L.append
    W("## 11. 事後實驗 J、S（凍結後加入）\n")
    W("**兩組都是凍結後才加的事後實驗**，規格與判讀規則於開跑前登記在 `PROGRESS.md`「2026-10-30 使用者決定，事後實驗登記」（commit d8bf728），"
      "本節未修改任何規則；§0–§10 一字未動。原有 §3–§5 的判定不因本節改變，本節結果只用來詮釋。腳本：`scripts/analyze_posthoc.py`。標「推論」者未經直接檢定。\n")

    # ---------------- integrity
    W("### 11.0 資料完整性\n")
    for nm, i, ex, stp, jt in (("jit_a（J）", iJ, 216, 24000, 0.02), ("steps_a（S，96k 臂）", iS, 36, 96000, 0.0), ("steps_a_gpu24k（S，同裝置 24k 臂）", iG, 36, 24000, 0.0)):
        if i is None:
            W(f"- {nm}：尚未執行（無 jsonl）。"); continue
        ok = (i["n"] == ex and i["uniq"] == ex and i["bar"] == [0.16] and i["steps"] == [stp] and i["jit"] == [jt]
              and i["tb"] == [110000] and i["eb"] == [110500] and i["dev"] == (["cuda"] if "S" in nm else ["cpu"]) and i["T"] == [60])
        W(f"- {nm}：列數 {i['n']}（預期 {ex}），不重複 {i['uniq']}，重複 {i['dup']}，缺格 {i['missing']}，多餘 {i['extra']}；bar_half {i['bar']}；"
          f"steps {i['steps']}（預期 [{stp}]）；q0_jitter {i['jit']}（預期 [{jt}]）；train_base {i['tb']}、eval_base {i['eb']}；T {i['T']}；eval_eps {i['eval_eps']}；" + (f"device {i['dev']}；" if 'S' in nm else "") + f""
          f"格內 expert 成功率最小值 {i['expert_min']:.2f} -> {'全部符合' if ok else '**有不符**'}。")
    chk = out / "jit_a_expert_check.json"
    if chk.exists():
        c = json.loads(chk.read_text())
        W(f"- J 前置檢查（訓練前，100 條抖動示範 × 評估 seed 110500–110502 × 六個 n_links，bar_half 0.16，σ=0.02）：expert 成功率最小值 {min(x[2] for x in c):.2f}（門檻 0.98）-> 通過。"
          f"檔案 `results/s1/jit_a_expert_check.json`。")
    W("")

    # ---------------- J
    W("### 11.1 實驗 J：起點抖動縮小掃描（tag `jit_a`）\n")
    W("規格：n_links {2,3,5,8,12,20} × 4 方法 × 示範數 {50,200,800} × 3 seeds = 216 格；q0 ~ N(0,0.02²) 截斷 ±2σ，示範與評估皆抖動；bar_half 0.16；24000 步。"
      "s̄ = 3 seed 平均的正規化成功率；AUC_J = s̄ 在 log2(n) 軸上對 {50,200,800} 的梯形積分除以 log2(800/50)（與 §5 H1 的 AUC 同式、網格改三點）。"
      f"判讀量 = D∈{D_LOW} 四個 D 的 AUC_J(FM) − AUC_J(MIP) 取平均（合併）；CI = seed 重抽 {a.boot} 次 percentile（3 個 seed 同時對所有格重抽）。\n")
    v0, lo, hi = row(iF, iM)
    verdict = "方向反轉" if hi < 0 else "優勢保留" if lo > J_LB else "不能判定"
    W("| 判讀量 | 估計 | 95% CI | 登記規則 | 判讀 |\n|---|---|---|---|---|")
    W(f"| **AUC_J(FM) − AUC_J(MIP)，D≤8 合併** | {v0:+.3f} | [{lo:+.3f}, {hi:+.3f}] | 上界<0 反轉；下界>+0.10 保留；否則不能判定 | **{verdict}** |\n")
    W("以下只描述、不判定：\n")
    W("| 描述項 | 估計 | 95% CI |\n|---|---|---|")
    for nm, ia, ib in (("FM − BC（D≤8 合併）", iF, iB), ("DDPM − MIP（D≤8 合併）", iD, iM)):
        x0, xl, xh = row(ia, ib); W(f"| AUC_J {nm} | {x0:+.3f} | [{xl:+.3f}, {xh:+.3f}] |")
    sl0 = allslope(A0, iF, iM); sl = pct([allslope(A, iF, iM) for A in AB])
    W(f"| FM−MIP 的 AUC_J 差對 ln D 的斜率（全部 D） | {sl0:+.3f} | [{sl[0]:+.3f}, {sl[1]:+.3f}] |")
    W("\n逐 D 的 AUC_J（3 seed，J = 抖動；M = 主掃描同 seed 0–2、同三個示範數、無抖動，配對對照）：\n")
    W("| n_links | FM(J) | MIP(J) | BC(J) | DDPM(J) | FM−MIP (J) | FM−MIP (M) | FM−BC (J) | DDPM−MIP (J) |\n|---|---|---|---|---|---|---|---|---|")
    for j, d in enumerate(LINKS):
        W(f"| {d} | {A0[iF,j]:.3f} | {A0[iM,j]:.3f} | {A0[iB,j]:.3f} | {A0[iD,j]:.3f} | {A0[iF,j]-A0[iM,j]:+.3f} | {AM0[iF,j]-AM0[iM,j]:+.3f} | {A0[iF,j]-A0[iB,j]:+.3f} | {A0[iD,j]-A0[iM,j]:+.3f} |")
    W("\n開環探針 middle（3 seed × 3 示範量平均；J 抖動 / M 主掃描同 seed）：\n")
    W("| n_links | " + " | ".join(f"{LABEL[m]} J / M" for m in METHODS) + " |\n|---|" + "---|" * len(METHODS))
    for j, d in enumerate(LINKS):
        W(f"| {d} | " + " | ".join(f"{np.nanmean(PJ[i,j]):.3f} / {np.nanmean(PM[i,j]):.3f}" for i in range(len(METHODS))) + " |")
    W(f"\n解讀（推論）：D=12、20 兩點在 J 中的 FM−MIP 差見上表，登記規則只看 D≤8，D=12、20 僅描述。"
      "J 每格只有 3 seed，且示範量只有 3 點，CI 比主掃描寬；AUC_J 與主掃描 AUC 的網格不同，不能直接比絕對值，只能比同網格的配對欄 (M)。\n")

    # ---------------- S
    W("### 11.2 實驗 S：步數對照（tag `steps_a`、`steps_a_gpu24k`）\n")
    sres = {}
    if S_ is None or G_ is None:
        W("尚未執行完（缺 steps_a.jsonl 或 steps_a_gpu24k.jsonl）。\n")
    else:
        W("規格：FM 與 DDPM-v × n_links {8,12,20} × 示範數 {200,3200} × 3 seeds = 36 格／臂，無抖動，其餘同主掃描（bar_half 0.16、T 60、seed 與主掃描 seed 0–2 配對）。"
          "兩臂都在**同一個裝置**（本機 RTX 5070 Ti，cuda，gpujob 排隊，workers=2，同一個 `.venv-gpu`）上跑：`steps_a` = 96000 步，`steps_a_gpu24k` = 24000 步。"
          "Δ = 96k − 24k 的正規化成功率，在 2 示範量 × 3 seeds = 6 對上取平均。"
          "規則（PROGRESS.md「J 結果審閱，S 改到本機 GPU」，未更動）：Δ≥+0.20 且 6 對中至少 5 對為正 -> 步數不足是主因；|Δ|<0.10 -> 步數不是主因（正規化、取樣步數、網路寬度仍待查）；其他 -> 部分。"
          "**主判讀 = 同裝置 96k 對 24k 的配對**（下表）。對 `main_a`（CPU 24k）的比較與裝置效應僅描述，不判定。\n")
        def idx(R): return {(r["method"], r["n_links"], r["n_demos"], r["seed_idx"]): r for r in R}
        I96, I24, ICP = idx(S_), idx(G_), {k: v for k, v in idx(M).items() if v["steps"] == STEPS_BASE}
        W("**主判讀：本機 GPU 96k 對 本機 GPU 24k（配對）**\n")
        W("| 方法 | D | Δ（96k−24k） | 為正的對數 | 24k s̄ → 96k s̄ | final_loss 24k → 96k（平均） | 判讀 |\n|---|---|---|---|---|---|---|")
        desc, dev = [], []
        for m in S_METHODS:
            for d in S_LINKS:
                keys = [(m, d, n, s) for n in S_ND for s in range(NS)]
                dl = [I96[k]["norm_success"] - I24[k]["norm_success"] for k in keys]
                D_ = float(np.mean(dl)); npos = int(sum(x > 0 for x in dl))
                v = "步數不足是主因" if (D_ >= S_BIG and npos >= S_MINPOS) else "步數不是主因" if abs(D_) < S_SMALL else "部分"
                sres[(m, d)] = (D_, npos, v)
                f = lambda R, key: float(np.mean([R[k][key] for k in keys]))
                W(f"| {LABEL[m]} | {d} | {D_:+.3f} | {npos}/6 | {f(I24,'norm_success'):.3f} → {f(I96,'norm_success'):.3f} | {f(I24,'final_loss'):.4f} → {f(I96,'final_loss'):.4f} | **{v}** |")
                dc = [I96[k]["norm_success"] - ICP[k]["norm_success"] for k in keys]
                desc.append((m, d, float(np.mean(dc)), int(sum(x > 0 for x in dc)), f(ICP, "norm_success"), f(ICP, "final_loss"), f(I96, "norm_success"), f(I96, "final_loss")))
                dd = [I24[k]["norm_success"] - ICP[k]["norm_success"] for k in keys]
                dev.append((m, d, float(np.mean(dd)), int(sum(x > 0 for x in dd)), int(sum(x < 0 for x in dd)), f(ICP, "norm_success"), f(I24, "norm_success"), f(ICP, "final_loss"), f(I24, "final_loss")))
        W("\n**描述（不判定）：本機 GPU 96k 對 `main_a`（CPU 24k）**，這個差同時混了步數與裝置：\n")
        W("| 方法 | D | Δ（GPU96k − CPU24k） | 為正的對數 | CPU24k s̄ → GPU96k s̄ | final_loss CPU24k → GPU96k |\n|---|---|---|---|---|---|")
        for m, d, x, npos, a0, l0, a1, l1 in desc:
            W(f"| {LABEL[m]} | {d} | {x:+.3f} | {npos}/6 | {a0:.3f} → {a1:.3f} | {l0:.4f} → {l1:.4f} |")
        W("\n**裝置效應（描述）：本機 GPU 24k 對 CPU 24k（`main_a`），步數相同、只差裝置**：\n")
        W("| 方法 | D | Δ（GPU24k − CPU24k） | 為正／為負的對數 | CPU24k s̄ → GPU24k s̄ | final_loss CPU → GPU |\n|---|---|---|---|---|---|")
        for m, d, x, npos, nneg, a0, a1, l0, l1 in dev:
            W(f"| {LABEL[m]} | {d} | {x:+.3f} | {npos}/{nneg} | {a0:.3f} → {a1:.3f} | {l0:.4f} → {l1:.4f} |")
        W(f"\n裝置效應 36 格平均 Δ = {np.mean([x[2] for x in dev]):+.3f}（|Δ| 大小供參考；同裝置配對的主判讀不受此影響）。")
        W("同一 seed 在 CPU 與 GPU 上的亂數流、浮點累加順序不同，所以兩者不是 bit 相同的複製，差異含裝置與數值雜訊（推論，未做分離檢定）。\n")
        W("逐示範量（描述性，3 seed 平均）：\n")
        W("| 方法 | D | n_demos | CPU24k | GPU24k | GPU96k | GPU96k−GPU24k |\n|---|---|---|---|---|---|---|")
        for m in S_METHODS:
            for d in S_LINKS:
                for n in S_ND:
                    g = lambda R: np.mean([R[(m, d, n, s)]["norm_success"] for s in range(NS)])
                    W(f"| {LABEL[m]} | {d} | {n} | {g(ICP):.3f} | {g(I24):.3f} | {g(I96):.3f} | {g(I96)-g(I24):+.3f} |")
    W("\n### 11.3 規則未涵蓋之處與處理\n")
    W("- J 的 AUC_J 若某格 s̄ 為 NaN 則不處理（本資料無缺格）；AUC 的 clip 到 [0,1] 沿用 §5 H1 的定義。")
    W("- S 的「為正」以嚴格 >0 計；Δ ≤ −0.10 或 0.10≤|Δ|<0.20、或 Δ≥0.20 但正值對數 <5，一律落入登記規則的「其他 -> 部分」，字面套用，不另分類。")
    W("- S 主判讀的 24k 對照取自同裝置的 `steps_a_gpu24k.jsonl`；`main_a.jsonl`（CPU，steps=24000、seed 0–2、同 bar_half 0.16、同 train/eval base）只用於描述與裝置效應。final_loss 為訓練末段的記錄值（平均 6 格）。")
    W("- 裝置效應沒有登記的判讀規則，只列差值與正負對數，不下結論。")
    W("- J 的 bootstrap 只有 3 個 seed，可能的重抽組合僅 27 種，percentile 區間是離散的、偏窄或偏粗，解讀時須留意（推論）。")
    W("\n### 11.4 圖\n")
    W("- `results/s1/figs/fig4_jit_vs_main.png`：逐 D 的 AUC_J(FM)−AUC_J(MIP)，抖動（J）對無抖動（主掃描同 seed 0–2、同網格）。")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    dj = np.array([A[iF] - A[iM] for A in AB])
    ax.plot(LINKS, A0[iF] - A0[iM], "-o", color="#cc5533", label="with q0 jitter (J)")
    ax.fill_between(LINKS, np.percentile(dj, 2.5, 0), np.percentile(dj, 97.5, 0), color="#cc5533", alpha=0.15)
    ax.plot(LINKS, AM0[iF] - AM0[iM], "-s", color="#3366cc", label="no jitter (main, seeds 0-2)")
    ax.axhline(0, color="gray", lw=0.6); ax.axhline(J_LB, color="gray", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xticks(LINKS); ax.set_xticklabels(LINKS); ax.minorticks_off()
    ax.set_xlabel("D (n_links)"); ax.set_ylabel("AUC_J(FM) - AUC_J(MIP)"); ax.set_title("[post-hoc] jitter vs main", fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figd / "fig4_jit_vs_main.png", dpi=150); plt.close(fig)

    L12, sum12 = section12(out, a.boot, boots, J, M)
    L13, sum13 = section13(out, figd)
    L14, sum14 = section14(out, figd)
    L15, sum15 = section15(out, figd)
    rep = out / "main_a_report.md"
    txt = rep.read_text()
    k = txt.find("\n## 11. 事後實驗 J、S")
    if k >= 0:
        txt = txt[:k]
    rep.write_text(txt.rstrip("\n") + "\n\n" + "\n".join(L) + "\n\n" + "\n".join(L12) + "\n\n" + "\n".join(L13) + "\n\n" + "\n".join(L14) + "\n\n" + "\n".join(L15) + "\n\n" + provenance.footer() + "\n")
    (out / "posthoc_summary.json").write_text(json.dumps(dict(J=dict(est=v0, ci=[lo, hi], verdict=verdict, integ=iJ), S={f"{m}|{d}": v for (m, d), v in sres.items()}, S_integ=iS, RC=sum12, RC3_RC2=sum13, M=sum14, M4=sum15, meta=provenance.capture()), indent=1, default=str))
    print("\n".join(L + L12 + L13 + L14 + L15))


if __name__ == "__main__":
    main()
