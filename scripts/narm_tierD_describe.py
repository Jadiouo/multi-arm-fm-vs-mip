"""narm tier D analysis (docs/narm/tierD_addendum_7.md): the pre-written rules of D1-D3, applied mechanically.

ADDITIONAL EXPERIMENTS, DESIGNED AFTER PAPER v11.2, THE EXTERNAL REVIEW OF v11 AND THE TIER C READOUTS HAD BEEN READ.  Not registered analyses; they do not change
the registered B1 (cannot be judged) or C3, nor any number of R1-R51.  Each rule returns exactly one of "consistent with" / "inconsistent with" /
"these data cannot tell", a statement about the hypothesis written in the addendum, never about a cause.  Intervals are 95% t intervals over per-seed values.

  python scripts/narm_tierD_describe.py --exp d1|d2|d3|all [--results results/narm] [--out-dir results/narm/tierD_describe]

Per experiment: <out-dir>/tierD_<exp>.md and .json (provenance, sha256 of every input, every number).  Integrity first: any failure (missing or extra cell, a row
that does not pair with / reproduce its published row, dirty or foreign provenance, failed two-pass self check, non-finite value, impossible counts) writes ONLY the
failure list and exits 1; old outputs of that experiment are deleted first.  Reads result rows only (not the per-episode arrays, not the checkpoints).
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_narm import clip01                                                                 # noqa: E402
from narm_tierC_describe import CANT, CONS, INCONS, RULE_LINE, RUNNER_SHA, TORCH_REQ, ci, finite, read_jsonl, sha256      # noqa: E402
import narm_tierD_run as td                                                                     # noqa: E402

# ---- constants fixed in the addendum ----
D1_GAP_MIN = 0.05                        # published C1 minus published C0 centralized level (seeds 0-5) must be at least this
D1_DESIGN_BAND = 0.05                    # per-arm C1 minus per-arm C0 (same data distribution by construction): interval must lie inside +-0.05
D1_RHO_CONS, D1_RHO_INCONS = 0.25, 0.75  # rho = (per-arm - centralized C0) / gap: upper <= 0.25 consistent with H1, lower >= 0.75 inconsistent
D2_CONS, D2_INCONS = 0.50, 0.10          # share of failed episodes with arms on opposite sides: lower >= 0.50 (and above the share of the others) / upper <= 0.10
D2_MIN_EPISODES = 20                     # per seed (both n pooled): failed episodes needed for a share; succeeded episodes needed for the comparison
D3_CONS, D3_INCONS = 0.25, 0.10          # rise of the all-arms-same-side share from pass 1 to pass 2: lower >= 0.25 / upper <= 0.10
D3_GROW_CONS, D3_GROW_INCONS = 0.10, 0.05      # that rise at N = 8 minus at N = 2: lower > 0.10 / upper < 0.05
D3_NS_ARMS = (2, 4, 8)

STATEMENT = ("> 追加實驗（additional experiments）：D1–D3 是看過論文 v11.2、外部審查 v11 與 tier C 的判讀之後才設計的，規則在任何新結果出現前寫定並 commit；"
             "不是登記分析，不產生類別，不改變 `docs/ANALYSIS_PLAN_narm.md` 已登記的 B1、C3，也不改變 R1–R51 的任何數字。"
             "規則行只會回傳 consistent with／inconsistent with／these data cannot tell，是對附錄所寫假說的陳述。區間是 95% t 區間（逐 seed 值）。")


# ====================================================================== rules (pure functions; the tests call them directly)
def d1_rule(per_c0, per_c1, cen_c0, cen_c1):
    """per seed (6): per-arm MIP level trained on C0 / C1, published centralized MIP level C0 / C1 (all: mean over the 4 configs x 2 n of clip01 norm_success)."""
    a0, a1, c0, c1 = (np.asarray(x, float) for x in (per_c0, per_c1, cen_c0, cen_c1))
    D = (a0 + a1) / 2.0
    gap, design = ci(c1 - c0), ci(a1 - a0)
    gate_gap = bool(gap["mean"] >= D1_GAP_MIN)
    gate_design = bool(design["lo"] >= -D1_DESIGN_BAND and design["hi"] <= D1_DESIGN_BAND)
    above = ci(D - c0)
    rho = dict(mean=above["mean"] / gap["mean"], lo=above["lo"] / gap["mean"], hi=above["hi"] / gap["mean"]) if gate_gap else None
    ph = CANT
    if gate_gap and gate_design:
        ph = CONS if rho["hi"] <= D1_RHO_CONS else INCONS if rho["lo"] >= D1_RHO_INCONS else CANT
    return dict(gap=gap, design=design, gate_gap=gate_gap, gate_design=gate_design, per_arm_minus_c0=above, c1_minus_per_arm=ci(c1 - D), rho=rho,
                levels=dict(per_arm=float(D.mean()), per_arm_c0=float(a0.mean()), per_arm_c1=float(a1.mean()), cen_c0=float(c0.mean()), cen_c1=float(c1.mean())), phrase=ph)


def d2_rule(failed_split, success_split, n_failed, n_success, expert_splits):
    """per seed (C1, both n pooled): counts.  expert_splits = number of expert episodes of the evaluation tasks classed as split (must be 0)."""
    fs, ss, nf, ns = (np.asarray(x, float) for x in (failed_split, success_split, n_failed, n_success))
    gate_failed = bool((nf >= D2_MIN_EPISODES).all())
    gate_expert = bool(expert_splits == 0)
    out = dict(gate_failed=gate_failed, gate_expert=gate_expert, min_failed=float(nf.min()), min_success=float(ns.min()), f_failed=None, f_success=None, diff=None, phrase=CANT)
    if not gate_failed:
        return out
    f = fs / nf
    out["f_failed"] = ci(f)
    if (ns >= D2_MIN_EPISODES).all():
        g = ss / ns
        out["f_success"], out["diff"] = ci(g), ci(f - g)
    if gate_expert:
        if out["f_failed"]["hi"] <= D2_INCONS:
            out["phrase"] = INCONS
        elif out["f_failed"]["lo"] >= D2_CONS and out["diff"] is not None and out["diff"]["lo"] > 0:
            out["phrase"] = CONS
    return out


def d3_rule(rise_by_n):
    """rise_by_n: {N: per-seed values of all_same(pass 2) - all_same(pass 1), C1, mean over the two configs of that N and n in {200, 800}} for N = 2, 4, 8."""
    out = dict(per_n={}, growth=None)
    for N in D3_NS_ARMS:
        c = ci(rise_by_n[N])
        out["per_n"][N] = dict(rise=c, phrase=CONS if c["lo"] >= D3_CONS else INCONS if c["hi"] <= D3_INCONS else CANT)
    ph = {v["phrase"] for v in out["per_n"].values()}
    out["phrase"] = ph.pop() if len(ph) == 1 else CANT
    g = ci(np.asarray(rise_by_n[8], float) - np.asarray(rise_by_n[2], float))
    out["growth"] = dict(diff=g, phrase=CONS if g["lo"] > D3_GROW_CONS else INCONS if g["hi"] < D3_GROW_INCONS else CANT)
    return out


# ====================================================================== integrity
def where(r):
    return f"{r.get('exp')} {r.get('coupling')} {r.get('model')} N={r.get('n_arms')} k={r.get('n_links')} n={r.get('n_demos')} s={r.get('seed_idx')}"


def cell_problems(rows, exp):
    P = []
    seen = set()
    for r in rows:
        k = td.cell_key(r)
        if k in seen:
            P.append(f"{exp}: duplicated cell {k}")
        seen.add(k)
    plan = set(td.plan(exp))
    P += [f"{exp}: missing cell {c}" for c in sorted(plan - seen)] + [f"{exp}: unexpected cell {c}" for c in sorted(seen - plan)]
    return P


def row_problems(r):
    P, w = [], where(r)
    if r.get("smoke") is not False:
        P.append(f"{w}: smoke row")
    sc = r.get("script", {})
    if sc.get("git_dirty") is not False or not sc.get("git_sha"):
        P.append(f"{w}: the script was not run from a clean committed tree")
    if not str(r.get("runner_git_sha", "")).startswith(RUNNER_SHA) or r.get("runner_git_dirty") is not False or r.get("runner_torch") != TORCH_REQ:
        P.append(f"{w}: runner provenance")
    if r.get("eval_eps") != 300:
        P.append(f"{w}: eval_eps is not 300")
    for f in ("norm_success", "s_arm", "collision", "timeout", "final_loss", "expert_success"):
        if not finite(r.get(f)):
            P.append(f"{w}: {f} is not finite")
    if all(finite(r.get(f)) for f in ("s_arm", "collision", "timeout")) and abs(r["s_arm"] + r["collision"] + r["timeout"] - 1) > 1e-9:
        P.append(f"{w}: success + collision + timeout != 1")
    if r.get("model") in ("D1", "MIP"):
        d = r.get("selfcheck_y8_maxdiff")
        if not (finite(d) and d <= td.SELFCHECK_TOL):
            P.append(f"{w}: two-pass self check")
        t = r.get("t0", {})
        if t.get("n_episodes") != 300 or not all(finite(t.get(f)) and 0 <= t[f] <= 1 for f in ("all_same_1", "all_same_2", "committed_1", "committed_2")):
            P.append(f"{w}: t0 quantities")
    s = r.get("split", {})
    if not (s.get("n_episodes") == 300 and s.get("n_failed", -1) + s.get("n_success", -1) == 300 and 0 <= s.get("n_failed_split", -1) <= s["n_failed"]
            and 0 <= s.get("n_success_split", -1) <= s["n_success"]):
        P.append(f"{w}: split counts")
    if r.get("model") == "D1":
        if not (isinstance(r.get("pair"), dict) and r["pair"].get("ok") is True):
            P.append(f"{w}: the demos / eval tasks are not those of the published centralized row")
    elif not (isinstance(r.get("verify"), dict) and r["verify"].get("ok") is True and r.get("intercept_s_arm_equals_row") is True):
        P.append(f"{w}: the retrained model does not reproduce its published row")
    return P


def load(res, exp):
    p = Path(res) / "tierD" / f"{exp}.jsonl"
    if not p.is_file():
        return [], [], [f"missing file results/narm/tierD/{exp}.jsonl"]
    rows = read_jsonl(p)
    P = cell_problems(rows, exp)
    for r in rows:
        P += row_problems(r)
    return rows, [p], P


def inputs_of(res, files):
    return [dict(path=str(f.relative_to(res)), sha256=sha256(f)) for f in files]


# ====================================================================== builds
def build_d1(res, published):
    rows, files, P = load(res, "d1")
    need = [(c, "MIP", N, k, n, s) for c in ("C0", "C1") for N, k in td.D1_CONFIGS for n in td.D1_NS for s in td.D1_SEEDS]
    P += [f"d1: no published centralized row {k}" for k in need if k not in published]
    out = dict(failures=P, inputs=inputs_of(res, files))
    if P:
        return out
    for r in rows:
        p = published[(r["coupling"], "MIP", r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])]
        if r["demo_sha"] != p["demo_sha"]:
            P.append(f"{where(r)}: demo_sha differs from the published centralized row")
    if P:
        return out
    pub_files = sorted({p for g in ("main/*.jsonl", "c1/*.jsonl") for p in (Path(res)).glob(g)})
    out["inputs"] = inputs_of(res, files + pub_files)
    val = {td.cell_key(r): float(clip01(r["norm_success"])) for r in rows}
    cells = [(N, k, n) for N, k in td.D1_CONFIGS for n in td.D1_NS]

    def arm(c, s):
        return float(np.mean([val[(c, "D1", N, k, n, s)] for N, k, n in cells]))

    def cen(c, s):
        return float(np.mean([float(clip01(published[(c, "MIP", N, k, n, s)]["norm_success"])) for N, k, n in cells]))
    out["rule"] = d1_rule(*[[arm(c, s) for s in td.D1_SEEDS] for c in ("C0", "C1")], *[[cen(c, s) for s in td.D1_SEEDS] for c in ("C0", "C1")])
    by = {}
    for r in rows:
        by.setdefault((r["coupling"], r["n_arms"], r["n_links"], r["n_demos"]), []).append(r)
    out["table"] = []
    for (c, N, k, n), rs in sorted(by.items()):
        pub = [published[(c, "MIP", N, k, n, r["seed_idx"])] for r in rs]
        out["table"].append(dict(coupling=c, config=[N, k], n=n, per_arm=float(np.mean([float(clip01(r["norm_success"])) for r in rs])),
                                 centralized=float(np.mean([float(clip01(p["norm_success"])) for p in pub])),
                                 per_arm_collision=float(np.mean([r["collision"] for r in rs])), per_arm_timeout=float(np.mean([r["timeout"] for r in rs])),
                                 centralized_collision=float(np.mean([p["collision"] for p in pub])), centralized_timeout=float(np.mean([p["timeout"] for p in pub])),
                                 all_same_1=float(np.mean([r["t0"]["all_same_1"] for r in rs])), all_same_2=float(np.mean([r["t0"]["all_same_2"] for r in rs])),
                                 committed_1=float(np.mean([r["t0"]["committed_1"] for r in rs])), committed_2=float(np.mean([r["t0"]["committed_2"] for r in rs])),
                                 split_share=float(np.mean([(r["split"]["n_failed_split"] + r["split"]["n_success_split"]) / 300 for r in rs]))))
    return out


def build_d2(res):
    rows, files, P = load(res, "d2")
    out = dict(failures=P, inputs=inputs_of(res, files))
    if not P:
        for r in rows:
            e = r.get("expert_split", {})
            if e.get("n_episodes") != 300 or not isinstance(e.get("n_split"), int):
                P.append(f"{where(r)}: expert split counts")
    if P:
        return out
    tot = {f: [sum(r["split"][f] for r in rows if r["coupling"] == "C1" and r["seed_idx"] == s) for s in td.D2_SEEDS["C1"]]
           for f in ("n_failed_split", "n_success_split", "n_failed", "n_success")}
    expert = sum(r["expert_split"]["n_split"] for r in rows if r["coupling"] == "C1")
    out["rule"] = d2_rule(tot["n_failed_split"], tot["n_success_split"], tot["n_failed"], tot["n_success"], expert)
    out["table"] = []
    for c in ("C1", "C0"):
        for n in td.D2_NS:
            rs = [r for r in rows if r["coupling"] == c and r["n_demos"] == n]
            S = {k_: int(sum(r["split"][k_] for r in rs)) for k_ in rs[0]["split"] if k_ != "first_split_step_hist"}
            S["first_split_step_hist"] = [int(sum(r["split"]["first_split_step_hist"][j] for r in rs)) for j in range(len(td.REPLAN_STEPS))]
            out["table"].append(dict(coupling=c, n=n, seeds=len(rs), collision=float(np.mean([r["collision"] for r in rs])),
                                     timeout=float(np.mean([r["timeout"] for r in rs])), counts=S,
                                     expert_split=int(sum(r["expert_split"]["n_split"] for r in rs))))
    return out


def build_d3(res):
    rows, files, P = load(res, "d3")
    out = dict(failures=P, inputs=inputs_of(res, files))
    if P:
        return out
    val = {td.cell_key(r): r["t0"] for r in rows}

    def rise(c, N, s):
        return float(np.mean([val[(c, "MIP", N, k, n, s)]["all_same_2"] - val[(c, "MIP", N, k, n, s)]["all_same_1"]
                              for N_, k in td.D3_CONFIGS if N_ == N for n in td.D3_NS]))
    out["rule"] = d3_rule({N: [rise("C1", N, s) for s in td.D3_SEEDS] for N in D3_NS_ARMS})
    out["rise_c0"] = {N: ci([rise("C0", N, s) for s in td.D3_SEEDS]) for N in D3_NS_ARMS}
    fields = ("all_same_1", "all_same_2", "committed_1", "committed_2", "abs_shift", "signed_push", "alignment")
    out["table"] = []
    for c in ("C1", "C0"):
        for N, k in td.D3_CONFIGS:
            for n in td.D3_NS:
                t = [val[(c, "MIP", N, k, n, s)] for s in td.D3_SEEDS]
                out["table"].append(dict(coupling=c, config=[N, k], n=n, **{f: float(np.mean([x[f] for x in t if x[f] is not None])) if any(x[f] is not None for x in t)
                                                                            else None for f in fields}))
    return out


# ====================================================================== rendering
def fmt(x, d=4):
    return "NA" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def fci(c, d=4):
    return "NA" if c is None else f"{fmt(c['mean'], d)} [{fmt(c['lo'], d)}, {fmt(c['hi'], d)}]"


def rule_line(phrase, what):
    return f"{RULE_LINE}{phrase}（{what}）。"


def render_d1(o):
    r = o["rule"]
    L = ["# narm tier D：D1 只看自己觀測的 MIP（追加實驗）", "", STATEMENT, "",
         "量：逐 seed（0–5）對 4 配置 × n∈{200,800} 平均的逐臂正規化成功率（截到 [0,1]）。", "",
         f"- 集中式 C0（已發布）{fmt(r['levels']['cen_c0'])}；集中式 C1（已發布）{fmt(r['levels']['cen_c1'])}；差 {fci(r['gap'])}。",
         f"- 逐臂 MIP：C0 示範 {fmt(r['levels']['per_arm_c0'])}、C1 示範 {fmt(r['levels']['per_arm_c1'])}、平均 {fmt(r['levels']['per_arm'])}。",
         f"- 設計閘門（逐臂 C1 減逐臂 C0，兩者資料分布相同）{fci(r['design'])}，帶寬 ±{D1_DESIGN_BAND}：{'過' if r['gate_design'] else '未過'}。",
         f"- 逐臂減集中式 C0：{fci(r['per_arm_minus_c0'])}；集中式 C1 減逐臂：{fci(r['c1_minus_per_arm'])}。",
         f"- 份額 rho＝（逐臂 − 集中式 C0）÷ 差：{fci(r['rho'])}。", "",
         rule_line(r["phrase"], "H1：同側的水準要網路看得到其他臂才出現"), "",
         "## 逐格（只報告）", "",
         "| 示範 | 配置 | n | 逐臂 | 集中式 | 撞桿（逐臂／集中） | 逾時（逐臂／集中） | 全臂同邊 a1／a2 | 有邊 a1／a2 | 重新規劃時分邊的 episode 比例 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t in o["table"]:
        L.append(f"| {t['coupling']} | {t['config'][0]}x{t['config'][1]} | {t['n']} | {fmt(t['per_arm'])} | {fmt(t['centralized'])} | "
                 f"{fmt(t['per_arm_collision'], 3)}／{fmt(t['centralized_collision'], 3)} | {fmt(t['per_arm_timeout'], 3)}／{fmt(t['centralized_timeout'], 3)} | "
                 f"{fmt(t['all_same_1'], 3)}／{fmt(t['all_same_2'], 3)} | {fmt(t['committed_1'], 3)}／{fmt(t['committed_2'], 3)} | {fmt(t['split_share'], 3)} |")
    return "\n".join(L) + "\n"


def render_d2(o):
    r = o["rule"]
    L = ["# narm tier D：D2 (8,4) 同側 FM 的失敗 episode 有沒有分邊（追加實驗）", "", STATEMENT, "",
         f"閘門：每個 seed 失敗 episode ≥ {D2_MIN_EPISODES}（最少 {fmt(r['min_failed'], 0)}）：{'過' if r['gate_failed'] else '未過'}；專家在同一批任務上被判分邊 0 個：{'過' if r['gate_expert'] else '未過'}。", "",
         f"- 失敗 episode 中分邊的比例（C1，逐 seed，兩個 n 合併）：{fci(r['f_failed'])}。",
         f"- 全部成功 episode 中分邊的比例：{fci(r['f_success'])}；失敗減成功：{fci(r['diff'])}。", "",
         rule_line(r["phrase"], "H2：失敗的 episode 在重新規劃時各臂分在兩邊"), "",
         "## 計數（所有 seed 合計；C0 只作描述）", "",
         "| 示範 | n | seed 數 | 撞桿 | 逾時 | 失敗／分邊 | 成功／分邊 | 任一重規劃分邊（失敗／成功） | 逾時臂 | 其中有邊／少數邊 | 桿前中段／桿前外側／已過桿 | 不動 | 首次分邊的步（8…56） |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in o["table"]:
        c = t["counts"]
        L.append(f"| {t['coupling']} | {t['n']} | {t['seeds']} | {fmt(t['collision'], 3)} | {fmt(t['timeout'], 3)} | {c['n_failed']}／{c['n_failed_split']} | "
                 f"{c['n_success']}／{c['n_success_split']} | {c['n_failed_split_any']}／{c['n_success_split_any']} | {c['n_timeout']} | "
                 f"{c['n_timeout_with_side']}／{c['n_timeout_minority']} | {c['n_timeout_before_bar_mid']}／{c['n_timeout_before_bar_side']}／{c['n_timeout_past_bar']} | "
                 f"{c['n_timeout_not_moving']} | {' '.join(str(x) for x in c['first_split_step_hist'])} |")
    return "\n".join(L) + "\n"


def render_d3(o):
    r = o["rule"]
    L = ["# narm tier D：D3 t=0 時 MIP 兩步的輸出（追加實驗）", "", STATEMENT, "",
         "量：300 個評估起點上，動作塊開環執行 16 步後各臂的 y；|y| ≥ 0.065 算有邊；「全臂同邊」＝所有臂有邊且同一邊的 episode 比例。", ""]
    for N, v in r["per_n"].items():
        L.append(f"- N＝{N}：全臂同邊 a2 減 a1（C1）{fci(v['rise'])} → {v['phrase']}；C0 對照 {fci(o['rise_c0'][N])}。")
    L += ["", rule_line(r["phrase"], "H3a：第二步在 t=0 讓所有臂一起換到同一邊；三個 N 合併"),
          f"- N＝8 減 N＝2：{fci(r['growth']['diff'])}。", rule_line(r["growth"]["phrase"], "H3b：這個增加隨 N 變大"), "",
          "## 逐格（seed 平均；只報告）", "",
          "| 示範 | 配置 | n | 全臂同邊 a1 | a2 | 有邊 a1 | a2 | 平均 abs(y2−y1) | 朝共同邊的位移 | 各臂位移同向度 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in o["table"]:
        L.append(f"| {t['coupling']} | {t['config'][0]}x{t['config'][1]} | {t['n']} | " +
                 " | ".join(fmt(t[f]) for f in ("all_same_1", "all_same_2", "committed_1", "committed_2", "abs_shift", "signed_push", "alignment")) + " |")
    return "\n".join(L) + "\n"


def render_failure(exp, failures):
    return "\n".join([f"# narm tier D {exp}: integrity check failed, no table and no rule", ""] + [f"- {p}" for p in failures[:200]] +
                     ([f"- ... and {len(failures) - 200} more"] if len(failures) > 200 else [])) + "\n"


RENDER = dict(d1=render_d1, d2=render_d2, d3=render_d3)


def run(exp, results, out_dir):
    from dpm import provenance
    res, out_dir = Path(results), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / f"tierD_{exp}.md", out_dir / f"tierD_{exp}.json"
    for p in (md, js):
        if p.exists():
            p.unlink()
    if exp == "d1":
        o = build_d1(res, td.load_published(res.parent.parent))
    else:
        o = build_d2(res) if exp == "d2" else build_d3(res)
    o["provenance"] = provenance.capture()
    js.write_text(json.dumps(o, indent=1, ensure_ascii=False) + "\n")
    if o["failures"]:
        md.write_text(render_failure(exp, o["failures"]) + "\n" + provenance.footer())
        print(f"{exp}: integrity FAILED ({len(o['failures'])} problems); see {md}")
        return 1
    md.write_text(RENDER[exp](o) + "\n" + provenance.footer())
    print(f"{exp}: written {md}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", required=True, choices=["d1", "d2", "d3", "all"])
    ap.add_argument("--results", default=str(ROOT / "results" / "narm"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "narm" / "tierD_describe"))
    a = ap.parse_args(argv)
    rc = 0
    for e in (["d1", "d2", "d3"] if a.exp == "all" else [a.exp]):
        rc |= run(e, a.results, a.out_dir)
    return rc


if __name__ == "__main__":
    sys.exit(main())
