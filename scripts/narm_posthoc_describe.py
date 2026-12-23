"""narm post hoc descriptions (docs/narm/posthoc_addendum_1.md; rule: docs/canonical_numbers_narm.md "沒有收進本表的東西").

POST HOC DESCRIPTION ONLY.  These quantities were defined after part of the results had been seen.  They are not registered, produce no class
and no verdict, and change neither the registered B1 (cannot be judged) nor C3.  Every interval is the 95% t interval over the S = 12 per-seed
values (analyze_narm.t_ci, widen = 1.0).  Definitions are imported from the frozen scripts/analyze_narm.py, never re-implemented:
load_results, Levels, g_series, level_tables, auc, clip01, t_ci, lnN_weights, theta_series, NS, METHODS, BLOCKS, CEIL, C0_CONFIGS, C1_CONFIGS.

  A  per_config : the 11 independent-demo (C0) configs: G, AUC_FM, AUC_MIP (per-seed -> mean, lo, hi, se) and the ceiling flag.
  B  shape      : per block D in {8,16,32} and pooled: step N=1 -> N=2 (G, AUC_FM, AUC_MIP) and the ln N slope over the N>=2 configs.
  C  coupling   : same-side demos (family c1) against independent demos (family main) on the 4 matched configs, for norm_success (arm) and
                  norm_s_pair (pair): per-method AUC levels, their paired difference, and the registered Delta_C re-derived (delta_c_check).

  python scripts/narm_posthoc_describe.py [--results results/narm] [--out results/narm/posthoc/posthoc_describe.md]

Writes <out> (markdown) and the same stem + .json, each with a provenance footer (git sha, dirty flag, argv).
Any integrity failure -> only the failure list is written (no table, no number) and the exit code is 1.
Pure numpy / scipy; reads only results/narm/main and results/narm/c1.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_narm import (BLOCKS, C0_CONFIGS, C1_CONFIGS, CEIL, METHODS, NS, Levels, auc, block_of, clip01, expected_keys,  # noqa: E402
                          finite, g_series, level_tables, load_results, lnN_weights, t_ci, theta_series)

S = 12
SEEDS = range(S)
SHA_PREFIX = "5b1642d"
EXPECTED_ROWS = {"main": 1056, "c1": 384}
FM, MIP = METHODS
KEEP = ("method", "n_arms", "n_links", "n_demos", "seed_idx", "norm_success", "norm_s_pair", "git_sha", "git_dirty", "_file", "_family", "_variant")
ROW_KEYS = ("method", "n_arms", "n_links", "n_demos", "seed_idx", "git_sha", "git_dirty")

STATEMENT = ("> 事後描述（post hoc）：這些量是看過部分結果之後才定義的，未登記，不產生任何類別或判定，"
             "不改變 `docs/ANALYSIS_PLAN_narm.md` 已登記的 B1（不能判定）與 C3 的判定。"
             "區間一律是 12 個 seed 的逐 seed 值的 95% t 區間（df＝11）。"
             "★＝貼頂配置（FM 四個 n 的 seed 平均成功率再平均 ≥ 0.95）；貼頂配置的 G 被 1−AUC_MIP 封頂，不讀成 FM 優勢的變化。")
NOTE_PAIR = ("同側示範下 adjacent-pair success 多一個「兩臂同側通過」的條件，獨立示範下沒有，"
             "所以 pair 版的水準在兩種示範之間不是同一把尺；arm 版沒有側別條件。")


# ---------------------------------------------------------------- reading / integrity
def load_slim(results):
    """frozen load_results, then only main and c1 kept and only the fields used here (memory)."""
    data, unexpected = load_results(results)
    slim = {f: [] for f in ("main", "c1", "s1", "s2")}
    for fam in ("main", "c1"):
        slim[fam] = [{k: r[k] for k in KEEP if k in r} for r in data.get(fam, [])]
    unexpected = [u for u in unexpected if u.split("/")[0] in ("main", "c1")]
    return slim, unexpected


def needs_pair(fam, r):
    return fam == "c1" or (r.get("n_arms"), r.get("n_links")) in C1_CONFIGS


def check_integrity(data, unexpected=()):
    """list of failure strings (empty = clear)."""
    P = [f"未列入清單的檔案 {u}" for u in unexpected]
    for fam in ("main", "c1"):
        rows = data.get(fam, [])
        if len(rows) != EXPECTED_ROWS[fam]:
            P.append(f"{fam}: 列數 {len(rows)} 不等於 {EXPECTED_ROWS[fam]}")
        cnt, lack_rows, dirty, badsha, nonfin = {}, 0, 0, 0, 0
        for r in rows:
            if any(k not in r for k in ROW_KEYS):
                lack_rows += 1
                continue
            key = (r.get("_variant", ""), r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])
            cnt[key] = cnt.get(key, 0) + 1
            dirty += r["git_dirty"] is not False
            badsha += not str(r["git_sha"]).startswith(SHA_PREFIX)
            fields = ("norm_success", "norm_s_pair") if needs_pair(fam, r) else ("norm_success",)
            nonfin += sum(not finite(r.get(f)) for f in fields)
        want = expected_keys(fam, S)
        dup, miss, extra = [k for k, c in cnt.items() if c > 1], want - set(cnt), set(cnt) - want
        if lack_rows:
            P.append(f"{fam}: {lack_rows} 列缺必要欄位")
        if dirty:
            P.append(f"{fam}: {dirty} 列 git_dirty 不是 False")
        if badsha:
            P.append(f"{fam}: {badsha} 列 git_sha 不以 {SHA_PREFIX} 開頭")
        if nonfin:
            P.append(f"{fam}: {nonfin} 個用到的欄位不是有限數值")
        if dup:
            P.append(f"{fam}: 重複的格 {len(dup)} 個")
        if miss:
            P.append(f"{fam}: 缺 (方法, 配置, n, seed) 格 {len(miss)} 個")
        if extra:
            P.append(f"{fam}: 多餘的格 {len(extra)} 個（超出 seed_idx 0–{S - 1} 或設計外的 方法／配置／n）")
    return P


# ---------------------------------------------------------------- numerics
def ci4(v):
    """mean, lo, hi, se of the per-seed values (frozen t_ci, widen=1.0)."""
    c = t_ci(np.asarray(v, float), 1.0)
    return dict(mean=c["mean"], lo=c["lo"], hi=c["hi"], se=c["se"])


def ci3(v):
    c = ci4(v)
    return dict(mean=c["mean"], lo=c["lo"], hi=c["hi"])


def label(c):
    return f"{c[0]}x{c[1]}"


def auc_series(L, fam, method, c, field):
    """per-seed AUC of the clipped success rate over NS (frozen auc)."""
    Y = np.array([L.vec(fam, "", method, c, n, field, SEEDS) for n in NS])          # [len(NS), S]
    return np.array([auc(NS, Y[:, i]) for i in range(S)])


def g_by_config(L, fam="main", configs=C0_CONFIGS, field="norm_success"):
    return {c: g_series(L, fam, "", c, field, NS, SEEDS) for c in configs}


def auc_by_config(L, method, fam="main", configs=C0_CONFIGS, field="norm_success"):
    return {c: auc_series(L, fam, method, c, field) for c in configs}


def slope_series(Gd, configs):
    """per-seed OLS slope of G on ln N with one intercept per D (the frozen theta weights lnN_weights / theta_series) over `configs`."""
    ts, ss = theta_series(Gd, list(configs))
    if ts is None:
        raise ValueError("slope not identifiable on these configs")
    return ts


def step_series(Gd, D):
    """per-seed value at the N=2 config of block D minus the N=1 config of block D."""
    return np.asarray(Gd[(2, D // 2)], float) - np.asarray(Gd[(1, D)], float)


# ---------------------------------------------------------------- computation
def compute(data):
    L = Levels(data)
    tab = level_tables(L, S)
    ceil = {c: bool(tab[c]["fm4"] >= CEIL) for c in C0_CONFIGS}
    G = g_by_config(L)
    A = {FM: auc_by_config(L, FM), MIP: auc_by_config(L, MIP)}
    per_config = {label(c): dict(N=c[0], k=c[1], D=block_of(c), G=ci4(G[c]), auc_fm=ci4(A[FM][c]), auc_mip=ci4(A[MIP][c]), ceil=ceil[c])
                  for c in C0_CONFIGS}

    def ceil_note(cs):
        return dict(configs=[label(c) for c in cs if ceil[c]],
                    text="貼頂配置的 G 被 1−AUC_MIP 封頂，不讀成 FM 優勢的變化")

    shape = {}
    for D in BLOCKS:
        cs = [c for c in C0_CONFIGS if block_of(c) == D]
        ge2 = [c for c in cs if c[0] >= 2]
        shape[str(D)] = dict(
            configs=[label(c) for c in cs], slope_configs=[label(c) for c in ge2],
            step_1to2=ci4(step_series(G, D)), slope_ge2=ci4(slope_series(G, ge2)),
            step_1to2_fm=ci4(step_series(A[FM], D)), step_1to2_mip=ci4(step_series(A[MIP], D)),
            ceil_note=ceil_note(cs))
    ge2_all = [c for c in C0_CONFIGS if c[0] >= 2]
    shape["pooled"] = dict(
        configs=[label(c) for c in C0_CONFIGS], slope_configs=[label(c) for c in ge2_all],
        step_1to2=ci4(np.mean([step_series(G, D) for D in BLOCKS], axis=0)), slope_ge2=ci4(slope_series(G, ge2_all)),
        ceil_note=ceil_note(C0_CONFIGS))

    coupling = {}
    for key, field in (("arm", "norm_success"), ("pair", "norm_s_pair")):
        a0 = {m: auc_by_config(L, m, "main", C1_CONFIGS, field) for m in METHODS}
        a1 = {m: auc_by_config(L, m, "c1", C1_CONFIGS, field) for m in METHODS}
        rec = {}
        diffs = {}
        for m in METHODS:
            m0 = np.mean([a0[m][c] for c in C1_CONFIGS], axis=0)
            m1 = np.mean([a1[m][c] for c in C1_CONFIGS], axis=0)
            diffs[m] = m1 - m0
            rec[m] = dict(auc_c0=ci3(m0), auc_c1=ci3(m1), diff=ci4(diffs[m]),
                          per_config={label(c): dict(auc_c0=ci3(a0[m][c]), auc_c1=ci3(a1[m][c]), diff=ci3(a1[m][c] - a0[m][c]))
                                      for c in C1_CONFIGS})
        rec["delta_c_check"] = float(np.mean(diffs[FM] - diffs[MIP]))
        coupling[key] = rec
    coupling["pair"]["note_pair"] = NOTE_PAIR
    coupling["note_pair"] = NOTE_PAIR
    return dict(
        meta=dict(status="post hoc description; not registered; no class, no verdict", S=S, ns=list(NS), interval="95% t over 12 per-seed values",
                  methods=list(METHODS), ceil_threshold=CEIL, c1_configs=[label(c) for c in C1_CONFIGS]),
        per_config=per_config, shape=shape, coupling=coupling)


def build(results):
    data, unexpected = load_slim(results)
    out = dict(integrity_failures=check_integrity(data, unexpected), per_config=None, shape=None, coupling=None)
    if not out["integrity_failures"]:
        out.update(compute(data))
    return out


# ---------------------------------------------------------------- rendering
def f4(x):
    return f"{x:.4f}"


def cell(c):
    return f"{f4(c['mean'])} [{f4(c['lo'])}, {f4(c['hi'])}]"


def render(out, footer):
    L = []
    if out["integrity_failures"]:
        L += ["完整性失敗：" + "；".join(out["integrity_failures"]), "", "（未印任何表）", "", footer]
        return "\n".join(L) + "\n"
    star = lambda key: "★" if out["per_config"][key]["ceil"] else ""
    L += ["# narm 事後描述（post hoc；未登記；只描述）", "", STATEMENT, "",
          "## A. 逐配置（獨立示範，C0；norm_success；n＝50、200、800、3200）", "",
          "G＝AUC_FM−AUC_MIP，逐 seed 計算。方括號為 12 seeds 的 95% t 區間；se＝逐 seed 值的標準誤。", "",
          "| 配置 (N,k) | D | G 平均 [下, 上] | G se | AUC_FM 平均 [下, 上] | AUC_MIP 平均 [下, 上] |", "|---|---|---|---|---|---|"]
    for key, r in out["per_config"].items():
        L.append(f"| ({r['N']},{r['k']}){star(key)} | {r['D']} | {cell(r['G'])} | {f4(r['G']['se'])} | {cell(r['auc_fm'])} | {cell(r['auc_mip'])} |")
    L += ["", "## B. 逐區塊的形狀（N＝1 到 N＝2 的差；N≥2 的 ln N 斜率）", "",
          "每個量先逐 seed 算、再對 12 seeds 取區間。step_1to2＝N=2 配置減 N=1 配置。slope_ge2 只用該區塊 N≥2 的配置（D=8 只有 N=2、4 兩點，斜率＝(G4−G2)/ln 2；D=16、32 有 N=2、4、8 三點）。"
          "合併列：step_1to2 為三個區塊的逐 seed 平均；slope_ge2 為 8 個 N≥2 配置、每個 D 一個截距、共同斜率的固定 D 模型，權重與凍結分析的 θ 相同。", "",
          "| 區塊 | step_1to2（G） | slope_ge2（G） | 貼頂配置 |", "|---|---|---|---|"]
    for k, r in out["shape"].items():
        name = f"D={k}" if k != "pooled" else "合併（8 個 N≥2 配置）"
        cc = "、".join(f"{x}★" for x in r["ceil_note"]["configs"]) or "無"
        L.append(f"| {name} | {cell(r['step_1to2'])} | {cell(r['slope_ge2'])} | {cc} |")
    L += ["", "| 區塊 | step_1to2（AUC_FM） | step_1to2（AUC_MIP） |", "|---|---|---|"]
    for D in BLOCKS:
        r = out["shape"][str(D)]
        L.append(f"| D={D} | {cell(r['step_1to2_fm'])} | {cell(r['step_1to2_mip'])} |")
    L += ["", "貼頂配置的 G 被 1−AUC_MIP 封頂，不讀成 FM 優勢的變化；含貼頂配置的 step_1to2 與 slope_ge2 同理。", "",
          "## C. 同側示範（C1）對獨立示範（C0），4 個成對配置", "",
          "在同側規則下，描述 (2,8)、(4,4)、(2,16)、(4,8) 四個配置：獨立示範取 main 家族，同側示範取 c1 家族，同 seed_idx 成對。"
          "AUC 水準先逐 seed 對 4 個配置取平均；差＝同側 AUC−獨立 AUC，逐 seed 計算。", "",
          "| 欄位 | 方法 | AUC 獨立示範 [下, 上] | AUC 同側示範 [下, 上] | 差（同側−獨立）平均 [下, 上] | 差 se |", "|---|---|---|---|---|---|"]
    for key in ("arm", "pair"):
        for m in METHODS:
            r = out["coupling"][key][m]
            L.append(f"| {key} | {m} | {cell(r['auc_c0'])} | {cell(r['auc_c1'])} | {cell(r['diff'])} | {f4(r['diff']['se'])} |")
    L += ["", f"delta_c_check（FM 的差減 MIP 的差，逐 seed 平均）：arm＝{f4(out['coupling']['arm']['delta_c_check'])}；pair＝{f4(out['coupling']['pair']['delta_c_check'])}。", "",
          "註（pair）：" + NOTE_PAIR, "",
          "| 欄位 | 配置 | 方法 | AUC 獨立示範 [下, 上] | AUC 同側示範 [下, 上] | 差 [下, 上] |", "|---|---|---|---|---|---|"]
    for key in ("arm", "pair"):
        for c in C1_CONFIGS:
            for m in METHODS:
                r = out["coupling"][key][m]["per_config"][label(c)]
                L.append(f"| {key} | ({c[0]},{c[1]}) | {m} | {cell(r['auc_c0'])} | {cell(r['auc_c1'])} | {cell(r['diff'])} |")
    L += ["", footer]
    return "\n".join(L) + "\n"


def input_files(results):
    """identity of every input file read (main/ and c1/ *.jsonl): path relative to the results dir, non-blank line count, sha256."""
    res, out = Path(results), []
    for fam in ("main", "c1"):
        d = res / fam
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix == ".jsonl":
                b = p.read_bytes()
                out.append(dict(path=p.relative_to(res).as_posix(), rows=sum(1 for ln in b.decode().splitlines() if ln.strip()),
                                sha256=hashlib.sha256(b).hexdigest()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(ROOT / "results" / "narm"))
    ap.add_argument("--out", default=str(ROOT / "results" / "narm" / "posthoc" / "posthoc_describe.md"))
    a = ap.parse_args(argv)
    from dpm import provenance
    md = Path(a.out)
    for stale in (md, md.with_suffix(".json")):          # no old output may survive any failure below
        stale.unlink(missing_ok=True)
    out = build(a.results)
    out["inputs"] = input_files(a.results)
    out["provenance"] = {k: v for k, v in provenance.capture().items()}
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(out, provenance.footer()))
    md.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {md} and {md.with_suffix('.json')}; integrity_failures={len(out['integrity_failures'])}")
    return 1 if out["integrity_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
