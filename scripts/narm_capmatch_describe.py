"""narm capmatch sensitivity analysis (docs/narm/tierB_addendum_3.md; calls: docs/narm/calls/capmatch_*.txt).

Pre-specified sensitivity analysis (decided after the main analysis): MIP is re-run with width 1024 and 48,000 steps (MIP-L) on the cells of the
main sweep (same seeds, same demonstrations).  FM is NOT re-run; FM and the original MIP come from the main sweep (results/narm/main = C0,
results/narm/c1 = C1).  This is not an independent replication, not equal compute, and not both-sides-tuned; it replaces no registered judgement
(B1, C3).  Every interval is the 95% t interval over the S = 12 per-seed values (analyze_narm.t_ci, widen = 1.0).  Definitions come from the frozen
scripts/analyze_narm.py (Levels, level_tables, auc, clip01, t_ci, classify3, theta_series, subset rule, NS, CEIL, ...) and from
scripts/narm_posthoc_describe.py (step_series, slope_series, check_integrity, ci4, ci3 ...); nothing is re-implemented.

  M1 per_config : the 11 C0 configs: G^L = AUC_FM - AUC_MIP-L, G, mip_gain = AUC_MIP-L - AUC_MIP, levels, ceiling flag, bound_L, summary.
  M2 theta      : pooled and per-block ln N slopes with G replaced by G^L (and by G for comparison), B1 condition, mechanical class string,
                  pooled slope without the ceiling configs.
  M3 delta_c    : Delta_C^L = G^L_C1 - G^L_C0 on the 4 matched configs (pair: norm_s_pair; arm: norm_success), the AUC differences between the two
                  demonstration kinds for MIP-L / MIP / FM, FM level under same-side demos.
  M4 n_trend    : seed-mean norm_success per config and n for MIP-L and MIP; count of configs with mean(n=3200) < mean(n=800).
  M5 shape      : step_1to2 and slope_ge2 per block and pooled for G^L (and G).

  python scripts/narm_capmatch_describe.py [--results results/narm] [--capmatch results/narm/capmatch] [--out results/narm/capmatch_describe/capmatch_describe.md]

Writes <out> (markdown) and the same stem + .json, each with provenance (git sha, dirty flag, argv); the json also lists every input file (path, rows, sha256).
Old outputs are deleted first.  Any integrity failure -> only the failure list is written (no table, no number) and the exit code is 1.
Pure numpy / scipy; no GPU.  Reads results/narm/main, results/narm/c1 and the capmatch directory (never anything else).
"""
import argparse, hashlib, itertools, json, math, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_narm import (BLOCKS, C0_CONFIGS, C1_CONFIGS, CEIL, DELTA_C, DELTA_C_ARM, DELTA_THETA, NS, Levels, auc, block_of,  # noqa: E402
                          classify3, clip01, finite, level_tables, load_results, theta_series)
from narm_posthoc_describe import (FM, MIP, S, SEEDS, SHA_PREFIX, cell as _cell3, check_integrity as check_main_integrity,  # noqa: E402
                                   ci3, ci4, f4, input_files as main_input_files, label, slope_series, step_series)

CALLS_DIR = ROOT / "docs" / "narm" / "calls"
CALLS_GLOB = "capmatch_*.txt"
N_TAGS = 10
CM_ROWS = {"C0": 528, "C1": 192}
FAMILY = {"C0": "main", "C1": "c1"}
EXPECT = dict(method="MIP", width=1024, steps=48000, act_norm="minmax", lr=1e-3, device="cuda", torch_version="2.14.1+cu130")
PAIR_KEYS = ("demo_sha", "eval_seed", "seed", "demo_seed")
MAIN_KEEP = ("method", "n_arms", "n_links", "n_demos", "seed_idx", "norm_success", "norm_s_pair", "git_sha", "git_dirty", "coupling",
             "_file", "_family", "_variant") + PAIR_KEYS
CM_KEEP = ("method", "width", "steps", "act_norm", "lr", "device", "torch_version", "coupling", "n_arms", "n_links", "n_demos", "seed_idx",
           "norm_success", "norm_s_pair", "git_sha", "git_dirty") + PAIR_KEYS
THETA_CONFIGS = list(C0_CONFIGS)
B1_CAT = "不能判定（符號依 D 而異）"
RULE_LINE = "登記的規則套在這份資料上會回傳："
_MISSING = object()

STATEMENT = ("事先寫定的敏感度分析（在主分析之後才決定做）：MIP 改用寬 1024、48,000 步。FM 與原設定的 MIP 取自主掃描；同樣的種子與示範，"
             "FM 沒有重跑，所以不是獨立重複實驗。寬度與步數相同，不是計算量相同，也不是兩邊都調到最佳。不取代、不改變已登記的判定（B1、C3）。"
             "區間是 12 個 seed 的 95% t 區間。12 個 seed 的區間量的是 seed 間的變動，不是跨實驗的重複性。"
             "FM 仍在調參網格的最大一級、沒有更大的；MIP-L 也只是網格最大一級；lr 等其他超參數兩邊都沒有調；MIP 每個訓練步做兩次前向、FM 做一次。")
CEIL_NOTE = "貼頂配置的 G 被 1−AUC_MIP 封頂；G^L 被 1−AUC_MIP-L 封頂（上限見 M1 表最後一欄），不讀成 FM 優勢的變化"
CODE_NOTE = ("代號依分析計畫 §7.2：EQ＝區間在 ±δ 內且含 0；SMALL＝區間在 ±δ 內且不含 0；DIR＝區間不含 0 且超出 ±δ；UNDET＝其餘。"
             "這是登記的規則套在這份資料上的輸出，不是本附錄的判定。")
FM_DIFF_NOTE = "FM 的差與 MIP-L 無關，定義見 `docs/narm/posthoc_addendum_1.md` 第 2 節 C"
SAME_SIDE = "（在同側規則下）"
NOT_SAME_RULER = "（兩種示範下不是同一把尺）"


# ---------------------------------------------------------------- reading
def call_tags(calls_dir=None):
    """(tags in call order, problems, files) read from the call files; the whitelist of the capmatch directory is {tag}.jsonl."""
    calls_dir = Path(calls_dir or CALLS_DIR)
    tags, problems, files = [], [], sorted(calls_dir.glob(CALLS_GLOB))
    if not files:
        problems.append(f"找不到呼叫檔 {calls_dir}/{CALLS_GLOB}")
    for p in files:
        for ln in p.read_text().splitlines():
            if ln.strip() and not ln.lstrip().startswith("#"):
                m = re.search(r"--tag\s+(\S+)", ln)
                if m:
                    tags.append(m.group(1))
    if len(tags) != N_TAGS or len(set(tags)) != len(tags):
        problems.append(f"呼叫檔裡的 tag 應為 {N_TAGS} 個且不重複，實得 {len(tags)} 個（不重複 {len(set(tags))}）")
    return tags, problems, files


def call_specs(calls_dir=None):
    """({tag: dict(coupling, configs, n_demos, seeds)}, problems): what each call asked for (--coupling --configs --n_demos --seeds --seed_start)."""
    calls_dir = Path(calls_dir or CALLS_DIR)
    specs, P = {}, []
    for p in sorted(calls_dir.glob(CALLS_GLOB)):
        for ln in p.read_text().splitlines():
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            tok = ln.split()
            kv = {tok[i]: tok[i + 1] for i in range(len(tok) - 1) if tok[i].startswith("--")}
            try:
                tag = kv["--tag"]
                cfgs = {tuple(int(x) for x in s.split("x")) for s in kv["--configs"].split(",")}
                ns = {int(x) for x in kv["--n_demos"].split(",")}
                s0 = int(kv["--seed_start"])
                specs[tag] = dict(coupling=kv["--coupling"], configs=cfgs, n_demos=ns, seeds=set(range(s0, s0 + int(kv["--seeds"]))))
            except (KeyError, ValueError):
                P.append(f"呼叫檔 {p.name} 有一行無法解析 --tag／--coupling／--configs／--n_demos／--seeds／--seed_start")
    return specs, P


def load_main_slim(results):
    """frozen load_results, only main and c1 kept, only the fields used here (memory)."""
    data, unexpected = load_results(results)
    slim = {fam: [{k: r[k] for k in MAIN_KEEP if k in r} for r in data.get(fam, [])] for fam in ("main", "c1")}
    del data
    return slim, [u for u in unexpected if u.split("/")[0] in ("main", "c1")]


def load_capmatch(capdir, tags):
    """(rows, problems): rows of the whitelisted files only; entries outside the whitelist are reported and not read."""
    capdir = Path(capdir)
    P, rows = [], []
    if not capdir.is_dir():
        return rows, [f"capmatch 目錄不存在：{capdir}"]
    allowed = {f"{t}.jsonl" for t in tags}
    names = set()
    for p in sorted(capdir.iterdir()):
        if p.is_dir() or p.name not in allowed:
            P.append(f"capmatch 目錄下有白名單以外的項目 {p.name}")
            continue
        names.add(p.name)
        for i, ln in enumerate(p.read_text().splitlines(), 1):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                P.append(f"{p.name} 第 {i} 行不是有效的 JSON")
                continue
            if not isinstance(r, dict):
                P.append(f"{p.name} 第 {i} 行不是物件")
                continue
            r = {k: r[k] for k in CM_KEEP if k in r}
            r["_file"] = p.name
            rows.append(r)
    for t in tags:
        if f"{t}.jsonl" not in names:
            P.append(f"capmatch 缺檔 {t}.jsonl")
    return rows, P


# ---------------------------------------------------------------- integrity
def _is_num_eq(v, want):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == want


def needs_pair(r):
    return r.get("coupling") == "C1" or (r.get("n_arms"), r.get("n_links")) in C1_CONFIGS


def check_pairing(cm_rows, main):
    """each capmatch row against the main-sweep MIP row of the same cell and seed_idx: demo_sha, eval_seed, seed, demo_seed must be identical."""
    idx = {}
    for fam in ("main", "c1"):
        for r in main.get(fam, []):
            if r.get("method") in (MIP, FM):
                idx[(r["method"], fam, r.get("n_arms"), r.get("n_links"), r.get("n_demos"), r.get("seed_idx"))] = r
    P = []
    for who in (MIP, FM):                                  # the capmatch row is compared with BOTH main-sweep rows of the same cell
        nomatch = bad = 0
        for r in cm_rows:
            fam = FAMILY.get(r.get("coupling"))
            m = idx.get((who, fam, r.get("n_arms"), r.get("n_links"), r.get("n_demos"), r.get("seed_idx")))
            if m is None:
                nomatch += 1
                continue
            for k in PAIR_KEYS:
                a, b = r.get(k, _MISSING), m.get(k, _MISSING)
                if a is _MISSING or b is _MISSING or a != b:
                    bad += 1
                    break
        if nomatch:
            P.append(f"配對：{nomatch} 列在主掃描找不到同一格同一 seed_idx 的 {who} 列")
        if bad:
            P.append(f"配對：{bad} 列的 {'／'.join(PAIR_KEYS)} 與主掃描同格 {who} 列不同（或缺欄位）")
    return P


def check_call_content(rows, specs):
    """every row of a result file must belong to the cells its own call asked for, and every cell of a call must be in its own file."""
    P, seen = [], {}
    outside = 0
    for r in rows:
        tag = str(r.get("_file", ""))[:-len(".jsonl")]
        sp = specs.get(tag)
        cell_ = (r.get("n_arms"), r.get("n_links"))
        if sp is None or r.get("coupling") != sp["coupling"] or cell_ not in sp["configs"] or r.get("n_demos") not in sp["n_demos"] or r.get("seed_idx") not in sp["seeds"]:
            outside += 1
            continue
        seen.setdefault(tag, set()).add((cell_, r["n_demos"], r["seed_idx"]))
    if outside:
        P.append(f"呼叫內容：{outside} 列不屬於它所在檔案對應的那個呼叫（--coupling／--configs／--n_demos／seed 範圍）")
    for tag, sp in specs.items():
        want = {(c, n, s) for c in sp["configs"] for n in sp["n_demos"] for s in sp["seeds"]}
        lacking = want - seen.get(tag, set())
        if lacking:
            P.append(f"呼叫內容：{tag}.jsonl 缺該呼叫的 {len(lacking)} 個 (配置, n, seed) 格")
    return P


def check_capmatch(rows, main, tags, specs=None):
    P = []
    by_coupling = {c: sum(1 for r in rows if r.get("coupling") == c) for c in CM_ROWS}
    if len(rows) != sum(CM_ROWS.values()):
        P.append(f"capmatch: 列數 {len(rows)} 不等於 {sum(CM_ROWS.values())}")
    for c, n in CM_ROWS.items():
        if by_coupling[c] != n:
            P.append(f"capmatch: coupling={c} 的列數 {by_coupling[c]} 不等於 {n}")
    other = len(rows) - sum(by_coupling.values())
    if other:
        P.append(f"capmatch: {other} 列的 coupling 不是 C0 或 C1")
    cnt, lack, dirty, badsha, nonfin = {}, 0, 0, 0, 0
    badfield = {k: 0 for k in EXPECT}
    for r in rows:
        if any(k not in r for k in ("coupling", "n_arms", "n_links", "n_demos", "seed_idx", "git_sha", "git_dirty") + tuple(EXPECT)):
            lack += 1
            continue
        key = (r["coupling"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])
        cnt[key] = cnt.get(key, 0) + 1
        dirty += r["git_dirty"] is not False
        badsha += not str(r["git_sha"]).startswith(SHA_PREFIX)
        for k, want in EXPECT.items():
            ok = (r[k] == want) if isinstance(want, str) else _is_num_eq(r[k], want)
            if isinstance(want, str):
                ok = ok and isinstance(r[k], str)
            badfield[k] += not ok
        fields = ("norm_success", "norm_s_pair") if needs_pair(r) else ("norm_success",)
        nonfin += sum(not finite(r.get(f)) for f in fields)
    want = {(cp, c[0], c[1], n, s) for cp, cfgs in (("C0", C0_CONFIGS), ("C1", C1_CONFIGS)) for c in cfgs for n in NS for s in range(S)}
    dup, miss, extra = [k for k, c in cnt.items() if c > 1], want - set(cnt), set(cnt) - want
    if lack:
        P.append(f"capmatch: {lack} 列缺必要欄位")
    if dirty:
        P.append(f"capmatch: {dirty} 列 git_dirty 不是布林 False")
    if badsha:
        P.append(f"capmatch: {badsha} 列 git_sha 不以 {SHA_PREFIX} 開頭")
    for k, nbad in badfield.items():
        if nbad:
            P.append(f"capmatch: {nbad} 列的 {k} 不是 {EXPECT[k]!r}")
    if nonfin:
        P.append(f"capmatch: {nonfin} 個用到的欄位不是有限數值")
    if dup:
        P.append(f"capmatch: 重複的格 {len(dup)} 個")
    if miss:
        P.append(f"capmatch: 缺 (示範類型, 配置, n, seed) 格 {len(miss)} 個")
    if extra:
        P.append(f"capmatch: 多餘的格 {len(extra)} 個（超出 seed_idx 0–{S - 1} 或設計外的 示範類型／配置／n）")
    P += check_pairing(rows, main)
    if specs is not None:
        P += check_call_content(rows, specs)
    return P


# ---------------------------------------------------------------- numerics
def auc_arr(Lv, fam, method, c, field):
    """per-seed AUC (frozen auc, NS) of the clipped success rate of one method / config / family."""
    Y = np.array([clip01(Lv.vec(fam, "", method, c, n, field, SEEDS)) for n in NS])          # [len(NS), S]
    return np.array([auc(NS, Y[:, i]) for i in range(S)])


def theta_block(Gd):
    """pooled slope, block slopes, B1 condition and the mechanical class string for a dict config -> per-seed G."""
    th, _ = theta_series(Gd, THETA_CONFIGS)
    ci = ci4(th)
    blocks = {}
    for D in BLOCKS:
        ts, _ = theta_series(Gd, [c for c in C0_CONFIGS if block_of(c) == D])
        b = ci4(ts)
        b["excludes_zero"] = bool(b["lo"] > 0 or b["hi"] < 0)
        b["sign"] = 1 if b["mean"] > 0 else -1 if b["mean"] < 0 else 0
        blocks[str(D)] = b
    dirs = [k for k in blocks if blocks[k]["excludes_zero"]]
    b1 = any(blocks[a]["sign"] * blocks[b]["sign"] < 0 for a, b in itertools.combinations(dirs, 2))
    c3 = classify3(ci["lo"], ci["hi"], DELTA_THETA)
    return dict(theta=ci, blocks=blocks, b1=bool(b1), cat=B1_CAT if b1 else c3, cat_classify3=c3)


def shape_block(Gd):
    out = {}
    for D in BLOCKS:
        ge2 = [c for c in C0_CONFIGS if block_of(c) == D and c[0] >= 2]
        out[str(D)] = dict(step_1to2=ci4(step_series(Gd, D)), slope_ge2=ci4(slope_series(Gd, ge2)))
    ge2_all = [c for c in C0_CONFIGS if c[0] >= 2]
    out["pooled"] = dict(step_1to2=ci4(np.mean([step_series(Gd, D) for D in BLOCKS], axis=0)), slope_ge2=ci4(slope_series(Gd, ge2_all)))
    return out


def compute(main, cm_rows):
    L = Levels(main)
    cm = {"main": [dict(r, _variant="", _family="main") for r in cm_rows if r["coupling"] == "C0"],
          "c1": [dict(r, _variant="", _family="c1") for r in cm_rows if r["coupling"] == "C1"]}
    LL = Levels(cm)
    tab = level_tables(L, S)
    ceil = {c: bool(tab[c]["fm4"] >= CEIL) for c in C0_CONFIGS}

    AF = {c: auc_arr(L, "main", FM, c, "norm_success") for c in C0_CONFIGS}
    AM = {c: auc_arr(L, "main", MIP, c, "norm_success") for c in C0_CONFIGS}
    AL = {c: auc_arr(LL, "main", MIP, c, "norm_success") for c in C0_CONFIGS}
    GL = {c: AF[c] - AL[c] for c in C0_CONFIGS}
    G = {c: AF[c] - AM[c] for c in C0_CONFIGS}

    # ---- M1
    per_config = {}
    for c in C0_CONFIGS:
        per_config[label(c)] = dict(N=c[0], k=c[1], D=block_of(c), G_L=ci4(GL[c]), G=ci4(G[c]), mip_gain=ci4(AL[c] - AM[c]), auc_fm=ci3(AF[c]),
                                    auc_mip=ci3(AM[c]), auc_mip_L=ci3(AL[c]), ceil=ceil[c], bound_L=float(1.0 - AL[c].mean()))
    summary = dict(n_GL_lo_gt_0=sum(1 for v in per_config.values() if v["G_L"]["lo"] > 0),
                   GL_mean_min=min(v["G_L"]["mean"] for v in per_config.values()), GL_mean_max=max(v["G_L"]["mean"] for v in per_config.values()),
                   G_mean_min=min(v["G"]["mean"] for v in per_config.values()), G_mean_max=max(v["G"]["mean"] for v in per_config.values()),
                   mip_gain_pooled=ci4(np.mean([AL[c] - AM[c] for c in C0_CONFIGS], axis=0)))
    # ---- M2
    th_L, th_main = theta_block(GL), theta_block(G)
    kept = [c for c in C0_CONFIGS if not ceil[c]]
    no_ceil = None
    if any(ceil.values()):
        ts, _ = theta_series(GL, kept)
        if ts is not None:
            no_ceil = dict(ci4(ts), kept=[label(c) for c in kept], removed=[label(c) for c in C0_CONFIGS if ceil[c]])
    theta = dict(theta_L=th_L["theta"], blocks_L=th_L["blocks"], b1_L=th_L["b1"], cat_L=th_L["cat"], cat_L_classify3=th_L["cat_classify3"],
                 theta_main=th_main["theta"], blocks_main=th_main["blocks"], b1_main=th_main["b1"], cat_main=th_main["cat"],
                 cat_main_classify3=th_main["cat_classify3"], theta_L_no_ceil=no_ceil, delta_theta=DELTA_THETA)
    # ---- M3
    delta_c = {}
    for key, field, dl in (("pair", "norm_s_pair", DELTA_C), ("arm", "norm_success", DELTA_C_ARM)):
        a = {}
        for c in C1_CONFIGS:
            a[("fm", 0, c)] = auc_arr(L, "main", FM, c, field)
            a[("fm", 1, c)] = auc_arr(L, "c1", FM, c, field)
            a[("mip", 0, c)] = auc_arr(L, "main", MIP, c, field)
            a[("mip", 1, c)] = auc_arr(L, "c1", MIP, c, field)
            a[("mipL", 0, c)] = auc_arr(LL, "main", MIP, c, field)
            a[("mipL", 1, c)] = auc_arr(LL, "c1", MIP, c, field)

        def dgap(who):
            per = [(a[("fm", 1, c)] - a[(who, 1, c)]) - (a[("fm", 0, c)] - a[(who, 0, c)]) for c in C1_CONFIGS]
            ci = ci4(np.mean(per, axis=0))
            return dict(d=ci["mean"], lo=ci["lo"], hi=ci["hi"], se=ci["se"], cat=classify3(ci["lo"], ci["hi"], dl),
                        per_config={label(c): float(p.mean()) for c, p in zip(C1_CONFIGS, per)})

        def diff(who):
            return ci4(np.mean([a[(who, 1, c)] - a[(who, 0, c)] for c in C1_CONFIGS], axis=0))

        fm1 = ci3(np.mean([a[("fm", 1, c)] for c in C1_CONFIGS], axis=0))
        rec = dgap("mipL")
        rec.update(delta=dl, field=field, main=dgap("mip"), mip_L_diff=diff("mipL"), mip_diff=diff("mip"), fm_diff=diff("fm"), fm_diff_note=FM_DIFF_NOTE,
                   fm_c1_level=dict(auc=fm1, ge_ceil=bool(fm1["mean"] >= CEIL), ceil=CEIL))
        delta_c[key] = rec
    # ---- M4
    trend = {}
    for c in C0_CONFIGS:
        trend[label(c)] = dict(ceil=ceil[c], mip_L={str(n): float(LL.vec("main", "", MIP, c, n, "norm_success", SEEDS).mean()) for n in NS},
                               mip={str(n): float(L.vec("main", "", MIP, c, n, "norm_success", SEEDS).mean()) for n in NS})
    n_trend = dict(per_config=trend, count_3200_lt_800=sum(1 for v in trend.values() if v["mip_L"]["3200"] < v["mip_L"]["800"]),
                   count_3200_lt_800_mip=sum(1 for v in trend.values() if v["mip"]["3200"] < v["mip"]["800"]), n_configs=len(trend))
    # ---- M5
    sh_L, sh_main = shape_block(GL), shape_block(G)
    shape = {}
    for k in sh_L:
        cs = [c for c in C0_CONFIGS if k == "pooled" or block_of(c) == int(k)]
        shape[k] = dict(configs=[label(c) for c in cs], slope_configs=[label(c) for c in cs if c[0] >= 2],
                        step_1to2_L=sh_L[k]["step_1to2"], slope_ge2_L=sh_L[k]["slope_ge2"],
                        step_1to2_main=sh_main[k]["step_1to2"], slope_ge2_main=sh_main[k]["slope_ge2"],
                        ceil_note=dict(configs=[label(c) for c in cs if ceil[c]], text=CEIL_NOTE))
    meta = dict(status="pre-specified sensitivity analysis (MIP-L: width 1024, 48000 steps); not independent; not equal compute; replaces no registered judgement",
                S=S, ns=list(NS), interval="95% t over 12 per-seed values", ceil_threshold=CEIL, delta_theta=DELTA_THETA, delta_c=DELTA_C,
                delta_c_arm=DELTA_C_ARM, ceil_configs=[label(c) for c in C0_CONFIGS if ceil[c]])
    return dict(meta=meta, per_config=per_config, summary=summary, theta=theta, delta_c=delta_c, n_trend=n_trend, shape=shape)


def build(results, capmatch, calls_dir=None):
    tags, problems, _ = call_tags(calls_dir)
    main, unexpected = load_main_slim(results)
    cm_rows, cm_problems = load_capmatch(capmatch, tags)
    specs, spec_problems = call_specs(calls_dir)
    fails = list(problems) + spec_problems + check_main_integrity(main, unexpected) + cm_problems
    if not cm_problems:
        fails += check_capmatch(cm_rows, main, tags, specs)
    out = dict(integrity_failures=fails, per_config=None, summary=None, theta=None, delta_c=None, n_trend=None, shape=None)
    if not fails:
        out.update(compute(main, cm_rows))
    return out


# ---------------------------------------------------------------- rendering
def sf(x):
    return f"{x:+.4f}"


def cell(c, signed=False):
    if signed:
        return f"{sf(c['mean'])} [{sf(c['lo'])}, {sf(c['hi'])}]"
    return _cell3(c)


def render(out, footer):
    if out["integrity_failures"]:
        return "\n".join(["完整性失敗：" + "；".join(out["integrity_failures"]), "", "（未印任何表）", "", footer]) + "\n"
    pc, th, dc, nt, sh = out["per_config"], out["theta"], out["delta_c"], out["n_trend"], out["shape"]
    star = lambda cf: "★" if cf else ""
    sm = out["summary"]
    L = ["# narm capmatch：MIP 寬 1024、48,000 步（MIP-L）", "", "> " + STATEMENT, "",
         "★＝貼頂配置（主掃描 FM 四個 n 的 seed 平均成功率再平均 ≥ 0.95）。G^L＝AUC_FM−AUC_MIP-L，G＝AUC_FM−AUC_MIP，mip_gain＝AUC_MIP-L−AUC_MIP，"
         "皆逐 seed 計算；成功率進 AUC 前先截到 [0,1]。方括號為 95% t 區間，se 為逐 seed 值的標準誤。", "",
         "## M1 逐配置（獨立示範，C0；norm_success；n＝50、200、800、3200）", "",
         "| 配置 (N,k) | D | G^L 平均 [下, 上] | G^L se | G 平均 [下, 上] | mip_gain 平均 [下, 上] | AUC_FM 平均 [下, 上] | AUC_MIP 平均 [下, 上] | AUC_MIP-L 平均 [下, 上] | 1−AUC_MIP-L |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in pc.items():
        L.append(f"| ({r['N']},{r['k']}){star(r['ceil'])} | {r['D']} | {cell(r['G_L'], True)} | {f4(r['G_L']['se'])} | {cell(r['G'], True)} | "
                 f"{cell(r['mip_gain'], True)} | {cell(r['auc_fm'])} | {cell(r['auc_mip'])} | {cell(r['auc_mip_L'])} | {f4(r['bound_L'])} |")
    L += ["", f"彙總：G^L 的區間下界大於 0 的配置數 {sm['n_GL_lo_gt_0']}／11；G^L 的平均值最小 {sf(sm['GL_mean_min'])}、最大 {sf(sm['GL_mean_max'])}；"
          f"G 的平均值最小 {sf(sm['G_mean_min'])}、最大 {sf(sm['G_mean_max'])}；11 個配置的 MIP 增益（AUC_MIP-L − AUC_MIP；逐 seed 先對 11 個配置取平均，再取 95% t 區間）"
          f"{cell(sm['mip_gain_pooled'], True)}，se {f4(sm['mip_gain_pooled']['se'])}。", "", CEIL_NOTE + "。", ""]
    L += ["## M2 G 對 ln N 的斜率（固定 D 模型，每個 D 一個截距；與凍結分析相同的權重）", "",
          "| 範圍 | 斜率（G^L）平均 [下, 上] | 區間排除 0 | 斜率（G，主掃描）平均 [下, 上] | 區間排除 0 |", "|---|---|---|---|---|"]
    yn = lambda b: "是" if b else "否"
    t_ex = lambda c: not (c["lo"] <= 0.0 <= c["hi"])
    L.append(f"| 合併（11 個配置） | {cell(th['theta_L'], True)} | {yn(t_ex(th['theta_L']))} | {cell(th['theta_main'], True)} | {yn(t_ex(th['theta_main']))} |")
    for D in BLOCKS:
        bl, bm = th["blocks_L"][str(D)], th["blocks_main"][str(D)]
        L.append(f"| D={D} | {cell(bl, True)} | {yn(bl['excludes_zero'])} | {cell(bm, True)} | {yn(bm['excludes_zero'])} |")
    L += ["", f"任兩個區間排除 0 的區塊斜率符號相反：G^L {yn(th['b1_L'])}；G {yn(th['b1_main'])}。", "", CODE_NOTE, "",
          f"{RULE_LINE}{th['cat_L']}（G^L；δ_θ＝{DELTA_THETA:g}）。", "", f"{RULE_LINE}{th['cat_main']}（G，主掃描，對照）。", ""]
    nc = th["theta_L_no_ceil"]
    if nc is None:
        L.append("去掉全部貼頂配置後的合併斜率（G^L）：無貼頂配置或不可識別，未計算。")
    else:
        L.append(f"去掉全部貼頂配置（{'、'.join(nc['removed'])}）後的合併斜率（G^L）：{cell(nc, True)}，se {f4(nc['se'])}。")
    L += ["", CEIL_NOTE + "。"]
    L += ["", "## M3 同側示範（C1）對獨立示範（C0），4 個成對配置：(2,8)、(4,4)、(2,16)、(4,8)", "",
          "Δ_C＝G_C1−G_C0，逐 seed 對 4 個配置取平均。pair 欄位用 norm_s_pair（兩種示範下不是同一把尺：同側示範多一個「兩臂同側通過」的條件）；arm 欄位用 norm_success。", "",
          "| 欄位 | ±δ_C | Δ_C^L 平均 [下, 上] | Δ_C^L se | Δ_C（主掃描）平均 [下, 上] |", "|---|---|---|---|---|"]
    for key in ("pair", "arm"):
        r = dc[key]
        L.append(f"| {key} | {r['delta']:.2f} | {sf(r['d'])} [{sf(r['lo'])}, {sf(r['hi'])}] | {f4(r['se'])} | "
                 f"{sf(r['main']['d'])} [{sf(r['main']['lo'])}, {sf(r['main']['hi'])}] |")
    L += ["", CODE_NOTE, ""]
    for key in ("pair", "arm"):
        tail = SAME_SIDE + (NOT_SAME_RULER if key == "pair" else "")
        L.append(f"{RULE_LINE}{dc[key]['cat']}（Δ_C^L，{key}，±{dc[key]['delta']:.2f}）{tail}。")
        L.append("")
        L.append(f"{RULE_LINE}{dc[key]['main']['cat']}（Δ_C，主掃描，{key}，±{dc[key]['delta']:.2f}，對照）{tail}。")
        L.append("")
    L += ["AUC 在兩種示範間的差（同側減獨立；逐 seed、4 個配置平均）與同側示範下的 FM 水準：", "",
          f"| 欄位 | AUC_MIP-L 差 | AUC_MIP 差 | AUC_FM 差（{FM_DIFF_NOTE}） | 同側示範下 AUC_FM（4 配置平均） | ≥ 0.95 |", "|---|---|---|---|---|---|"]
    for key in ("pair", "arm"):
        r = dc[key]
        L.append(f"| {key}{NOT_SAME_RULER if key == 'pair' else ''} | {cell(r['mip_L_diff'], True)} | {cell(r['mip_diff'], True)} | {cell(r['fm_diff'], True)} | {cell(r['fm_c1_level']['auc'])} | "
                 f"{yn(r['fm_c1_level']['ge_ceil'])} |")
    L += ["", "## M4 隨 n 的變化（獨立示範；各 n 的 12 seeds 平均 norm_success，不截斷）", "",
          "| 配置 (N,k) | MIP-L n=50 | n=200 | n=800 | n=3200 | MIP n=50 | n=200 | n=800 | n=3200 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in nt["per_config"].items():
        N, kk = k.split("x")
        L.append(f"| ({N},{kk}){star(r['ceil'])} | " + " | ".join(f4(r["mip_L"][str(n)]) for n in NS) + " | " + " | ".join(f4(r["mip"][str(n)]) for n in NS) + " |")
    L += ["", f"n=3200 的平均低於 n=800 的配置數：MIP-L {nt['count_3200_lt_800']}／{nt['n_configs']}；MIP（主掃描）{nt['count_3200_lt_800_mip']}／{nt['n_configs']}。", "",
          "## M5 形狀（用 G^L；另列 G（主掃描）對照）", "",
          "step_1to2＝N=2 配置減 N=1 配置；slope_ge2 只用該區塊 N≥2 的配置（D=8 只有 N=2、4 兩點，斜率＝(G4−G2)/ln 2）。合併列的 step_1to2 為三個區塊的逐 seed 平均，"
          "slope_ge2 為 8 個 N≥2 配置、每個 D 一個截距、共同斜率。", "",
          "| 區塊 | step_1to2（G^L） | step_1to2（G） | slope_ge2（G^L） | slope_ge2（G） | 貼頂配置 |", "|---|---|---|---|---|---|"]
    for k, r in sh.items():
        name = f"D={k}" if k != "pooled" else "合併（8 個 N≥2 配置）"
        cc = "、".join(f"{x}★" for x in r["ceil_note"]["configs"]) or "無"
        L.append(f"| {name} | {cell(r['step_1to2_L'], True)} | {cell(r['step_1to2_main'], True)} | {cell(r['slope_ge2_L'], True)} | {cell(r['slope_ge2_main'], True)} | {cc} |")
    L += ["", CEIL_NOTE + "；含貼頂配置的 step_1to2 與 slope_ge2 同理。", "", footer]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- inputs / main
def _file_id(p, base, kind):
    b = Path(p).read_bytes()
    try:
        rel = Path(p).relative_to(base).as_posix()
    except ValueError:
        rel = f"{kind}/{Path(p).name}"
    return dict(path=rel, kind=kind, rows=sum(1 for ln in b.decode().splitlines() if ln.strip()), sha256=hashlib.sha256(b).hexdigest())


def input_files(results, capmatch, tags, call_files):
    out = [dict(f, kind=f["path"].split("/")[0]) for f in main_input_files(results)]
    cap = Path(capmatch)
    base = Path(results)
    for t in tags:
        p = cap / f"{t}.jsonl"
        if p.is_file():
            out.append(_file_id(p, base, "capmatch"))
    for p in call_files:
        try:
            rel = Path(p).relative_to(ROOT).as_posix()
        except ValueError:
            rel = f"calls/{Path(p).name}"
        b = Path(p).read_bytes()
        out.append(dict(path=rel, kind="calls", rows=sum(1 for ln in b.decode().splitlines() if ln.strip() and not ln.lstrip().startswith("#")),
                        sha256=hashlib.sha256(b).hexdigest()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(ROOT / "results" / "narm"))
    ap.add_argument("--capmatch", default=None, help="default: <results>/capmatch")
    ap.add_argument("--out", default=str(ROOT / "results" / "narm" / "capmatch_describe" / "capmatch_describe.md"))
    a = ap.parse_args(argv)
    from dpm import provenance
    cap = a.capmatch or str(Path(a.results) / "capmatch")
    md = Path(a.out)
    for stale in (md, md.with_suffix(".json")):          # no old output may survive any failure below
        stale.unlink(missing_ok=True)
    out = build(a.results, cap)
    tags, _, call_files = call_tags()
    out["inputs"] = input_files(a.results, cap, tags, call_files)
    out["provenance"] = {k: v for k, v in provenance.capture().items()}
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(out, provenance.footer()))
    md.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {md} and {md.with_suffix('.json')}; integrity_failures={len(out['integrity_failures'])}")
    return 1 if out["integrity_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
