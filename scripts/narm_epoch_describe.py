"""narm epoch sensitivity analysis (docs/narm/tierB_addendum_4.md; calls: docs/narm/calls/epoch_*.txt).

Pre-specified sensitivity analysis (decided after the main analysis AND after the addendum-3 results): MIP is re-run ONLY at n = 3200, ONLY on the 11
independent-demonstration (C0) configs, with width 512 and 96,000 steps (= 24,000 x 3200/800, the same number of epochs as the main sweep's MIP at
n = 800, for that one point only; this is MIP-E: the n = 3200 MIP retrained for the same number of epochs as at n = 800).  Everything else is taken from the main sweep: FM (all n) and MIP at n = 50, 200, 800 (width 512, 24,000 steps) from
results/narm/main.  The C1 (same-side) cells are NOT re-run.  FM is not re-run.  Same seeds and the same demonstrations as the main sweep, so this is not an
independent replication, and it is not a fixed-epoch design at every n (only the n = 3200 point changes).  It replaces no registered judgement (B1, C3).
Every interval is the 95% t interval over the S = 12 per-seed values (analyze_narm.t_ci, widen = 1.0).  Definitions come from the frozen
scripts/analyze_narm.py, from scripts/narm_posthoc_describe.py and from scripts/narm_capmatch_describe.py (theta_block, check_pairing, check_call_content,
load_main_slim); nothing is re-implemented.

  M1 n_trend   : per C0 config, seed-mean norm_success (not truncated) of MIP at n=800, MIP at n=3200 (main sweep) and MIP-E at n=3200; the per-seed
                 differences MIP-E(3200) - MIP(800) and MIP-E(3200) - MIP(3200) with 95% t intervals; the number of configs whose seed mean at n=3200 is
                 strictly lower than at n=800 (MIP-E and, for comparison, the main-sweep MIP).
  M2 G^E       : AUC_MIP^E (the main-sweep MIP at n=50, 200, 800 plus MIP-E at n=3200, clipped to [0,1], frozen auc over NS), G^E = AUC_FM - AUC_MIP^E,
                 G = AUC_FM - AUC_MIP, per config and per seed; theta^E (pooled and the three D blocks), B1, the class the registered rule returns, theta^E
                 without the ceiling configs; G^E - G per config.
  M2b n=3200   : the gap at the n = 3200 point itself, per seed with clipped success rates: FM(3200) - MIP-E(3200) and FM(3200) - MIP(3200), their
                 difference, per config and averaged over the 11 configs per seed; G^E - G is exactly 1/6 of that difference.

  python scripts/narm_epoch_describe.py [--results results/narm] [--epoch results/narm/capmatch_epoch] [--out results/narm/epoch_describe/epoch_describe.md]

Writes <out> (markdown) and the same stem + .json, each with provenance (git sha, dirty flag, argv); the json also lists every input file (path, rows, sha256).
Old outputs are deleted first.  Any integrity failure -> only the failure list is written (no table, no number) and the exit code is 1.
Pure numpy / scipy; no GPU.  Reads results/narm/main, results/narm/c1 (integrity only) and the epoch directory (never anything else).
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_narm import (C0_CONFIGS, CEIL, DELTA_THETA, NS, Levels, auc, block_of, clip01, finite, level_tables, theta_series)  # noqa: E402
from narm_capmatch_describe import (B1_CAT, RULE_LINE, CODE_NOTE, PAIR_KEYS, check_call_content, check_pairing, load_main_slim,  # noqa: E402
                                    theta_block)
from narm_posthoc_describe import (FM, MIP, S, SEEDS, SHA_PREFIX, check_integrity as check_main_integrity, ci3, ci4, f4,  # noqa: E402
                                   input_files as main_input_files, label)

CALLS_DIR = ROOT / "docs" / "narm" / "calls"
CALLS_GLOB = "epoch_*.txt"
N_TAGS = 4
N_EP = 3200
EP_ROWS = len(C0_CONFIGS) * S                      # 11 configs x 12 seeds = 132
EXPECT = dict(method="MIP", width=512, steps=96000, act_norm="minmax", lr=1e-3, device="cuda", torch_version="2.14.1+cu130", coupling="C0",
              n_demos=N_EP, eval_eps=300, T=60, bar_half=0.16, rho_train=0.017, rho_eval=0.017, n_chunks=192000)
EP_KEEP = ("method", "width", "steps", "act_norm", "lr", "device", "torch_version", "coupling", "n_arms", "n_links", "n_demos", "seed_idx",
           "eval_eps", "T", "bar_half", "rho_train", "rho_eval", "n_chunks",
           "norm_success", "git_sha", "git_dirty") + PAIR_KEYS
N_LOW = 800

STATEMENT = ("事先寫定的敏感度分析（在主分析與附錄 3 的結果之後才決定做）：只重跑 MIP、只跑 n＝3200、只跑獨立示範（C0）的 11 個配置，"
             "寬 512、96,000 步（＝24,000×3200/800：n＝3200 的 MIP 以與 n＝800 相同的 epoch 數重訓，只改這一個點；識別字 MIP-E）。"
             "n＝50、200、800 的 MIP 與全部 FM 取自主掃描；"
             "同樣的種子與示範，FM 沒有重跑，所以不是獨立重複實驗。只改 MIP 在 n＝3200 的一個點，不是每個 n 都固定 epoch，也不是兩邊都調到最佳；"
             "n＝3200 的點用了 4 倍的訓練步數（計算量不同）；學習率餘弦排程隨總步數整段拉長（不是接續訓練），批次大小與 EMA 衰減不隨步數縮放。"
             "同側示範（C1）沒有重跑。不取代、不改變已登記的判定（B1、C3）。"
             "區間是 12 個 seed 的 95% t 區間，量的是 seed 間的變動，不是跨實驗的重複性。")
CEIL_NOTE = "貼頂配置的 G 被 1−AUC_MIP 封頂；G^E 被 1−AUC_MIP^E 封頂（上限見 M2 表最後一欄），不讀成 FM 優勢的變化"
GAP_NOTE = "n＝3200 這一點本身的差距（M2b）只描述這一個點；G^E−G 恰為該點差距變化的 1/6；貼頂配置的差距被 1−MIP-E(3200) 封頂，不讀成 FM 優勢的變化"
N3200_NOTE = "AUC 的權重是 (1, 2, 2, 1)/6，n＝3200 的點占 1/6；其餘三個 n 的 MIP 與 FM 沒有改變"


# ---------------------------------------------------------------- reading
def call_specs(calls_dir=None):
    """({tag: dict(coupling, configs, n_demos, seeds)}, tags in call order, problems, call files) read from the call files."""
    calls_dir = Path(calls_dir or CALLS_DIR)
    specs, tags, P, files = {}, [], [], sorted(calls_dir.glob(CALLS_GLOB))
    if not files:
        P.append(f"找不到呼叫檔 {calls_dir}/{CALLS_GLOB}")
    for p in files:
        for ln in p.read_text().splitlines():
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            m = re.search(r"--tag\s+(\S+)", ln)
            if m:
                tags.append(m.group(1))
            tok = ln.split()
            kv = {tok[i]: tok[i + 1] for i in range(len(tok) - 1) if tok[i].startswith("--")}
            try:
                s0 = int(kv["--seed_start"])
                specs[kv["--tag"]] = dict(coupling=kv["--coupling"], configs={tuple(int(x) for x in s.split("x")) for s in kv["--configs"].split(",")},
                                          n_demos={int(x) for x in kv["--n_demos"].split(",")}, seeds=set(range(s0, s0 + int(kv["--seeds"]))))
            except (KeyError, ValueError):
                P.append(f"呼叫檔 {p.name} 有一行無法解析 --tag／--coupling／--configs／--n_demos／--seeds／--seed_start")
    if len(tags) != N_TAGS or len(set(tags)) != len(tags):
        P.append(f"呼叫檔裡的 tag 應為 {N_TAGS} 個且不重複，實得 {len(tags)} 個（不重複 {len(set(tags))}）")
    return specs, tags, P, files


def load_epoch(epdir, tags):
    """(rows, problems): rows of the whitelisted files only ({tag}.jsonl); entries outside the whitelist are reported and not read."""
    epdir = Path(epdir)
    P, rows = [], []
    if not epdir.is_dir():
        return rows, [f"epoch 目錄不存在：{epdir}"]
    allowed, names = {f"{t}.jsonl" for t in tags}, set()
    for p in sorted(epdir.iterdir()):
        if p.is_dir() or p.name not in allowed:
            P.append(f"epoch 目錄下有白名單以外的項目 {p.name}")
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
            r = {k: r[k] for k in EP_KEEP if k in r}
            r["_file"] = p.name
            rows.append(r)
    for t in tags:
        if f"{t}.jsonl" not in names:
            P.append(f"epoch 缺檔 {t}.jsonl")
    return rows, P


# ---------------------------------------------------------------- integrity
def _is_num_eq(v, want):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == want


def check_epoch(rows, main, specs=None):
    P = []
    if len(rows) != EP_ROWS:
        P.append(f"epoch: 列數 {len(rows)} 不等於 {EP_ROWS}")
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
            ok = (isinstance(r[k], str) and r[k] == want) if isinstance(want, str) else _is_num_eq(r[k], want)
            badfield[k] += not ok
        nonfin += not finite(r.get("norm_success"))
    want = {("C0", c[0], c[1], N_EP, s) for c in C0_CONFIGS for s in range(S)}
    dup, miss, extra = [k for k, c in cnt.items() if c > 1], want - set(cnt), set(cnt) - want
    if lack:
        P.append(f"epoch: {lack} 列缺必要欄位")
    if dirty:
        P.append(f"epoch: {dirty} 列 git_dirty 不是布林 False")
    if badsha:
        P.append(f"epoch: {badsha} 列 git_sha 不以 {SHA_PREFIX} 開頭")
    for k, nbad in badfield.items():
        if nbad:
            P.append(f"epoch: {nbad} 列的 {k} 不是 {EXPECT[k]!r}")
    if nonfin:
        P.append(f"epoch: {nonfin} 列的 norm_success 不是有限數值")
    if dup:
        P.append(f"epoch: 重複的格 {len(dup)} 個")
    if miss:
        P.append(f"epoch: 缺 (配置, n=3200, seed) 格 {len(miss)} 個")
    if extra:
        P.append(f"epoch: 多餘的格 {len(extra)} 個（超出 seed_idx 0–{S - 1}、n＝{N_EP} 或 C0 的 11 個配置）")
    P += check_pairing(rows, main)
    if specs is not None:
        P += check_call_content(rows, specs)
    return P


# ---------------------------------------------------------------- numerics
def auc_mip_E(L, LE, c):
    """per-seed AUC (frozen auc, NS) of MIP with the n=3200 point replaced by MIP-E (main-sweep MIP at the other three n)."""
    Y = np.array([clip01(L.vec("main", "", MIP, c, n, "norm_success", SEEDS)) for n in NS[:-1]]
                 + [clip01(LE.vec("main", "", MIP, c, N_EP, "norm_success", SEEDS))])
    return np.array([auc(NS, Y[:, i]) for i in range(S)])


def auc_arr(L, method, c):
    Y = np.array([clip01(L.vec("main", "", method, c, n, "norm_success", SEEDS)) for n in NS])
    return np.array([auc(NS, Y[:, i]) for i in range(S)])


def compute(main, ep_rows):
    L = Levels(main)
    LE = Levels({"main": [dict(r, _variant="", _family="main") for r in ep_rows]})
    tab = level_tables(L, S)
    ceil = {c: bool(tab[c]["fm4"] >= CEIL) for c in C0_CONFIGS}
    AF = {c: auc_arr(L, FM, c) for c in C0_CONFIGS}
    AM = {c: auc_arr(L, MIP, c) for c in C0_CONFIGS}
    AE = {c: auc_mip_E(L, LE, c) for c in C0_CONFIGS}
    GE = {c: AF[c] - AE[c] for c in C0_CONFIGS}
    G = {c: AF[c] - AM[c] for c in C0_CONFIGS}

    g3 = {}
    for c in C0_CONFIGS:                                  # the n=3200 point itself, per seed, clipped like the AUC input
        f3 = clip01(L.vec("main", "", FM, c, N_EP, "norm_success", SEEDS))
        m3 = clip01(L.vec("main", "", MIP, c, N_EP, "norm_success", SEEDS))
        e3 = clip01(LE.vec("main", "", MIP, c, N_EP, "norm_success", SEEDS))
        g3[c] = dict(E=f3 - e3, main=f3 - m3, change=(f3 - e3) - (f3 - m3))
    trend, per_config = {}, {}
    for c in C0_CONFIGS:
        m800 = L.vec("main", "", MIP, c, N_LOW, "norm_success", SEEDS)
        m3200 = L.vec("main", "", MIP, c, N_EP, "norm_success", SEEDS)
        e3200 = LE.vec("main", "", MIP, c, N_EP, "norm_success", SEEDS)
        trend[label(c)] = dict(ceil=ceil[c], mip_800=float(m800.mean()), mip_3200=float(m3200.mean()), mip_E_3200=float(e3200.mean()),
                               diff_E_800=ci4(e3200 - m800), diff_E_3200=ci4(e3200 - m3200),
                               lt800_E=bool(e3200.mean() < m800.mean()), lt800_mip=bool(m3200.mean() < m800.mean()))
        per_config[label(c)] = dict(N=c[0], k=c[1], D=block_of(c), G_E=ci4(GE[c]), G=ci4(G[c]), G_E_minus_G=ci4(GE[c] - G[c]), auc_fm=ci3(AF[c]),
                                    auc_mip=ci3(AM[c]), auc_mip_E=ci3(AE[c]), ceil=ceil[c], bound_E=float(1.0 - AE[c].mean()),
                                    gap3200_E=ci4(g3[c]["E"]), gap3200=ci4(g3[c]["main"]), gap3200_change=ci4(g3[c]["change"]))
    n_trend = dict(per_config=trend, n_configs=len(trend), count_3200_lt_800_E=sum(v["lt800_E"] for v in trend.values()),
                   count_3200_lt_800_mip=sum(v["lt800_mip"] for v in trend.values()))
    summary = dict(n_GE_lo_gt_0=sum(1 for v in per_config.values() if v["G_E"]["lo"] > 0),
                   GE_mean_min=min(v["G_E"]["mean"] for v in per_config.values()), GE_mean_max=max(v["G_E"]["mean"] for v in per_config.values()),
                   G_mean_min=min(v["G"]["mean"] for v in per_config.values()), G_mean_max=max(v["G"]["mean"] for v in per_config.values()),
                   gap3200_avg={k: ci4(np.mean([g3[c][k] for c in C0_CONFIGS], axis=0)) for k in ("E", "main", "change")})
    th_E, th_main = theta_block(GE), theta_block(G)
    kept = [c for c in C0_CONFIGS if not ceil[c]]
    no_ceil = None
    if any(ceil.values()):
        ts, _ = theta_series(GE, kept)
        if ts is not None:
            no_ceil = dict(ci4(ts), kept=[label(c) for c in kept], removed=[label(c) for c in C0_CONFIGS if ceil[c]])
    theta = dict(theta_E=th_E["theta"], blocks_E=th_E["blocks"], b1_E=th_E["b1"], cat_E=th_E["cat"], cat_E_classify3=th_E["cat_classify3"],
                 theta_main=th_main["theta"], blocks_main=th_main["blocks"], b1_main=th_main["b1"], cat_main=th_main["cat"],
                 cat_main_classify3=th_main["cat_classify3"], theta_E_no_ceil=no_ceil, delta_theta=DELTA_THETA)
    meta = dict(status="pre-specified sensitivity analysis (MIP-E: width 512, 96000 steps, n=3200 only, C0 only); not independent; only one n changed; "
                       "not equal compute; replaces no registered judgement",
                S=S, ns=list(NS), interval="95% t over 12 per-seed values", ceil_threshold=CEIL, delta_theta=DELTA_THETA,
                ceil_configs=[label(c) for c in C0_CONFIGS if ceil[c]])
    return dict(meta=meta, n_trend=n_trend, per_config=per_config, summary=summary, theta=theta)


def build(results, epoch, calls_dir=None):
    specs, tags, problems, _ = call_specs(calls_dir)
    main, unexpected = load_main_slim(results)
    ep_rows, ep_problems = load_epoch(epoch, tags)
    fails = list(problems) + check_main_integrity(main, unexpected) + ep_problems
    if not ep_problems:
        fails += check_epoch(ep_rows, main, specs)
    out = dict(integrity_failures=fails, n_trend=None, per_config=None, summary=None, theta=None)
    if not fails:
        out.update(compute(main, ep_rows))
    return out


# ---------------------------------------------------------------- rendering
def sf(x):
    return f"{x:+.4f}"


def cell(c, signed=False):
    return f"{sf(c['mean'])} [{sf(c['lo'])}, {sf(c['hi'])}]" if signed else f"{f4(c['mean'])} [{f4(c['lo'])}, {f4(c['hi'])}]"


def render(out, footer):
    if out["integrity_failures"]:
        return "\n".join(["完整性失敗：" + "；".join(out["integrity_failures"]), "", "（未印任何表）", "", footer]) + "\n"
    nt, pc, sm, th = out["n_trend"], out["per_config"], out["summary"], out["theta"]
    star = lambda cf: "★" if cf else ""
    yn = lambda b: "是" if b else "否"
    L = ["# narm epoch：MIP 在 n＝3200 用 96,000 步（MIP-E）", "", "> " + STATEMENT, "",
         "★＝貼頂配置（主掃描 FM 四個 n 的 seed 平均成功率再平均 ≥ 0.95）。AUC_MIP^E＝主掃描 MIP 在 n＝50、200、800 的值加上 MIP-E 在 n＝3200 的值（成功率先截到 [0,1]）。"
         "G^E＝AUC_FM−AUC_MIP^E，G＝AUC_FM−AUC_MIP，皆逐 seed 計算。方括號為 95% t 區間，se 為逐 seed 值的標準誤。" + N3200_NOTE + "。", "",
         "## M1 n＝3200 對 n＝800（獨立示範，C0；12 seeds 平均 norm_success，不截斷）", "",
         "| 配置 (N,k) | MIP n=800 | MIP n=3200 | MIP-E n=3200 | MIP-E − MIP(n=800) 平均 [下, 上] | MIP-E − MIP(n=3200) 平均 [下, 上] | 3200 低於 800（MIP-E） | 3200 低於 800（MIP） |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in nt["per_config"].items():
        N, kk = k.split("x")
        L.append(f"| ({N},{kk}){star(r['ceil'])} | {f4(r['mip_800'])} | {f4(r['mip_3200'])} | {f4(r['mip_E_3200'])} | {cell(r['diff_E_800'], True)} | "
                 f"{cell(r['diff_E_3200'], True)} | {yn(r['lt800_E'])} | {yn(r['lt800_mip'])} |")
    L += ["", f"n=3200 的平均低於 n=800 的配置數：MIP-E {nt['count_3200_lt_800_E']}／{nt['n_configs']}；MIP（主掃描）{nt['count_3200_lt_800_mip']}／{nt['n_configs']}。", "",
          "## M2 G^E（獨立示範，C0；norm_success；n＝50、200、800、3200）", "",
          "| 配置 (N,k) | D | G^E 平均 [下, 上] | G^E se | G 平均 [下, 上] | G^E − G 平均 [下, 上] | AUC_FM 平均 [下, 上] | AUC_MIP 平均 [下, 上] | AUC_MIP^E 平均 [下, 上] | 1−AUC_MIP^E |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in pc.items():
        L.append(f"| ({r['N']},{r['k']}){star(r['ceil'])} | {r['D']} | {cell(r['G_E'], True)} | {f4(r['G_E']['se'])} | {cell(r['G'], True)} | "
                 f"{cell(r['G_E_minus_G'], True)} | {cell(r['auc_fm'])} | {cell(r['auc_mip'])} | {cell(r['auc_mip_E'])} | {f4(r['bound_E'])} |")
    L += ["", f"彙總：G^E 的區間下界大於 0 的配置數 {sm['n_GE_lo_gt_0']}／11；G^E 的平均值最小 {sf(sm['GE_mean_min'])}、最大 {sf(sm['GE_mean_max'])}；"
          f"G 的平均值最小 {sf(sm['G_mean_min'])}、最大 {sf(sm['G_mean_max'])}。",
          "", CEIL_NOTE + "。", "",
          "## M2b n＝3200 這一點本身的差距（獨立示範，C0；成功率先截到 [0,1]，逐 seed 計算）", "",
          "| 配置 (N,k) | FM(3200) − MIP-E(3200) 平均 [下, 上] | FM(3200) − MIP(3200) 平均 [下, 上] | 差距的變化（前者減後者）平均 [下, 上] |", "|---|---|---|---|"]
    for k, r in pc.items():
        L.append(f"| ({r['N']},{r['k']}){star(r['ceil'])} | {cell(r['gap3200_E'], True)} | {cell(r['gap3200'], True)} | {cell(r['gap3200_change'], True)} |")
    ga = sm["gap3200_avg"]
    L.append(f"| 11 個配置平均（逐 seed 先平均再取區間） | {cell(ga['E'], True)} | {cell(ga['main'], True)} | {cell(ga['change'], True)} |")
    L += ["", GAP_NOTE + "。", "",
          "## M2 續：G 對 ln N 的斜率（固定 D 模型，每個 D 一個截距；與凍結分析相同的權重）", "",
          "| 範圍 | 斜率（G^E）平均 [下, 上] | 區間排除 0 | 斜率（G，主掃描）平均 [下, 上] | 區間排除 0 |", "|---|---|---|---|---|"]
    t_ex = lambda c: not (c["lo"] <= 0.0 <= c["hi"])
    L.append(f"| 合併（11 個配置） | {cell(th['theta_E'], True)} | {yn(t_ex(th['theta_E']))} | {cell(th['theta_main'], True)} | {yn(t_ex(th['theta_main']))} |")
    for D in (8, 16, 32):
        bl, bm = th["blocks_E"][str(D)], th["blocks_main"][str(D)]
        L.append(f"| D={D} | {cell(bl, True)} | {yn(bl['excludes_zero'])} | {cell(bm, True)} | {yn(bm['excludes_zero'])} |")
    L += ["", f"任兩個區間排除 0 的區塊斜率符號相反：G^E {yn(th['b1_E'])}；G {yn(th['b1_main'])}。", "", CODE_NOTE, "",
          f"{RULE_LINE}{th['cat_E']}（G^E；δ_θ＝{DELTA_THETA:g}）。", "", f"{RULE_LINE}{th['cat_main']}（G，主掃描，對照）。", ""]
    nc = th["theta_E_no_ceil"]
    if nc is None:
        L.append("去掉全部貼頂配置後的合併斜率（G^E）：無貼頂配置或不可識別，未計算。")
    else:
        L.append(f"去掉全部貼頂配置（{'、'.join(nc['removed'])}）後的合併斜率（G^E）：{cell(nc, True)}，se {f4(nc['se'])}。")
    L += ["", CEIL_NOTE + "。", "", footer]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- inputs / main
def input_files(results, epoch, tags, call_files):
    out = [dict(f, kind=f["path"].split("/")[0]) for f in main_input_files(results)]
    for t in tags:
        p = Path(epoch) / f"{t}.jsonl"
        if p.is_file():
            b = p.read_bytes()
            out.append(dict(path=f"capmatch_epoch/{p.name}", kind="epoch", rows=sum(1 for ln in b.decode().splitlines() if ln.strip()),
                            sha256=hashlib.sha256(b).hexdigest()))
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
    ap.add_argument("--epoch", default=None, help="default: <results>/capmatch_epoch")
    ap.add_argument("--out", default=str(ROOT / "results" / "narm" / "epoch_describe" / "epoch_describe.md"))
    a = ap.parse_args(argv)
    from dpm import provenance
    ep = a.epoch or str(Path(a.results) / "capmatch_epoch")
    md = Path(a.out)
    for stale in (md, md.with_suffix(".json")):          # no old output may survive any failure below
        stale.unlink(missing_ok=True)
    out = build(a.results, ep)
    _, tags, _, call_files = call_specs()
    out["inputs"] = input_files(a.results, ep, tags, call_files)
    out["provenance"] = {k: v for k, v in provenance.capture().items()}
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(out, provenance.footer()))
    md.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {md} and {md.with_suffix('.json')}; integrity_failures={len(out['integrity_failures'])}")
    return 1 if out["integrity_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
