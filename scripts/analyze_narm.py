"""narm analysis (docs/ANALYSIS_PLAN_narm.md): integrity (N1-N4), AUC / G, theta_FE, t intervals, four-way class, B1 / B2 / LOF,
18 deletion subsets, ceiling flags, Delta_C (s_pair and s_arm), S1, S2 (r), K lines, and the report / summary.

Everything the report may say comes from the sentence templates TEMPLATES below (identical text is in the plan, section 9; tests check this
fragment by fragment).  No rule is defined anywhere else.  A slot no rule covers prints RULE_UNCOVERED (tests enumerate every combination and
require that this never happens).  Nothing here changes the plan; where the plan is silent the most conservative reading is used and the
comment carries PLAN-GAP.

usage: .venv/bin/python scripts/analyze_narm.py [--selftest] --S 12 --tuned "FlowMatching:zscore,512,24000;MIP:minmax,256,24000"
           --pinned-prerun SHA --pinned-frozen SHA --gates results/narm/gates.json [--registry docs/experiments.tsv] [--out results/narm]
  --selftest : plan section 14 item 2 (1)-(6); reads results/s1 (first platform) only, NO results/narm file.
  default    : selftest -> integrity -> analysis -> narm_report.md, narm_summary.json.
Only results/narm/{main,c1,s1,s2}/*.jsonl can be read (plan 13.6); anything else inside those directories is an N1 problem.
"""
import argparse, csv, itertools, json, math, re, shlex, sys
from pathlib import Path
from string import Formatter

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import provenance  # noqa: E402

PLAN_MD = ROOT / "docs/ANALYSIS_PLAN_narm.md"
RES = ROOT / "results/narm"
FAMILIES = ("main", "c1", "s1", "s2")

# ================================================================== constants (plan 3-8)
RHO0 = 0.017
SIGMA = {2: 0.02062, 4: 0.01651, 8: 0.01247, 16: 0.00910, 32: 0.00654}          # plan 3.1 table
NS = (50, 200, 800, 3200)
METHODS = ("FlowMatching", "MIP")
C0_CONFIGS = [(1, 8), (2, 4), (4, 2), (1, 16), (2, 8), (4, 4), (8, 2), (1, 32), (2, 16), (4, 8), (8, 4)]   # plan 4.2
C1_CONFIGS = [(2, 8), (4, 4), (2, 16), (4, 8)]
S1_CONFIGS = [(4, 4), (2, 16), (4, 8), (8, 4)]
S1_NS = (200, 800)
S2_CONFIGS = [(4, 4), (2, 4)]
S2_SEEDS = 8
S1_SEEDS = 4
D32_CONFIGS = [(2, 16), (4, 8), (8, 4)]                                             # b_cap points
BLOCKS = (8, 16, 32)
DELTA_THETA, DELTA_C, DELTA_C_ARM = 0.04, 0.10, 0.06
CEIL = 0.95
TAU_S1 = 2.4
SEED = 20261108
BOOT = 2000
TORCH_VERSION = "2.14.1+cu130"
BAR_HALF, T_HORIZON, EVAL_EPS, LR = 0.16, 60, 300, 1e-3
EXPERT_ARM_MIN, EXPERT_PAIR_MIN = 0.98, 0.95
SEED_BASES = {"main": (170000, 170500), "c1": (170000, 170500), "s1": (180000, 180500), "s2": (170000, 170500)}
DEMO_OFFSET = 100000
RULE_UNCOVERED = "規則未涵蓋"
SD_REF = dict(sd_G=0.065, S=12)

# family -> expected design (plan 4.2, 4.3, 8.2, 8.3, 13.5)
FAM = {
    "main": dict(coupling="C0", configs=C0_CONFIGS, ns=NS, nseed=None, variants=("",)),
    "c1": dict(coupling="C1", configs=C1_CONFIGS, ns=NS, nseed=None, variants=("",)),
    "s1": dict(coupling="C0", configs=S1_CONFIGS, ns=S1_NS, nseed=S1_SEEDS, variants=("width2", "steps2")),
    "s2": dict(coupling="C0", configs=S2_CONFIGS, ns=S1_NS, nseed=S2_SEEDS, variants=("nc1", "nc2")),
}

# ================================================================== sentence templates (plan 9; checked verbatim by tests)
TEMPLATES = {
    "N1": "完整性失敗：{item}。本分析不產生判讀。",
    "N2": "專家或訓練異常：{cell}。本分析不產生判讀。",
    "N3": "N=1 重現失敗：{item}，視為實作錯誤。",
    "N4": "本報告為中間版，不產生主判定句。",
    "H1": "θ_FE＝{theta}，95% t 區間 [{lo},{hi}]，落在 ±{delta} 內。在 ρ0＝0.017 與本設定下，同一總維度 D 內，FM 對 MIP 的優勢 G 隨臂數 N（等價地，隨每臂連桿數 k）的變化不超過 ±{delta}（每 ln N 單位）；本設計不支持『每臂結構 k』也不支持『臂數 N』本身造成變化。這不是 mode 結構的結論（C0 不量），也不外推到其他 ρ0。",
    "H5": "θ_FE＝{theta} [{lo},{hi}]，區間排除 0 但落在 ±{delta} 內：小於 δ_θ 的方向性效應，符號為{sign}（符號含義見 §2）。不寫機制。",
    "H2": "θ_FE＝{theta} [{lo},{hi}]，區間排除 0 且超出 ±{delta}。同一 D 內，每臂連桿數 k 越大、G 越低（N 越大 G 越高）：下降與每臂結構（表面 D、零空間占比、每臂 chunk 維度；三者不分離）有關，不只是總維度。不寫『根因是表面 D』。",
    "H3": "θ_FE＝{theta} [{lo},{hi}]，區間排除 0 且超出 ±{delta}。同一 D 內，臂數 N 越多、G 越低：下降與 N 份子問題共用網路（容量稀釋）、無關輸入占比、聯合輸出有關；不是 mode 數。S1 可部分分離容量。不寫『臂數造成』『mode 數造成』。",
    "H4": "θ_FE＝{theta} [{lo},{hi}]：資料不足以區分等價與有方向。不推機制。",
    "B1": "區塊 {blocks} 中至少兩個各自有方向而符號相反：整體不能判定（符號依 D 而異）。不推機制。",
    "B2": "區塊同質性 Q＝{Q}（χ²(2)，p＝{p}）<0.05：θ 隨 D 而異（θ_8＝{a}，θ_16＝{b}，θ_32＝{c}）；上句的機制子句改為『依 D 而異，合併 θ 不代表任一區塊』。",
    "L1": "LOF F＝{F}（p＝{p}）：θ 為區塊內平均斜率；θ_D 見表。主判定不降級。",
    "R1": "等價結論對全部 {m} 個可識別的刪除子集強健（最大 |θ̂_子集|＝{x}，子集 {name}）。",
    "R2": "等價結論依賴 {subsets}：這些子集的 θ̂＝{vals} 在 ±{delta} 之外。",
    "R3": "方向結論對全部可識別的刪除子集強健。",
    "R4": "方向結論依賴 {subsets}：{vals}。",
    "R5": "子集 {name} 不可識別（{reason}）。",
    "T0": "沒有配置的 FM s̃_arm（四個 n、全部 seeds 平均，截斷後）≥0.95。",
    "T1": "貼頂配置（FM s̃_arm≥0.95）：{configs}。天花板使這些格的 G 不能高於 1−AUC_MIP（{bound}）。偏誤方向（推論，只計貼頂配置的 FM 側）：w_c {wdir}，這部分使 θ̂ 偏{bias}；未計入的部分：未標記配置中 FM s̃≥0.95 的格 {m} 個、MIP s̃≥0.95 的格 {mp} 個，整體方向不保證。去掉全部貼頂配置後 θ̂＝{x} [{lo},{hi}]（{ident}）。貼頂格的 G 不得解讀為『FM 優勢小』。",
    "T2": "D=8 區塊全部貼頂，去掉貼頂配置後只剩 D∈{{16,32}}（SE 係數＝{c}，由實際子集的權重算出）；本主判定在 D=8 區塊的資訊受天花板壓縮。",
    "T3": "附表（FM、MIP、G、上限、G／上限、≥0.95 標記）。",
    "C1": "在同側規則下、±0.10（s_pair 尺度）內，C1 與 C0 的 FM−MIP 優勢無可偵測差異（Δ_C＝{d} [{lo},{hi}]）。這不是『mode 結構不影響 G』：0.10 約為 G 的一半，s_pair 只檢相鄰對，不檢全鏈。",
    "C2": "在同側規則下，C1 的 FM 優勢高於 C0（Δ_C＝{d} [{lo},{hi}]）：FM 比 MIP 更能維持相鄰臂同側，或逐臂學習在同側示範下更有利。不寫『mode 結構造成』。",
    "C3": "在同側規則下，C1 的 FM 優勢低於 C0（Δ_C＝{d} [{lo},{hi}]）。不寫『FM 不會協調』（未檢全鏈）。",
    "C6": "在同側規則下，Δ_C＝{d} [{lo},{hi}]：區間排除 0 但落在 ±0.10 內，是小於 δ_C 的方向性差異。不寫機制。",
    "C4": "Δ_C＝{d} [{lo},{hi}]：資料不足以區分。{power}",
    "C5": "s_arm 版：Δ_C(s̃_arm)＝{d} [{lo},{hi}]，{rel}；{path}（推論）。",
    "S1a": "S1 未偵測到容量或步數敏感（最小可偵測的容量斜率≈0.07，推論）；這不排除 δ_θ 量級（N 乘 4 變動 0.055）的容量稀釋。",
    "S1b": "設定敏感：{cells}（{m}/32 個比較；虛無下至少一個觸發的機率約 0.41，推論）。本計畫不算變體版 θ。",
    "S1c": "D=32 的容量反應隨 N 變化（b_cap＝{b} ± {se}）：θ 的解讀須納入容量稀釋成分。",
    "S2a": "無作用擾動的噪音比 r＝{r}，在預期範圍內。",
    "S2b": "噪音比 r＝{r}>1.4：所有 CI 半寬已乘 {r}。",
    "S2c": "噪音比 r＝{r}<0.7：噪音低於預期，不縮小 CI。",
    "K": "K{n}：{res}，{num}",
    "K6": "R_pool（N=2／4／8）＝{rpool}，{inrange}範圍內；{note}",
}
# slot fillers that are themselves plan text (checked verbatim by tests)
POWER_PARTS = ("C1 與 C0 同分布時，每 seed Δ_C 的 sd 0.069–0.073，SE（S＝12，×1.2）0.022–0.025；δ_C＝0.10 時等價檢定力 0.90（情境 B）～0.93（情境 A）；",
               "C1 比 C0 吵 1.4 倍的壓力情境只有 0.51")                   # two verbatim pieces of plan 8.1 (the plan bolds the second one)
POWER_NOTE = "".join(POWER_PARTS)
C5_REL = {"dir": "同向有方向", "eq": "等價", "other": "其他"}
C5_PATH = {"dir": "路徑 (i)", "eq": "路徑 (ii)", "other": "不推機制"}
C5_PATH_EXPL = {"dir": "差異至少部分來自逐臂學習", "eq": "差異主要來自跨臂一致性", "other": "照實報，不推機制"}       # plan 8.1 wording, appended in section G only
PLAN_FILLERS = [*POWER_PARTS, *C5_PATH_EXPL.values()]
REPORT_SECTIONS = "ABCDEFGHIJKL"


def template_fragments(t):
    """literal parts of a template (the {slots} removed, {{ }} unescaped)."""
    out, cur = [], ""
    for lit, field, _, _ in Formatter().parse(t):
        cur += lit or ""
        if field is not None:                    # a real {slot}: close the fragment (escaped braces have field None and stay inside it)
            if cur:
                out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def normalise_plan_text(txt):
    return txt.replace("\\|", "|")


def plan_text():
    return normalise_plan_text(PLAN_MD.read_text()) if PLAN_MD.exists() else ""


def plan_section(txt, start, end=None):
    i = txt.index(start)
    j = txt.index(end, i + len(start)) if end else len(txt)
    return txt[i:j]


def template_in_plan(key, sec9=None):
    """every literal fragment of TEMPLATES[key] occurs in order on ONE line of plan section 9 (table row / paragraph)."""
    txt = plan_text()
    if sec9 is None:
        sec9 = plan_section(txt, "## 9. 判讀規則", "## 10.")
    frags = template_fragments(TEMPLATES[key])
    for line in sec9.splitlines():
        pos, ok = 0, True
        for fr in frags:
            k = line.find(fr, pos)
            if k < 0:
                ok = False
                break
            pos = k + len(fr)
        if ok:
            return True
    return False


# ================================================================== numerics
def clip01(x):
    return np.clip(np.asarray(x, float), 0.0, 1.0)


def auc(ns, ys):
    """plan 5: trapezoid of clipped y over log2 n divided by log2(max/min).  With NS this is (y50 + 2 y200 + 2 y800 + y3200) / 6."""
    x = np.log2(np.asarray(ns, float))
    return float(np.trapezoid(clip01(ys), x) / (x[-1] - x[0]))


def tcrit(df):
    return float(stats.t.ppf(0.975, df))


def t_ci(v, widen=1.0):
    """t interval over the S per-seed values; half width multiplied by `widen` (plan 8.3: r > 1.4)."""
    v = np.asarray(v, float)
    S = len(v)
    m = float(v.mean())
    se = float(v.std(ddof=1) / math.sqrt(S)) if S > 1 else float("nan")
    half = tcrit(S - 1) * se * widen
    return dict(mean=m, lo=m - half, hi=m + half, se=se, df=S - 1, half=half)


def classify3(lo, hi, delta):
    """plan 7.2, mutually exclusive: EQ (i) / SMALL (ii) / DIR (iii) / UNDET (iv).  (-delta, +delta) is an OPEN interval."""
    inside = (lo > -delta) and (hi < delta)
    zero_in = lo <= 0.0 <= hi
    if inside and zero_in:
        return "EQ"
    if inside:
        return "SMALL"
    if not zero_in:
        return "DIR"
    return "UNDET"


def lnN_weights(configs):
    """fixed-D model G = alpha_D + theta ln N (OLS) as weights: theta = sum_c w_c G_c.  Blocks with < 2 distinct N take no part.
    Returns ({config: w_c}, sum of squares).  sum of squares == 0 -> not identifiable."""
    blocks = {}
    for c in configs:
        blocks.setdefault(c[0] * c[1], []).append(c)
    ss = 0.0
    dev = {c: 0.0 for c in configs}
    for cs in blocks.values():
        if len({c[0] for c in cs}) < 2:
            continue
        lx = [math.log(c[0]) for c in cs]
        m = sum(lx) / len(lx)
        for c, l in zip(cs, lx):
            dev[c] = l - m
            ss += (l - m) ** 2
    if ss == 0.0:
        return dev, 0.0
    return {c: v / ss for c, v in dev.items()}, ss


def block_of(c):
    return c[0] * c[1]


def subset_defs(configs, ceil_configs):
    """plan 7.4: 17 rule subsets + (when there are ceiling configs) the 18th, data dependent one.  -> list of (name, kept configs, data_dep)."""
    out = [(f"去掉({c[0]},{c[1]})", [x for x in configs if x != c], False) for c in configs]
    out += [(f"去掉區塊D={d}", [x for x in configs if block_of(x) != d], False) for d in BLOCKS]
    out.append(("去掉k=2列", [x for x in configs if x[1] != 2], False))
    out.append(("去掉(1,32)（獨立項）", [x for x in configs if x != (1, 32)], False))        # PLAN-GAP: identical to the single-config subset (1,32); kept so that m = 17 / 18 as the plan counts
    out.append(("去掉N=8", [x for x in configs if x[0] != 8], False))
    if ceil_configs:
        out.append(("去掉全部貼頂配置", [x for x in configs if x not in set(ceil_configs)], True))
    return out


def theta_series(Gd, kept):
    """per-seed theta over the kept configs (Gd: config -> array[S]).  None when not identifiable."""
    w, ss = lnN_weights(kept)
    if ss == 0.0:
        return None, 0.0
    return sum(w[c] * np.asarray(Gd[c], float) for c in kept), ss


def lof_test(Gmat, configs):
    """plan 7.3: F = (RSS/df1) / (sigma2_within / S).  Gmat [S, nc]."""
    S, nc = Gmat.shape
    Gbar = Gmat.mean(0)
    Ds = sorted({block_of(c) for c in configs})
    X = np.column_stack([[math.log(c[0]) for c in configs]] + [[1.0 if block_of(c) == d else 0.0 for c in configs] for d in Ds])
    beta, *_ = np.linalg.lstsq(X, Gbar, rcond=None)
    rss = float(((Gbar - X @ beta) ** 2).sum())
    df1 = nc - (len(Ds) + 1)
    df2 = nc * (S - 1)
    s2w = float(((Gmat - Gbar) ** 2).sum() / df2)
    if df1 <= 0:
        return dict(F=float("nan"), p=float("nan"), df1=df1, df2=df2, rss=rss, s2w=s2w)
    if s2w == 0.0:
        F = float("inf") if rss > 1e-24 else 0.0
    else:
        F = (rss / df1) / (s2w / S)
    p = float(stats.f.sf(F, df1, df2)) if math.isfinite(F) else 0.0
    return dict(F=float(F), p=p, df1=df1, df2=df2, rss=rss, s2w=s2w)


def q_homogeneity(thetas, ses, th_hat):
    """plan 7.3 B2: Q = sum_D (theta_D - theta)^2 / SE_D^2, compared with chi2(2) (3 blocks).  SE_D == 0: infinite unless theta_D == theta."""
    q = 0.0
    for t, se in zip(thetas, ses):
        if se == 0.0:
            if abs(t - th_hat) > 1e-15:
                q = float("inf")
        else:
            q += (t - th_hat) ** 2 / se ** 2
    df = len(thetas) - 1
    p = float(stats.chi2.sf(q, df)) if math.isfinite(q) else 0.0
    return q, p


# ================================================================== reading / integrity (plan 9 N1-N4)
def variant_of(family, stem):
    if family == "s1":
        a, b = "width2" in stem, "steps2" in stem
        return "width2" if a and not b else "steps2" if b and not a else None
    if family == "s2":
        a, b = "nc1" in stem, "nc2" in stem
        return "nc1" if a and not b else "nc2" if b and not a else None
    return ""


def load_results(res_dir=RES):
    """{family: [rows]} from the whitelisted directories only, plus the list of unexpected entries inside them."""
    res_dir = Path(res_dir)
    data = {f: [] for f in FAMILIES}
    unexpected = []
    for f in FAMILIES:
        d = res_dir / f
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_dir() or p.suffix != ".jsonl":
                unexpected.append(f"{f}/{p.name}")
                continue
            v = variant_of(f, p.stem)
            for ln in p.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    r["_file"], r["_family"], r["_variant"] = p.name, f, v
                    data[f].append(r)
    return data, unexpected


def read_registry(path):
    """experiments.tsv -> {results_file basename: [argv tokens after run_s2.py / run_s1.py]}.  PLAN-GAP (plan 9 N1 / 13.2): the registered `command`
    is parsed with shlex after the runner name; the row's argv[1:] must equal it token for token."""
    reg = {}
    p = Path(path)
    if not p.exists():
        return None
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            cmd = (r.get("command") or "").replace("\\\n", " ")
            try:
                toks = shlex.split(cmd)
            except ValueError:
                continue
            idx = [i for i, t in enumerate(toks) if t.endswith(("run_s2.py", "run_s1.py"))]
            if idx:
                reg[Path(r["results_file"]).name] = toks[idx[0] + 1:]
    return reg


def sha_match(a, b):
    return bool(a) and bool(b) and len(a) >= 7 and len(b) >= 7 and (a.startswith(b) or b.startswith(a))



REQUIRED_KEYS = ("method", "n_arms", "n_links", "n_demos", "seed_idx", "norm_success", "expert_success", "final_loss", "eval_eps", "p_arm", "s_joint")


def argv_mismatch(r, reg):
    """None when the row's argv[1:] equals the registered command's tokens; else a short reason (plan 9 N1)."""
    if reg is None:
        return "登記表不可用"
    regd = reg.get(r.get("_file"))
    if regd is None:
        return "檔案未登記於 experiments.tsv"
    argv = r.get("argv")
    if not isinstance(argv, list) or argv[1:] != regd:
        return "argv 與 experiments.tsv 登記不同"
    return None


def provenance_problems(r, sha):
    """git_dirty must be False, git_sha must match the pinned commit, torch_version fixed (plan 9 N1)."""
    bad = []
    if r.get("git_dirty") is not False:
        bad.append("git_dirty")
    if not sha_match(r.get("git_sha"), sha):
        bad.append("git_sha 不在釘住集合")
    if r.get("torch_version") != TORCH_VERSION:
        bad.append("torch_version")
    return bad


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)



def parse_tuned(s):
    """'FlowMatching:zscore,512,24000;MIP:minmax,256,24000' -> {method: dict(act_norm, width, steps)}"""
    out = {}
    for part in s.split(";"):
        m, _, v = part.partition(":")
        a, w, st = v.split(",")
        out[m.strip()] = dict(act_norm=a.strip(), width=int(w), steps=int(st))
    return out


def expected_keys(fam, S):
    sp = FAM[fam]
    nseed = sp["nseed"] if sp["nseed"] is not None else S
    return {(v, m, c[0], c[1], n, s) for v in sp["variants"] for m in METHODS for c in sp["configs"] for n in sp["ns"] for s in range(nseed)}


def integrity(data, params, unexpected=(), present=None):
    """list of problem strings (empty = N1 clear).  params: S, tuned, pinned={'prerun','frozen'}, registry ({file: argv tokens} or None), gates (dict or None).
    Only families in `present` are checked cell by cell (an absent family is N4, not N1; PLAN-GAP: plan 9 N1 '缺格' vs N4 '尚未全部到齊')."""
    P = []
    S, tuned, pinned, reg = params["S"], params["tuned"], params["pinned"], params.get("registry")
    if S not in (12, 16):
        P.append(f"S＝{S} 不在 {{12,16}}")
    for u in unexpected:
        P.append(f"未列入清單的檔案 {u}")
    if reg is None:
        P.append("登記表 experiments.tsv 不可用")
    if params.get("gates") is None:
        P.append("缺關卡輸出 gates.json（N3 項目無法核對）")
    for fam in (present if present is not None else FAMILIES):
        rows = data.get(fam, [])
        sp = FAM[fam]
        want = expected_keys(fam, S)
        cnt = {}
        for r in rows:
            try:
                k = (r["_variant"], r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])
            except KeyError as e:
                P.append(f"{fam}: 列缺欄位 {e}")
                continue
            cnt[k] = cnt.get(k, 0) + 1
        dup = sorted(k for k, c in cnt.items() if c > 1)
        miss = sorted(want - set(cnt))
        extra = sorted(set(cnt) - want)
        if len(rows) != len(want):
            P.append(f"{fam}: 列數 {len(rows)}≠預期 {len(want)}")
        if dup:
            P.append(f"{fam}: 重複 {len(dup)} 格，例 {dup[0]}")
        if miss:
            P.append(f"{fam}: 缺格 {len(miss)} 格，例 {miss[0]}")
        if extra:
            P.append(f"{fam}: 多餘格 {len(extra)} 格，例 {extra[0]}")
        tb, eb = SEED_BASES[fam]
        for r in rows:
            tag = f"{fam}/{r.get('_file')}/{r.get('method')}/{r.get('n_arms')}x{r.get('n_links')}/n{r.get('n_demos')}/s{r.get('seed_idx')}"
            v = r["_variant"]
            if v is None:
                P.append(f"{fam}/{r['_file']}: 檔名無法判定變體")
                continue
            lack = [k_ for k_ in REQUIRED_KEYS if k_ not in r]
            if lack:
                P.append(f"{tag}: 欄位缺漏 {lack}")
                continue
            bad = []
            k, m = r.get("n_links"), r.get("method")
            if r.get("coupling") != sp["coupling"]:
                bad.append("coupling")
            for fld in ("rho_train", "rho_eval"):
                if r.get(fld) != RHO0:
                    bad.append(fld)
            for fld in ("sigma_train", "sigma_eval"):
                if k not in SIGMA or r.get(fld) is None or abs(r[fld] - SIGMA[k]) > 1e-9:
                    bad.append(fld)
            if r.get("bar_half") != BAR_HALF:
                bad.append("bar_half")
            if r.get("T") != T_HORIZON:
                bad.append("T")
            if r.get("eval_eps") != EVAL_EPS:
                bad.append("eval_eps")
            if r.get("lr") != LR:
                bad.append("lr")
            tu = tuned.get(m)
            if tu is None:
                bad.append("method")
            else:
                if r.get("act_norm") != tu["act_norm"]:
                    bad.append("act_norm")
                if r.get("width") != tu["width"] * (2 if v == "width2" else 1):
                    bad.append("width")
                if r.get("steps") != tu["steps"] * (2 if v == "steps2" else 1):
                    bad.append("steps")
            s = r.get("seed_idx")
            if s is not None and (r.get("seed") != tb + s or r.get("eval_seed") != eb + s or r.get("demo_seed") != tb + s + DEMO_OFFSET):
                bad.append("seed 對應")
            if v == "nc1" and not (r.get("train_seed_offset", 0) > 0 and r.get("arm_perm", "none") in ("none", "", None)):
                bad.append("NC1 旗標")
            if v == "nc2" and not (r.get("train_seed_offset", 0) == 0 and r.get("arm_perm", "none") not in ("none", "", None)):
                bad.append("NC2 旗標")
            if v not in ("nc1", "nc2") and (r.get("train_seed_offset", 0) != 0 or r.get("arm_perm", "none") not in ("none", "", None)):
                bad.append("S2 旗標出現在非 S2 列")
            bad += provenance_problems(r, pinned.get("frozen"))
            mm = argv_mismatch(r, reg)
            if mm:
                bad.append(mm)
            if bad:
                P.append(f"{tag}: " + ",".join(sorted(set(bad))))
    return P


def check_n2(data):
    for fam in FAMILIES:
        for r in data.get(fam, []):
            tag = f"{fam}/{r.get('_file')}/{r.get('method')}/{r.get('n_arms')}x{r.get('n_links')}/n{r.get('n_demos')}/s{r.get('seed_idx')}"
            e = r.get("expert_success")
            if e is None or not (e >= EXPERT_ARM_MIN):
                return f"{tag} expert_success＝{e}"
            if r.get("n_arms", 1) >= 2:
                ep = r.get("expert_s_pair")
                if ep is None or not (ep >= EXPERT_PAIR_MIN):
                    return f"{tag} expert_s_pair＝{ep}"
            fl = r.get("final_loss")
            if fl is None or not math.isfinite(fl):
                return f"{tag} final_loss＝{fl}"
            if not finite(r.get("norm_success")):
                return f"{tag} norm_success＝{r.get('norm_success')}"
            if r.get("n_arms", 1) >= 2 and not finite(r.get("norm_s_pair")):
                return f"{tag} norm_s_pair＝{r.get('norm_s_pair')}"
    return None


# ================================================================== levels / derived series
class Levels:
    """rows -> L[(family, variant, method, N, k, n)] = {seed_idx: row}; vectors over seeds on request."""

    def __init__(self, data):
        self.d = {}
        for fam in FAMILIES:
            for r in data.get(fam, []):
                self.d.setdefault((fam, r["_variant"], r["method"], r["n_arms"], r["n_links"], r["n_demos"]), {})[r["seed_idx"]] = r

    def vec(self, fam, var, m, c, n, field, seeds):
        cell = self.d[(fam, var, m, c[0], c[1], n)]
        return np.array([np.nan if cell[s][field] is None else cell[s][field] for s in seeds], float)

    def raw_all(self, fam, field):
        return [(k, s, r[field]) for k, cell in self.d.items() if k[0] == fam for s, r in cell.items()]


def g_series(L, fam, var, c, field, ns, seeds):
    """per-seed G = AUC_FM - AUC_MIP of the TRUNCATED s~ (plan 5)."""
    out = []
    for i, s in enumerate(seeds):
        a = [L.vec(fam, var, "FlowMatching", c, n, field, seeds)[i] for n in ns]
        b = [L.vec(fam, var, "MIP", c, n, field, seeds)[i] for n in ns]
        out.append(auc(ns, a) - auc(ns, b))
    return np.array(out)


def level_tables(L, S):
    """per config: seed-mean truncated s~_arm of FM and MIP per n, G per n, bound 1-MIP_n; and the 4-n summaries."""
    seeds = range(S)
    tab = {}
    for c in C0_CONFIGS:
        row = {}
        for n in NS:
            fm = clip01(L.vec("main", "", "FlowMatching", c, n, "norm_success", seeds))
            mp = clip01(L.vec("main", "", "MIP", c, n, "norm_success", seeds))
            f, m = float(fm.mean()), float(mp.mean())
            row[n] = dict(fm=f, mip=m, g=f - m, bound=1 - m, ratio=((f - m) / (1 - m)) if m < 1 else None)
        fm4 = float(np.mean([row[n]["fm"] for n in NS]))
        mp4 = float(np.mean([row[n]["mip"] for n in NS]))
        auc_mip = auc(NS, [row[n]["mip"] for n in NS])
        auc_fm = auc(NS, [row[n]["fm"] for n in NS])
        tab[c] = dict(n=row, fm4=fm4, mip4=mp4, auc_fm=auc_fm, auc_mip=auc_mip, g=auc_fm - auc_mip, bound=1 - auc_mip)
    return tab


def truncation_report(L, S):
    cells = excess = 0
    mx = 0.0
    for fam in ("main", "c1"):
        for field in ("norm_success", "norm_s_pair"):
            for k, s, v in L.raw_all(fam, field):
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    continue
                e = abs(v - min(max(v, 0.0), 1.0))
                if e > 0:
                    cells += 1
                    mx = max(mx, e)
    return dict(truncated_cells=cells, max_excess=mx)


# ================================================================== main analysis pieces
def theta_analysis(Gd, widen=1.0, ceil_configs=(), delta=DELTA_THETA, boot=BOOT):
    """Gd: config -> array[S] (all 11 C0 configs).  Returns the main-judgement record (plan 7)."""
    configs = list(C0_CONFIGS)
    Gm = np.array([Gd[c] for c in configs]).T
    S = Gm.shape[0]
    th_s, ss = theta_series(Gd, configs)
    ci = t_ci(th_s, widen)
    cat = classify3(ci["lo"], ci["hi"], delta)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, S, (boot, S))
    bs = th_s[idx].mean(1)
    out = dict(theta=ci["mean"], lo=ci["lo"], hi=ci["hi"], se=ci["se"], df=ci["df"], cat=cat, theta_s=[float(x) for x in th_s],
               boot=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), se_coef=1 / math.sqrt(ss))
    blocks = {}
    for d in BLOCKS:
        cs = [c for c in configs if block_of(c) == d]
        thd, ssd = theta_series(Gd, cs)
        cid = t_ci(thd, widen)
        wD, _ = lnN_weights(cs)
        alpha = float(np.mean([Gm[:, configs.index(c)].mean() - ci["mean"] * math.log(c[0]) for c in cs]))
        blocks[d] = dict(theta=cid["mean"], lo=cid["lo"], hi=cid["hi"], se_s=float(np.std(thd, ddof=1) / math.sqrt(S)),
                         directional=bool(cid["lo"] > 0 or cid["hi"] < 0), sign=1 if cid["mean"] > 0 else -1 if cid["mean"] < 0 else 0,
                         alpha=alpha, configs=cs)
    dirs = [d for d in BLOCKS if blocks[d]["directional"]]
    opp = [(a, b) for a, b in itertools.combinations(dirs, 2) if blocks[a]["sign"] * blocks[b]["sign"] < 0]
    out["blocks"] = blocks
    out["b1"] = bool(opp)
    out["b1_blocks"] = "；".join(f"θ_{d}＝{blocks[d]['theta']:+.4f} [{blocks[d]['lo']:+.4f},{blocks[d]['hi']:+.4f}]" for d in BLOCKS if d in {x for p in opp for x in p})
    q, pq = q_homogeneity([blocks[d]["theta"] for d in BLOCKS], [blocks[d]["se_s"] for d in BLOCKS], ci["mean"])
    out.update(Q=q, pQ=pq, b2=bool(pq < 0.05))
    lf = lof_test(Gm, configs)
    out.update(F=lf["F"], pF=lf["p"], l1=bool(lf["p"] < 0.01), lof=lf)
    subs = []
    for name, kept, dd in subset_defs(configs, ceil_configs):
        ts, sss = theta_series(Gd, kept)
        if ts is None:
            subs.append(dict(name=name, ident=False, data_dep=dd, theta=None, lo=None, hi=None, reason="沒有任何區塊保有 ≥2 個 N 水準", se_coef=None, kept=kept))
        else:
            cs_ = t_ci(ts, widen)
            subs.append(dict(name=name, ident=True, data_dep=dd, theta=cs_["mean"], lo=cs_["lo"], hi=cs_["hi"], reason=None, se_coef=1 / math.sqrt(sss), kept=kept))
    out["subsets"] = subs
    return out


def ceil_record(tab, main, widen=1.0):
    """plan 3.2 / T sentences: ceiling configs, weights, bias direction inputs, cells counts."""
    ceil = [c for c in C0_CONFIGS if tab[c]["fm4"] >= CEIL]
    w, _ = lnN_weights(C0_CONFIGS)
    flagged = [dict(config=c, fm=tab[c]["fm4"], w=w[c], bound=tab[c]["bound"]) for c in ceil]
    m = sum(1 for c in C0_CONFIGS if c not in ceil for n in NS if tab[c]["n"][n]["fm"] >= CEIL)
    mp = sum(1 for c in C0_CONFIGS if c not in ceil for n in NS if tab[c]["n"][n]["mip"] >= CEIL)
    wo = next((s for s in main["subsets"] if s["data_dep"]), None)
    d8_all = all(c in ceil for c in C0_CONFIGS if block_of(c) == 8)
    rest = [c for c in C0_CONFIGS if c not in ceil]
    ss = lnN_weights(rest)[1] if rest else 0.0
    return dict(flagged=flagged, m=m, mp=mp, theta_wo=wo, d8_all=bool(d8_all and ceil), se_coef_wo=(1 / math.sqrt(ss) if ss > 0 else None))


def delta_c_record(L, S, widen=1.0):
    """plan 8.1: 4 matched configs, per-seed mean of G_C1 - G_C0, s_pair (delta_C 0.10) and s_arm (0.06)."""
    seeds = range(S)
    out = {}
    for key, field, dl in (("pair", "norm_s_pair", DELTA_C), ("arm", "norm_success", DELTA_C_ARM)):
        per = {}
        for c in C1_CONFIGS:
            per[c] = g_series(L, "c1", "", c, field, NS, seeds) - g_series(L, "main", "", c, field, NS, seeds)
        d_s = np.mean([per[c] for c in C1_CONFIGS], axis=0)
        ci = t_ci(d_s, widen)
        out[key] = dict(d=ci["mean"], lo=ci["lo"], hi=ci["hi"], cat=classify3(ci["lo"], ci["hi"], dl), delta=dl, per_config={f"{c[0]}x{c[1]}": float(per[c].mean()) for c in C1_CONFIGS},
                        per_N={str(N): float(np.mean([per[c].mean() for c in C1_CONFIGS if c[0] == N])) for N in (2, 4)})
    # auxiliary (plan 8.1, descriptive): Delta kappa = mean over the 4 pairs of [AUC_FM(kappa) - AUC_MIP(kappa)]_C1 - [..]_C0 ; NA when any kappa is None (n_elig < 30)
    try:
        per = [g_series(L, "c1", "", c, "kappa", NS, seeds) - g_series(L, "main", "", c, "kappa", NS, seeds) for c in C1_CONFIGS]
        dk = np.mean(per, axis=0)
        out["kappa"] = float(dk.mean()) if np.all(np.isfinite(dk)) else None
    except (TypeError, KeyError):
        out["kappa"] = None
    return out


def g2_series(L, fam, var, c, seeds):
    """G2 of plan 8.3: mean over n in {200, 800} of the truncated s~_arm FM - MIP."""
    return np.mean([clip01(L.vec(fam, var, "FlowMatching", c, n, "norm_success", seeds)) - clip01(L.vec(fam, var, "MIP", c, n, "norm_success", seeds)) for n in S1_NS], axis=0)


def s2_record(L, S):
    """plan 8.3.  r = max over NC of sqrt(mean_c a_c^2 / mean_c b_c^2); a_c = sd over seeds 0-7 of (variant G2 - main G2), b_c = sqrt(2) sd over main seeds 0..S-1."""
    s8, sS = range(S2_SEEDS), range(S)
    b = {c: math.sqrt(2) * float(np.std(g2_series(L, "main", "", c, sS), ddof=1)) for c in S2_CONFIGS}
    r_nc = {}
    for nc in ("nc1", "nc2"):
        a = {c: float(np.std(g2_series(L, "s2", nc, c, s8) - g2_series(L, "main", "", c, s8), ddof=1)) for c in S2_CONFIGS}
        num = np.mean([a[c] ** 2 for c in S2_CONFIGS])
        den = np.mean([b[c] ** 2 for c in S2_CONFIGS])
        r_nc[nc] = math.sqrt(num / den) if den > 0 else float("inf")
    r = max(r_nc.values())
    state = "a" if 0.7 <= r <= 1.4 else ("b" if r > 1.4 else "c")
    return dict(r=r, r_nc=r_nc, state=state, widen=r if r > 1.4 else 1.0)


def s1_record(L, S):
    """plan 8.2.  change = variant 4-seed mean - main seed_idx 0-3 mean (truncated s~_arm); SE = sqrt(2) sd_main(all S seeds) / sqrt(4);
    sensitive iff |change| >= 2.4 SE (PLAN-GAP: SE == 0 -> sensitive iff change != 0)."""
    s4, sS = range(S1_SEEDS), range(S)
    comps, se_cell = [], {}
    for var in ("width2", "steps2"):
        for m in METHODS:
            for c in S1_CONFIGS:
                for n in S1_NS:
                    v = float(clip01(L.vec("s1", var, m, c, n, "norm_success", s4)).mean())
                    b0 = float(clip01(L.vec("main", "", m, c, n, "norm_success", s4)).mean())
                    sd = float(np.std(clip01(L.vec("main", "", m, c, n, "norm_success", sS)), ddof=1))
                    se = math.sqrt(2) * sd / math.sqrt(S1_SEEDS)
                    ch = v - b0
                    sens = (abs(ch) >= TAU_S1 * se) if se > 0 else (ch != 0)
                    comps.append(dict(var=var, method=m, config=c, n=n, change=ch, se=se, sens=bool(sens)))
                    se_cell[(var, m, c, n)] = (ch, se)
    bcap = {}
    lx = np.array([math.log(c[0]) for c in D32_CONFIGS])
    ssx = float(((lx - lx.mean()) ** 2).sum())
    wN = (lx - lx.mean()) / ssx
    for m in METHODS:
        rN, seN = [], []
        for c in D32_CONFIGS:
            ch = [se_cell[("width2", m, c, n)] for n in S1_NS]
            rN.append(float(np.mean([x[0] for x in ch])))
            seN.append(math.sqrt(sum(x[1] ** 2 for x in ch)) / len(ch))
        b = float((wN * np.array(rN)).sum())
        se_b = float(math.sqrt(((wN * np.array(seN)) ** 2).sum()))
        bcap[m] = dict(b=b, se=se_b, flag=bool(abs(b) > TAU_S1 * se_b), r_N=rN)
    sens = [x for x in comps if x["sens"]]
    return dict(comps=comps, n_sens=len(sens), total=len(comps), sens_list=sens, bcap=bcap, bcap_flag=any(v["flag"] for v in bcap.values()))


def r_pool(rows):
    """K6 helper: Sum(E s_joint) / Sum(E prod p_arm) over the given rows, and the denominator Sum(E prod p_arm)."""
    num = sum(r["eval_eps"] * r["s_joint"] for r in rows)
    den = sum(r["eval_eps"] * float(np.prod(r["p_arm"])) for r in rows)
    return (num / den if den > 0 else None), den


def describe_record(L, data, S):
    """plan 8.4-8.6, descriptive only."""
    seeds = range(S)
    out = {}
    out["n1_gk"] = {f"{c[0]}x{c[1]}": dict(G=float((g := g_series(L, "main", "", c, "norm_success", NS, seeds)).mean()), pos=int((g > 0).sum())) for c in C0_CONFIGS if c[0] == 1}
    X = np.array([[1.0, math.log(c[0]), math.log(c[1])] for c in C0_CONFIGS])
    Gs = np.array([g_series(L, "main", "", c, "norm_success", NS, seeds) for c in C0_CONFIGS])      # [11, S]
    beta = np.array([np.linalg.lstsq(X, Gs[:, s], rcond=None)[0] for s in range(S)])
    out["beta"] = dict(beta_N=t_ci(beta[:, 1]), beta_k=t_ci(beta[:, 2]))
    rp = {}
    for m in METHODS:
        for c in C0_CONFIGS:
            if c[0] >= 2:
                rows = [L.d[("main", "", m, c[0], c[1], n)][s] for n in NS for s in seeds]
                val, den = r_pool(rows)
                rp[f"{m} {c[0]}x{c[1]}"] = dict(R=val, den=den, p_arm_min=min(min(r["p_arm"]) for r in rows), p_arm_max=max(max(r["p_arm"]) for r in rows))
    out["R"] = rp
    def mean_field(fam, f, cond=lambda r: True):
        v = [r[f] for r in data[fam] if r.get(f) is not None and cond(r)]
        return float(np.mean(v)) if v else None
    out["Q_C1"] = {f"{m} {c[0]}x{c[1]}": float(np.mean([r["Q"] for n in NS for r in L.d[("c1", "", m, c[0], c[1], n)].values() if r.get("Q") is not None] or [float("nan")]))
                   for m in METHODS for c in C1_CONFIGS if c[0] <= 4}
    out["probe16_mid"] = {m: mean_field("main", "probe16_mid", lambda r, m=m: r["method"] == m) for m in METHODS}
    out["probe16_all_same_side_C1"] = {m: mean_field("c1", "probe16_all_same_side", lambda r, m=m: r["method"] == m) for m in METHODS}
    out["mmd"] = {m: mean_field("main", "mmd", lambda r, m=m: r["method"] == m) for m in METHODS}
    ex = {}
    for m in METHODS:
        for spec in ("rho=0", "rho=0.034", "steps=1", "steps=50"):
            v = [e["norm_s_arm"] for r in data["main"] if r["method"] == m for e in (r.get("extra_evals") or []) if e.get("spec") == spec and e.get("norm_s_arm") is not None]
            ex[f"{m} {spec}"] = float(np.mean(v)) if v else None
        ex[f"{m} base"] = mean_field("main", "norm_success", lambda r, m=m: r["method"] == m)
    out["extra_evals"] = ex
    out["drift"] = {str(N): mean_field("main", "drift_mean", lambda r, N=N: r["n_arms"] == N) for N in (1, 2, 4, 8)}
    return out


def expert_flags(data):
    fl = []
    for fam in ("main", "c1"):
        seen = {}
        for r in data[fam]:
            k = (fam, r["n_arms"], r["n_links"])
            v = seen.setdefault(k, [1.0, 1.0])
            v[0] = min(v[0], r["expert_success"])
            if r.get("expert_s_pair") is not None:
                v[1] = min(v[1], r["expert_s_pair"])
        fl += [f"{k[0]} {k[1]}x{k[2]}" for k, v in seen.items() if v[0] < 0.95 or v[1] < 0.95]
    return fl


def analyze(data, params, unexpected=(), n_boot=BOOT):
    """-> res dict: res['R'] is the judgement record evaluate() needs; res['stop'] = (rule id, item) when N1-N3 stop."""
    res = dict(stop=None, n4=False, problems=[], params={k: v for k, v in params.items() if k != "registry"})
    S = params["S"]
    present = [f for f in FAMILIES if data.get(f)]
    res["present"] = present
    res["counts"] = {f: len(data.get(f, [])) for f in FAMILIES}
    probs = integrity(data, params, unexpected, present)
    if probs:
        res["problems"] = probs
        res["stop"] = ("N1", "；".join(probs[:3]) + (f"（共 {len(probs)} 項）" if len(probs) > 3 else ""))
        return res
    n2 = check_n2(data)
    if n2:
        res["stop"] = ("N2", n2)
        return res
    n3 = (params.get("gates") or {}).get("N3") or []
    if n3:
        res["stop"] = ("N3", "；".join(n3))
        return res
    if len(present) < len(FAMILIES):
        res["n4"] = True
        return res
    L = Levels(data)
    seeds = range(S)
    s2 = s2_record(L, S)
    widen = s2["widen"]
    tab = level_tables(L, S)
    ceil_cfg = [c for c in C0_CONFIGS if tab[c]["fm4"] >= CEIL]
    Gd = {c: g_series(L, "main", "", c, "norm_success", NS, seeds) for c in C0_CONFIGS}
    main = theta_analysis(Gd, widen, ceil_cfg, boot=n_boot)
    R = dict(S=S, widen=widen, stop=None, n4=False, main=main, subsets=main["subsets"], ceil=ceil_record(tab, main, widen),
             c=delta_c_record(L, S, widen), s1=s1_record(L, S), s2=s2, k=(params.get("gates") or {}).get("K", []),
             k6=(params.get("gates") or {}).get("K6"))
    res.update(R=R, levels=tab, trunc=truncation_report(L, S), describe=describe_record(L, data, S), expert_flags=expert_flags(data),
               gates=params.get("gates"))
    return res


# ================================================================== judgement (every sentence comes from here)
def f4(x):
    return f"{x:+.4f}"


def f3(x):
    return f"{x:.3f}"


def sgn(x):
    return (x > 0) - (x < 0)


def evaluate(R):
    """R -> list of dict(id, text) in the plan 9 priority order N -> B1 -> H -> B2 -> L1 -> R -> T -> C -> S -> K."""
    out = []

    def add(i, **kw):
        out.append(dict(id=i, text=TEMPLATES[i].format(**kw)))

    def unc(slot, why):
        out.append(dict(id="UNCOVERED", text=f"{RULE_UNCOVERED}：{slot}（{why}）"))

    if R.get("stop"):
        i, item = R["stop"]
        if i == "N2":
            add("N2", cell=item)
        elif i in ("N1", "N3"):
            add(i, item=item)
        else:
            unc("N", str(R["stop"]))
        return out
    if R.get("n4"):
        add("N4")
        return out
    m = R["main"]
    th, lo, hi, cat, dl = m["theta"], m["lo"], m["hi"], m["cat"], f"{DELTA_THETA:g}"
    nums = dict(theta=f4(th), lo=f4(lo), hi=f4(hi))
    if m["b1"]:
        add("B1", blocks=m["b1_blocks"])
    elif cat == "EQ":
        add("H1", delta=dl, **nums)
    elif cat == "SMALL":
        if th == 0:
            unc("H", "SMALL 但 θ̂＝0")
        else:
            add("H5", delta=dl, sign="正" if th > 0 else "負", **nums)
    elif cat == "DIR":
        if th > 0:
            add("H2", delta=dl, **nums)
        elif th < 0:
            add("H3", delta=dl, **nums)
        else:
            unc("H", "DIR 但 θ̂＝0")
    elif cat == "UNDET":
        add("H4", **nums)
    else:
        unc("H", f"類別 {cat}")
    if m["b2"] and not m["b1"]:
        b = m["blocks"]
        add("B2", Q=f3(m["Q"]), p=f"{m['pQ']:.4f}", a=f4(b[8]["theta"]), b=f4(b[16]["theta"]), c=f4(b[32]["theta"]))
    if m["l1"]:
        add("L1", F=f3(m["F"]), p=f"{m['pF']:.4f}")
    # ---- R
    subs = R["subsets"]
    ident = [s for s in subs if s["ident"]]
    if not m["b1"] and cat in ("EQ", "SMALL", "DIR") and ident:
        if cat == "EQ":
            out_ = [s for s in ident if not abs(s["theta"]) < DELTA_THETA]
            if not out_:
                mx = max(ident, key=lambda s: abs(s["theta"]))
                add("R1", m=len(ident), x=f3(abs(mx["theta"])), name=mx["name"] + ("（資料選擇的子集）" if mx["data_dep"] else ""))
            else:
                add("R2", subsets="、".join(s["name"] + ("（資料選擇的子集）" if s["data_dep"] else "") for s in out_),
                    vals="、".join(f4(s["theta"]) for s in out_), delta=dl)
        else:
            bad = [s for s in ident if not (sgn(s["theta"]) == sgn(th) and 0.5 * abs(th) <= abs(s["theta"]) <= 2 * abs(th))]
            if not bad:
                add("R3")
            else:
                add("R4", subsets="、".join(s["name"] + ("（資料選擇的子集）" if s["data_dep"] else "") for s in bad), vals="、".join(f"{s['name']}：{f4(s['theta'])}" for s in bad))
    for s in subs:
        if not s["ident"]:
            add("R5", name=s["name"], reason=s["reason"])           # PLAN-GAP: emitted whenever a subset is unidentifiable (plan 9 R5), also next to B1 / H4
    # ---- T
    ce = R["ceil"]
    if not ce["flagged"]:
        add("T0")
    else:
        ws = [x["w"] for x in ce["flagged"]]
        if all(w <= 0 for w in ws) and any(w < 0 for w in ws):
            wdir, bias = "全≤0", "高"
        elif all(w >= 0 for w in ws) and any(w > 0 for w in ws):
            wdir, bias = "全≥0", "低"
        else:
            wdir, bias = "正負混雜", "方向不定"            # PLAN-GAP: all w_c == 0 (only (2,4) flagged) is reported as mixed (most conservative)
        wo = ce["theta_wo"]
        add("T1", configs="；".join(f"({x['config'][0]},{x['config'][1]}): FM {f3(x['fm'])}, w_c {x['w']:+.3f}" for x in ce["flagged"]),
            bound="、".join(f"({x['config'][0]},{x['config'][1]}): {f3(x['bound'])}" for x in ce["flagged"]), wdir=wdir, bias=bias,
            m=ce["m"], mp=ce["mp"], x=f4(wo["theta"]) if wo and wo["ident"] else "NA", lo=f4(wo["lo"]) if wo and wo["ident"] else "NA",
            hi=f4(wo["hi"]) if wo and wo["ident"] else "NA", ident="可識別" if wo and wo["ident"] else "不可識別")
        if ce["d8_all"]:
            add("T2", c=f3(ce["se_coef_wo"]) if ce["se_coef_wo"] else "NA")
    add("T3")
    # ---- C
    c = R.get("c")
    if c:
        p, a = c["pair"], c["arm"]
        nums = dict(d=f4(p["d"]), lo=f4(p["lo"]), hi=f4(p["hi"]))
        if p["cat"] == "EQ":
            add("C1", **nums)
        elif p["cat"] == "DIR":
            add("C2" if p["d"] > 0 else "C3", **nums)
        elif p["cat"] == "SMALL":
            add("C6", **nums)
        elif p["cat"] == "UNDET":
            add("C4", power=POWER_NOTE, **nums)
        else:
            unc("C", f"類別 {p['cat']}")
        # PLAN-GAP (plan 8.1 vs 9 C5): C5 whenever the s_pair interval excludes 0; also when s_pair is 'equivalent' and the s_arm version has a direction
        arm_dir = a["cat"] in ("DIR", "SMALL") and not (a["lo"] <= 0 <= a["hi"])
        if p["cat"] in ("DIR", "SMALL") or (p["cat"] == "EQ" and arm_dir):
            if p["cat"] != "EQ" and a["cat"] == "DIR" and sgn(a["d"]) == sgn(p["d"]):
                kind = "dir"
            elif p["cat"] != "EQ" and a["cat"] == "EQ":
                kind = "eq"
            else:
                kind = "other"
            add("C5", d=f4(a["d"]), lo=f4(a["lo"]), hi=f4(a["hi"]), rel=C5_REL[kind], path=C5_PATH[kind])
    # ---- S
    s1, s2 = R.get("s1"), R.get("s2")
    if s1:
        if s1["n_sens"] == 0 and not s1["bcap_flag"]:
            add("S1a")
        if s1["n_sens"] > 0:
            add("S1b", cells="；".join(f"({x['config'][0]},{x['config'][1]}) n={x['n']} {x['method']} {x['var']}" for x in s1["sens_list"]) or "（見表）", m=s1["n_sens"])
        if s1["bcap_flag"]:
            fl = [(mm, v) for mm, v in s1["bcap"].items() if v["flag"]]
            add("S1c", b="；".join(f"{mm} {f4(v['b'])}" for mm, v in fl), se="；".join(f"{v['se']:.4f}" for mm, v in fl))
    if s2:
        if s2["state"] == "a":
            add("S2a", r=f3(s2["r"]))
        elif s2["state"] == "b":
            add("S2b", r=f3(s2["r"]))
        elif s2["state"] == "c":
            add("S2c", r=f3(s2["r"]))
        else:
            unc("S2", f"state {s2['state']}")
    # ---- K (from narm_gates, formatted here so the wording has a single home)
    for k in R.get("k") or []:
        add("K", n=k["n"].lstrip("K"), res="過" if k["passed"] else "不過", num=k["num"])
    if R.get("k6"):
        add("K6", rpool=R["k6"]["rpool"], inrange=R["k6"]["inrange"], note=R["k6"]["note"])
    return out


# ================================================================== synthetic records (tests, selftest)
def synth_record(cat="EQ", b1=False, b2=False, l1=False, theta=None, rob="robust", ceil="none", c="C1", c_arm="eq", s1="a", s2="a", k=True, unid=False):
    """a judgement record with dummy numbers and the requested states.  rob: robust / nonrobust (R1 vs R2 / R3 vs R4); ceil: none / hi / lo / mixed / d8;
    c: C1 C2 C3 C4 C6 / None; c_arm: eq dir other (arm-version class); s1: a b c bc; s2: a b c."""
    th = theta if theta is not None else {"EQ": 0.01, "SMALL": 0.02, "DIR": 0.08, "UNDET": 0.03}[cat]
    if cat == "DIR" and theta is None and ceil == "x":
        th = -0.08
    half = {"EQ": 0.02, "SMALL": 0.01, "DIR": 0.03, "UNDET": 0.05}[cat]
    lo, hi = th - half, th + half
    blocks = {d: dict(theta=0.01 * i, lo=-0.01, hi=0.02, directional=False, sign=1, alpha=0.0) for i, d in enumerate(BLOCKS)}
    main = dict(theta=th, lo=lo, hi=hi, cat=cat, b1=b1, b1_blocks="θ_8＝+0.0500 [+0.0200,+0.0800]；θ_16＝-0.0500 [-0.0800,-0.0200]", b2=b2, Q=7.0, pQ=0.03, l1=l1, F=3.0, pF=0.004, blocks=blocks)
    subs = []
    for i in range(17):
        subs.append(dict(name=f"S{i}", ident=True, data_dep=False, theta=th * (1.0 if rob == "robust" else (-1.0 if cat != "EQ" else 5.0)) if i == 3 else th, lo=0, hi=0, reason=None))
    if unid:
        subs.append(dict(name="去掉全部貼頂配置", ident=False, data_dep=True, theta=None, lo=None, hi=None, reason="沒有任何區塊保有 ≥2 個 N 水準"))
    fl = {"none": [], "hi": [(1, 8)], "lo": [(8, 2)], "mixed": [(1, 8), (8, 2)], "d8": [(1, 8), (2, 4), (4, 2)]}[ceil]
    w, _ = lnN_weights(C0_CONFIGS)
    ce = dict(flagged=[dict(config=x, fm=0.97, w=w[x], bound=0.2) for x in fl], m=1, mp=0, theta_wo=dict(theta=0.01, lo=-0.02, hi=0.04, ident=not unid, data_dep=True),
              d8_all=(ceil == "d8"), se_coef_wo=0.456)
    cc = None
    if c is not None:
        pc = {"C1": ("EQ", 0.01), "C2": ("DIR", 0.15), "C3": ("DIR", -0.15), "C4": ("UNDET", 0.05), "C6": ("SMALL", 0.05)}[c]
        ac = {"eq": ("EQ", 0.0, -0.03, 0.03), "dir": ("DIR", 0.1 * (1 if pc[1] >= 0 else -1), None, None), "other": ("SMALL", 0.02, 0.01, 0.03)}[c_arm]
        ad, alo, ahi = ac[1], (ac[1] - 0.02 if ac[2] is None else ac[2]), (ac[1] + 0.02 if ac[3] is None else ac[3])
        cc = dict(pair=dict(d=pc[1], lo=pc[1] - 0.02, hi=pc[1] + 0.02, cat=pc[0]), arm=dict(d=ad, lo=alo, hi=ahi, cat=ac[0]))
    sens = [dict(config=(4, 4), n=200, method="FlowMatching", var="width2")] if "b" in s1 else []
    s1r = dict(n_sens=len(sens), total=32, sens_list=sens, bcap_flag="c" in s1,
               bcap={"FlowMatching": dict(b=0.1, se=0.02, flag="c" in s1), "MIP": dict(b=0.0, se=0.02, flag=False)})
    s2r = dict(r={"a": 1.0, "b": 1.6, "c": 0.5}[s2], state=s2)
    kk = [dict(n="K1", passed=True, num="4/7")] if k else []
    return dict(S=12, widen=1.0, stop=None, n4=False, main=main, subsets=subs, ceil=ce, c=cc, s1=s1r, s2=s2r, k=kk,
                k6=dict(rpool="1.0／1.0／1.0", inrange="在", note="無") if k else None)


def enumerate_rules():
    """full cross product category x B1 x B2 x L1 x R x T x C x S (and N stops).  -> (uncovered list, set of rule ids that fired)."""
    fired, unc = set(), []

    def run(**kw):
        for x in evaluate(synth_record(**kw)):
            fired.add(x["id"])
            if x["id"] == "UNCOVERED":
                unc.append((x["text"], kw))

    for cat, b1, b2, l1, rob, ce, c, ca, s1, s2, un in itertools.product(
            ("EQ", "SMALL", "DIR", "UNDET"), (False, True), (False, True), (False, True), ("robust", "nonrobust"),
            ("none", "hi", "lo", "mixed", "d8"), ("C1", "C2", "C3", "C4", "C6", None), ("eq", "dir", "other"),
            ("a", "b", "c", "bc"), ("a", "b", "c"), (False, True)):
        run(cat=cat, b1=b1, b2=b2, l1=l1, rob=rob, ceil=ce, c=c, c_arm=ca, s1=s1, s2=s2, unid=un)
    for th in (-0.08,):
        run(cat="DIR", theta=th)
    for i in ("N1", "N2", "N3"):
        for x in evaluate(dict(stop=(i, "x"))):
            fired.add(x["id"])
            if x["id"] == "UNCOVERED":
                unc.append((x["text"], i))
    for x in evaluate(dict(n4=True)):
        fired.add(x["id"])
    return unc, fired


# ================================================================== selftest (plan 14 item 2)
def first_platform_slope():
    """(1) plan 5: the same auc(), n in {10..3200} (divided by log2 320), G on ln D, 9 D x 8 seeds, results/s1 -> ext_report 1 table B: -0.0716."""
    d = ROOT / "results/s1"
    old, new = [2, 3, 5, 8, 12, 20], [16, 26, 34]
    spec = [("main_v3m_jit_{m}.jsonl", old, range(0, 5)), ("ext_jit_{m}_s57.jsonl", old, range(5, 8)), ("ext_jit_{m}_newD.jsonl", new, range(0, 8))]
    cell = {}
    for pat, links, seeds in spec:
        for m in ("FlowMatching", "MIP"):
            for ln in (d / pat.format(m=m)).read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r["n_links"] in links and r["seed_idx"] in seeds:
                        cell[(m, r["n_links"], r["n_demos"], r["seed_idx"])] = r["norm_success"]
    ns = [10, 50, 200, 800, 3200]
    links = sorted(old + new)
    g = []
    for D in links:
        sb = {m: [float(np.mean([cell[(m, D, n, s)] for s in range(8)])) for n in ns] for m in ("FlowMatching", "MIP")}
        g.append(auc(ns, sb["FlowMatching"]) - auc(ns, sb["MIP"]))
    x = np.log(links)
    return float(((x - x.mean()) * (np.array(g) - np.mean(g))).sum() / ((x - x.mean()) ** 2).sum()), len(cell)


def sim_equivalence(S, sig, infl, true, M, rng, mult=None):
    """plan 7.4 / 11 probabilities by Monte Carlo (the whole t procedure): returns (P(equiv), P(equiv & the 17 subset point estimates inside +-delta))."""
    configs = list(C0_CONFIGS)
    n = len(configs)
    lnN = np.array([math.log(c[0]) for c in configs])
    w, _ = lnN_weights(configs)
    wv = np.array([w[c] for c in configs])
    sd = np.full(n, sig * infl)
    if mult:
        sd = sd * np.array([mult[1] if c[0] in mult[0] else 1.0 for c in configs])
    G = rng.normal(0, 1, (M, S, n)) * sd + true * lnN
    th = G @ wv
    m, se = th.mean(1), th.std(1, ddof=1) / math.sqrt(S)
    cr = tcrit(S - 1)
    eq = (m - cr * se > -DELTA_THETA) & (m + cr * se < DELTA_THETA)
    Gm = G.mean(1)
    ok = np.ones(M, bool)
    for name, kept, dd in subset_defs(configs, []):
        ws, _ = lnN_weights(kept)
        v = np.array([ws.get(c, 0.0) for c in configs])
        ok &= np.abs(Gm @ v) < DELTA_THETA
    return float(eq.mean()), float((eq & ok).mean())


def selftest(check_plan=True, M=20000, tol=0.02):
    """-> list of (name, ok, detail).  Reads results/s1 only."""
    res = []
    ok = lambda name, cond, detail="": res.append((name, bool(cond), detail))
    # (1) first platform + hand example of the narm 4-n AUC
    slope, ncell = first_platform_slope()
    ok("(1) first-platform G on ln D slope = -0.0716 (9 D x 8 seeds, n in {10..3200}, /log2 320; ext_report 1 table B)", abs(slope - (-0.0716)) < 5e-5 and ncell == 9 * 8 * 5 * 2, f"{slope:+.5f}, {ncell} cells")
    y = [0.2, 0.5, 0.8, 1.2]
    ok("(1) narm 4-n AUC by hand: (y50 + 2 y200 + 2 y800 + y3200) / 6 with clipping", abs(auc(NS, y) - (0.2 + 2 * 0.5 + 2 * 0.8 + 1.0) / 6) < 1e-12, f"{auc(NS, y):.6f}")
    ok("(1) AUC of a constant is the constant (any grid)", abs(auc([10, 50, 200, 800, 3200], [0.7] * 5) - 0.7) < 1e-12 and abs(auc(NS, [0.7] * 4) - 0.7) < 1e-12)
    # (2) probabilities
    rng = np.random.default_rng(SEED)
    want = {0.0: (0.941, 0.941), 0.01: (0.826, 0.822), 0.02: (0.497, 0.489)}
    got = {t: sim_equivalence(12, 0.065, 1.2, t, M, rng) for t in want}
    bad = {t: (round(got[t][1], 3), want[t][1]) for t in want if abs(got[t][1] - want[t][1]) > tol}
    ok(f"(2) plan 7.4: P(equivalent & all 17 subsets inside) = 0.94 / 0.82 / 0.49 for theta 0 / 0.01 / 0.02 (S=12, sd 0.065, SE x1.2; M={M}, tol {tol})", not bad, f"got {[round(got[t][1], 3) for t in want]}; off: {bad}")
    got2 = [sim_equivalence(12, 0.065, 1.2, 0.0, M, rng, mult=mu)[0] for mu in (None, ([8], 1.5), ([4, 8], 1.5))]
    w2 = (0.944, 0.786, 0.723)
    ok(f"(2) plan 11: P(equivalent) = 0.94 / 0.79 / 0.72 (all 1.0 / N=8 x1.5 / N>=4 x1.5; S=12; M={M}, tol {tol})", all(abs(a - b) <= tol for a, b in zip(got2, w2)), f"got {[round(a, 3) for a in got2]}")
    # copied calc script agrees on the theta weights
    try:
        import importlib.util
        sp = importlib.util.spec_from_file_location("narm_calc_v2_power", ROOT / "scripts/narm_calc/v2/power.py")
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        cf = mod.cfgs(11)
        w_old = mod.fe_weights(cf)
        w_new, _ = lnN_weights(C0_CONFIGS)
        ok("(2) scripts/narm_calc/v2/power.py fe_weights equals lnN_weights on the 11 configs", cf == C0_CONFIGS and np.allclose(w_old, [w_new[c] for c in C0_CONFIGS], atol=1e-12))
    except Exception as e:  # noqa: BLE001
        ok("(2) scripts/narm_calc/v2/power.py fe_weights equals lnN_weights on the 11 configs", False, repr(e))
    # (3) exhaustive
    unc, fired = enumerate_rules()
    ok("(3) exhaustive: category x B1 x B2 x L1 x R x T x C x S never gives 規則未涵蓋", not unc, str(unc[:2]))
    # (4) every rule fires
    never = sorted(set(TEMPLATES) - fired)
    ok("(4) every template fires on at least one synthetic case", not never, str(never))
    # (5) plan
    if check_plan:
        txt = plan_text()
        sec9 = plan_section(txt, "## 9. 判讀規則", "## 10.") if txt else ""
        miss = [k for k in TEMPLATES if not template_in_plan(k, sec9)] if txt else list(TEMPLATES)
        ok("(5) plan section 9 contains every template (literal parts, in order, on one line)", not miss, str(miss))
        ids = set(re.findall(r"^\| ([A-Z]\d+[a-z]?) \|", sec9, re.M))
        ok("(5) every rule id of the plan section 9 tables has a template", ids <= set(TEMPLATES), str(sorted(ids - set(TEMPLATES))))
        fill = [f for f in PLAN_FILLERS if f not in txt]
        ok("(5) slot fillers taken from the plan (power note, C5 path wording) occur in the plan", not fill, str(fill))
    # (6) hand examples
    w, ss = lnN_weights(C0_CONFIGS)
    want_w = {(1, 8): -0.120, (2, 4): 0, (4, 2): 0.120, (1, 16): -0.180, (2, 8): -0.060, (4, 4): 0.060, (8, 2): 0.180, (1, 32): -0.180, (2, 16): -0.060, (4, 8): 0.060, (8, 4): 0.180}
    ok("(6) theta weights = plan 3.2 table; sum of squares 5.765", all(abs(w[c] - v) < 5e-4 for c, v in want_w.items()) and abs(ss - 5.765) < 5e-3, f"ss={ss:.4f}")
    try:
        import narm_gates as NG
        W = NG.w_shares()
        ok("(6) W_N = 0.458 / 0.042 / 0.125 / 0.375", all(abs(W[n] - v) < 5e-4 for n, v in {1: .458, 2: .042, 4: .125, 8: .375}.items()), str({k: round(v, 3) for k, v in W.items()}))
        dfe = NG.satterthwaite({n: 1.0 for n in (1, 2, 4, 8)}, {1: 4, 2: 4, 4: 2, 8: 4}, W)
        ok("(6) Satterthwaite df_eff = 10.43 and f = 1.264 for equal sigma_N", abs(dfe - 10.43) < 0.01 and abs(NG.f_factor(dfe) - 1.264) < 5e-4, f"df={dfe:.3f} f={NG.f_factor(dfe):.4f}")
    except Exception as e:  # noqa: BLE001
        ok("(6) W_N / Satterthwaite / f by hand (needs scripts/narm_gates.py)", False, repr(e))
    ok("(6) t critical values 2.201 / 2.365 / 2.131 for S = 12 / 8 / 16", [round(tcrit(s - 1), 3) for s in (12, 8, 16)] == [2.201, 2.365, 2.131])
    ok("(6) chi2(2) 5% critical value 5.991", abs(stats.chi2.ppf(0.95, 2) - 5.991) < 5e-4)
    # classification boundaries
    cases = [((-0.01, 0.01), "EQ"), ((-0.04, 0.01), "UNDET"), ((-0.039999, 0.039999), "EQ"), ((0.0, 0.03), "EQ"), ((0.001, 0.03), "SMALL"), ((0.001, 0.04), "DIR"),
             ((-0.05, 0.05), "UNDET"), ((0.05, 0.09), "DIR"), ((-0.09, -0.05), "DIR"), ((-0.03, -0.001), "SMALL")]
    badc = [(c, classify3(*c[0], DELTA_THETA), c[1]) for c in cases if classify3(*c[0], DELTA_THETA) != c[1]]
    ok("(6) classify3 at the interval boundaries (open +-delta, 0 on the edge counts as inside CI)", not badc, str(badc))
    return res


# ================================================================== report
def table(headers, rows):
    out = ["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def fmt_ci(d):
    return f"{f4(d['theta'] if 'theta' in d else d['d'])} [{f4(d['lo'])},{f4(d['hi'])}]"


def report(res, st):
    L = []
    w = L.append
    R = res.get("R")
    sent = evaluate(R if R else dict(stop=res["stop"], n4=res["n4"])) if (R or res["stop"] or res["n4"]) else []
    w("# narm 分析報告（第二測試平台：N 台平面手臂）\n")
    w(provenance.footer() + "\n")
    w("判定規則全部取自 `docs/ANALYSIS_PLAN_narm.md`；所有判讀句由 `scripts/analyze_narm.py` 的 TEMPLATES 產生，未改寫。\n")
    stop_or_n4 = bool(res["stop"] or res["n4"])
    if R:
        w("**首段（天花板限制句，plan 3.2 第 5 點）**\n")
        for s in sent:
            if s["id"] in ("T0", "T1", "T2"):
                w(f"> [{s['id']}] {s['text']}\n")
    w("## A. 完整性與重現（含 K 關卡輸出）\n")
    w(f"- selftest：{'全部通過' if all(ok for _, ok, _ in st) else '有失敗'}（{sum(1 for _, ok, _ in st if ok)}/{len(st)}）")
    w(f"- 讀入列數：{res['counts']}；S＝{res['params']['S']}；釘住：{res['params'].get('pinned')}；調參設定：{res['params'].get('tuned')}")
    if stop_or_n4:
        for s in sent:
            w(f"- **[{s['id']}] {s['text']}**")
        if res["problems"]:
            w("\n未通過項目清單（診斷資料，不是判讀）：")
            for p in res["problems"][:60]:
                w(f"- {p}")
        w("\n## L. 未涵蓋項\n\n無（停止或中間版）。\n")
        return "\n".join(L)
    for s in sent:
        if s["id"] in ("K", "K6"):
            w(f"- [{s['id']}] {s['text']}")
    w(f"- 截斷：{res['trunc']['truncated_cells']} 個列值被截到 [0,1]（main＋c1，s̃_arm 與 s̃_pair），最大超出量 {res['trunc']['max_excess']:.4f}")
    w(f"- 專家 <0.95 的配置：{res['expert_flags'] or '無'}")
    tx = plan_text()
    w("\n## B. 基準（plan §1.2、§1.3；逐字轉載）\n")
    if tx:
        w(plan_section(tx, "### 1.2", "## 2.").strip() + "\n")
    w("## C. 逐配置×n 水準表（T3）\n")
    for s in sent:
        if s["id"] == "T3":
            w(s["text"] + "\n")
    rows = []
    for c in C0_CONFIGS:
        t = res["levels"][c]
        for n in NS:
            x = t["n"][n]
            rows.append([f"({c[0]},{c[1]})", n, f3(x["fm"]) + ("★" if x["fm"] >= CEIL else ""), f3(x["mip"]) + ("★" if x["mip"] >= CEIL else ""), f4(x["g"]), f3(x["bound"]),
                         "NA" if x["ratio"] is None else f3(x["ratio"])])
    w(table(["配置", "n", "FM s̃_arm", "MIP s̃_arm", "G", "上限 1−MIP", "G／上限"], rows) + "\n")
    w(table(["配置", "FM 四 n 平均", "MIP 四 n 平均", "G(AUC)", "上限 1−AUC_MIP", "貼頂"], [[f"({c[0]},{c[1]})", f3(t["fm4"]), f3(t["mip4"]), f4(t["g"]), f3(t["bound"]), "是" if t["fm4"] >= CEIL else ""] for c, t in res["levels"].items()]) + "\n")
    m = R["main"]
    w("## D. 主判定（H、B、L）\n")
    w(f"- 估計：θ̂＝{f4(m['theta'])}，t 區間 [{f4(m['lo'])},{f4(m['hi'])}]（df＝{m['df']}，半寬乘 {R['widen']:.3f}）；次要核對 bootstrap 百分位 [{f4(m['boot'][0])},{f4(m['boot'][1])}]（種子 {SEED}，只報不判定）；類別 {m['cat']}")
    w(table(["區塊 D", "θ_D", "t 區間", "有方向", "α_D"], [[d, f4(b["theta"]), f"[{f4(b['lo'])},{f4(b['hi'])}]", "是" if b["directional"] else "否", f4(b["alpha"])] for d, b in m["blocks"].items()]) + "\n")
    w(f"- Q＝{f3(m['Q'])}，p＝{m['pQ']:.4f}；LOF F＝{f3(m['F'])}，p＝{m['pF']:.4f}\n")
    for s in sent:
        if s["id"] in ("H1", "H5", "H2", "H3", "H4", "B1", "B2", "L1"):
            w(f"> [{s['id']}] {s['text']}\n")
    w("## E. 強健性（R、18 個子集表；子集表不用於判定）\n")
    w(table(["子集", "可識別", "θ̂", "t 區間", "SE 係數"], [[s["name"] + ("（資料選擇）" if s["data_dep"] else ""), "是" if s["ident"] else "否",
                                                          f4(s["theta"]) if s["ident"] else "NA", f"[{f4(s['lo'])},{f4(s['hi'])}]" if s["ident"] else "NA",
                                                          f3(s["se_coef"]) if s["ident"] else "NA"] for s in R["subsets"]]) + "\n")
    for s in sent:
        if s["id"] in ("R1", "R2", "R3", "R4", "R5"):
            w(f"> [{s['id']}] {s['text']}\n")
    w("## F. 天花板（T）\n")
    for s in sent:
        if s["id"] in ("T0", "T1", "T2", "T3"):
            w(f"> [{s['id']}] {s['text']}\n")
    w("## G. Δ_C（C；一律帶「在同側規則下」）\n")
    c = R["c"]
    w(table(["版本", "Δ_C", "t 區間", "δ", "類別"], [[k, f4(v["d"]), f"[{f4(v['lo'])},{f4(v['hi'])}]", v["delta"], v["cat"]] for k, v in c.items() if k != "kappa"]) + "\n")
    w(f"- s_pair 版逐配置 Δ：{ {k: round(v, 4) for k, v in c['pair']['per_config'].items()} }；逐 N：{ {k: round(v, 4) for k, v in c['pair']['per_N'].items()} }；Δκ（描述）：{'NA（有 κ 為 None）' if c.get('kappa') is None else f4(c['kappa'])}")
    for s in sent:
        if s["id"] in ("C1", "C2", "C3", "C4", "C5", "C6"):
            w(f"> [{s['id']}] {s['text']}")
            if s["id"] == "C5":
                kind = next((k for k, v in C5_PATH.items() if f"；{v}（推論）" in s["text"]), "other")
                w(f">   （plan §8.1 對讀：{C5_PATH_EXPL.get(kind, '照實報，不推機制')}）")
    w("")
    w("## H. 控制（S）\n")
    s1 = R["s1"]
    w(table(["變體", "方法", "配置", "n", "變化", "SE", "敏感"], [[x["var"], x["method"], f"({x['config'][0]},{x['config'][1]})", x["n"], f4(x["change"]), f"{x['se']:.4f}", "是" if x["sens"] else ""] for x in s1["comps"]]) + "\n")
    w(table(["方法", "b_cap", "SE", "超過 2.4·SE", "r_N（N=2,4,8）"], [[mm, f4(v["b"]), f"{v['se']:.4f}", "是" if v["flag"] else "否", [round(x, 4) for x in v["r_N"]]] for mm, v in s1["bcap"].items()]) + "\n")
    s2 = R["s2"]
    w(f"- S2：r_NC1＝{s2['r_nc']['nc1']:.3f}，r_NC2＝{s2['r_nc']['nc2']:.3f}，r＝{s2['r']:.3f}\n")
    for s in sent:
        if s["id"].startswith("S"):
            w(f"> [{s['id']}] {s['text']}\n")
    d = res["describe"]
    w("## I. 描述（§8.4–8.6，不進判定）\n")
    w(f"- N=1 的 G(k)（G，G>0 的 seed 數／{R['S']}）：{ {k: (round(v['G'], 4), v['pos']) for k, v in d['n1_gk'].items()} }")
    w(f"- β_N＝{fmt_ci(d['beta']['beta_N'] | {'theta': d['beta']['beta_N']['mean']})}；β_k＝{fmt_ci(d['beta']['beta_k'] | {'theta': d['beta']['beta_k']['mean']})}（OLS，不設門檻）")
    w(table(["方法 配置", "R_pool", "分母", "p_arm 範圍"], [[k, "NA" if v["R"] is None else f3(v["R"]), f3(v["den"]), f"{v['p_arm_min']:.2f}–{v['p_arm_max']:.2f}"] for k, v in d["R"].items()]) + "\n")
    w(f"- Q（C1，N≤4）：{ {k: round(v, 4) for k, v in d['Q_C1'].items()} }")
    w(f"- 16 步探針 probe16_mid（main，方法平均）：{d['probe16_mid']}；C1 probe16_all_same_side：{d['probe16_all_same_side_C1']}；chunk MMD：{d['mmd']}")
    w(f"- σ_eval／取樣步數（extra_evals，norm_s_arm 全格平均）：{ {k: (None if v is None else round(v, 4)) for k, v in d['extra_evals'].items()} }")
    w(f"- 閂鎖後漂移 drift_mean（依 N）：{d['drift']}\n")
    w("## J. 套用的規則句\n")
    w("、".join(s["id"] for s in sent) + "\n")
    w("## K. 結論界線（plan §10 逐字）\n")
    if tx:
        w(plan_section(tx, "## 10. 結論界線 [協定]", "## 11.").split("\n", 1)[1].strip() + "\n")
    w("## L. 未涵蓋項\n")
    unc = [s for s in sent if s["id"] == "UNCOVERED"]
    w("無。\n" if not unc else "\n".join(f"- {s['text']}" for s in unc) + "\n（請在 PROGRESS.md 提問，不得自創判語。）\n")
    return "\n".join(L)


def to_json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def build_summary(res, st):
    R = res.get("R")
    sent = evaluate(R if R else dict(stop=res["stop"], n4=res["n4"]))
    return dict(meta=provenance.capture(), provenance_footer=provenance.footer(), plan=str(PLAN_MD.name), selftest=[dict(name=n, ok=ok, detail=d) for n, ok, d in st], counts=res["counts"], stop=res["stop"], n4=res["n4"],
                problems=res["problems"][:200], sentences=sent, R=R, levels={f"{c[0]}x{c[1]}": {k: v for k, v in t.items() if k != "n"} for c, t in (res.get("levels") or {}).items()},
                describe=res.get("describe"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--S", type=int, default=None)
    ap.add_argument("--tuned", default=None)
    ap.add_argument("--pinned-prerun", default=None)
    ap.add_argument("--pinned-frozen", default=None)
    ap.add_argument("--gates", default=None)
    ap.add_argument("--registry", default=str(ROOT / "docs/experiments.tsv"))
    ap.add_argument("--results", default=str(RES))
    ap.add_argument("--out", default=str(RES))
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args(argv)
    st = selftest()
    for n, ok, d in st:
        print(f"[{'ok' if ok else 'FAIL'}] {n}{'  ' + d if d else ''}")
    if not all(ok for _, ok, _ in st):
        print("selftest 未通過，停止，不讀 results/narm。", file=sys.stderr)
        return 1
    if a.selftest:
        return 0
    if a.S is None or a.tuned is None or a.pinned_frozen is None:
        print("需要 --S、--tuned、--pinned-frozen（plan 16 的填入值）", file=sys.stderr)
        return 2
    params = dict(S=a.S, tuned=parse_tuned(a.tuned), pinned=dict(prerun=a.pinned_prerun, frozen=a.pinned_frozen), registry=read_registry(a.registry),
                  gates=json.loads(Path(a.gates).read_text()) if a.gates and Path(a.gates).exists() else None)
    data, unexpected = load_results(a.results)
    res = analyze(data, params, unexpected, a.boot)
    txt = report(res, st)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "narm_report.md").write_text(txt)
    (out / "narm_summary.json").write_text(json.dumps(build_summary(res, st), indent=1, default=to_json, ensure_ascii=False))
    print("wrote", out / "narm_report.md", "| STOP " + res["stop"][0] if res["stop"] else "| N4" if res["n4"] else "")
    return 2 if res["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
