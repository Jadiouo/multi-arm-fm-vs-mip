"""narm tier C analysis (docs/narm/tierC_addendum_6.md): the pre-written rules of E1-E4, applied mechanically.

ADDITIONAL EXPERIMENTS, DESIGNED AFTER PAPER v10, THE SIMULATED PEER REVIEW AND THE POST HOC DESCRIPTIONS 1-5 HAD BEEN READ.  Not registered analyses; they do not
change the registered B1 (cannot be judged) or C3, nor any number of R1-R35.  Each experiment has its own rule block with the three return phrases
"consistent with" / "inconsistent with" / "these data cannot tell"; a returned phrase is a statement about the prediction written in the addendum, never about
a cause.  Every interval is a 95% t interval over per-seed values (analyze_narm.t_ci, widen = 1.0) or, where two groups of seeds of different size are
compared, a Welch interval (stated where used).  Definitions of clip01 / t_ci / auc / NS come from the frozen scripts/analyze_narm.py.

  E1  other arms' observations as a channel (scripts/narm_crossarm_eval.py --exp e1)      results/narm/tierC/e1/e1.jsonl
  E2  same-side N = 8 (run_s2, C1 (8,2) (8,4); FM and MIP); primary: rise of MIP (C1 minus published C0), secondary: excess failure over FM as 1/N   results/narm/tierC/e2_s0.jsonl, e2_s6.jsonl
  E3  learning rate of MIP-L / MIP at (1,32), n = 200 (run_s2)                          results/narm/tierC/e3_{L,M}_lr{0003,0001}.jsonl
  E4  where a closed-loop MIP arm touches the bar (scripts/narm_crossarm_eval.py --exp e4)  results/narm/tierC/e4/e4.jsonl

  python scripts/narm_tierC_describe.py --exp e1|e2|e3|e4|all [--results results/narm] [--out-dir results/narm/tierC_describe]

Per experiment it writes <out-dir>/tierC_<exp>.md and .json (provenance, sha256 of every input file, every number).  Integrity first: any failure (missing or extra
cell, a retrained row that does not reproduce its published row, dirty or foreign provenance, non-finite value, inconsistent shares) writes ONLY the failure
list and exits 1; old outputs of that experiment are deleted first.  Pure numpy / scipy; reads only result rows.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_narm import NS, auc, clip01, t_ci, tcrit      # noqa: E402
import narm_crossarm_eval as ce                              # noqa: E402  (plans, model labels, published-row loader)

CONS, INCONS, CANT = "consistent with", "inconsistent with", "these data cannot tell"
RULE_LINE = "預先寫定的判讀規則套在這份資料上會回傳："
RUNNER_SHA = "5b1642d"
TORCH_REQ = "2.14.1+cu130"
SEEDS12, SEEDS6 = list(range(12)), list(range(6))
E1_CONFIGS, E1_NS = [(2, 8), (4, 4), (2, 16), (4, 8)], (200, 800)

# ---- constants fixed in the addendum (section 2 of docs/narm/tierC_addendum_6.md) ----
E1_GAP_MIN = 0.05            # the C1 level must exceed the published C0 level by at least this much for E1 to say anything
E1_NULL_BAND = 0.03          # procedure null: the C0 shuffle change must have its 95% interval inside +-0.03
E1_F_CONS, E1_F_INCONS = 0.50, 0.20     # share of the C1 gain removed by the manipulation: >= 0.50 consistent, <= 0.20 inconsistent
E2_NS = (200, 800)
E2_CONFIGS = [(8, 2), (8, 4)]
E2_RISE_CONS, E2_RISE_INCONS = 0.10, 0.05      # primary rule: rise8 interval lower bound > 0.10 / upper bound < 0.05
E3_CONFIG, E3_N = (1, 32), 200
E3_LRS = (3e-4, 1e-4)
E3_TAGS = {("L", 3e-4): "e3_L_lr0003", ("L", 1e-4): "e3_L_lr0001", ("M", 3e-4): "e3_M_lr0003", ("M", 1e-4): "e3_M_lr0001"}
E3_GAP_MIN, E3_GAP_GROUP = 0.10, 3
E3_GONE_MEAN, E3_GONE_EACH, E3_GONE_COUNT = 0.70, 0.65, 6
E3_LOW_MEAN, E3_LOW_EACH, E3_LOW_COUNT, E3_HIGH_MEAN = 0.55, 0.65, 6, 0.65
E4_MIN_COLLIDERS, E4_MIN_UNITS = 20, 20
E4_CENTRAL_U = 0.5
E4_MED_CONS, E4_MED_INCONS, E4_SHARE_UNITS = 0.65, 0.35, 0.75
E4_SEEN_UNIT = ("MIP", 800, 4, 4, 0)     # the one cell whose collision positions were seen before the rule was written (addendum section 0)
E4_SETS = (("MIP", 800), ("MIP", 3200), ("MIP-L", 3200))
SHOW = {"e1": "e1/e1.jsonl", "e4": "e4/e4.jsonl"}

STATEMENT = ("> 追加實驗（additional experiments）：E1–E4 是看過論文 v10、模擬審查與事後描述 1–5 之後才設計的，規則在任何新結果出現前寫定並 commit；"
             "不是登記分析，不產生類別，不改變 `docs/ANALYSIS_PLAN_narm.md` 已登記的 B1、C3，也不改變 R1–R35 的任何數字。"
             "規則行只會回傳 consistent with／inconsistent with／these data cannot tell，是對附錄所寫預測的陳述，不是對原因的陳述；一致不等於證明。"
             "區間是 95% t 區間（逐 seed 值）；兩組 seed 數不同的比較用 Welch 區間（用到處會註明）。")


# ====================================================================== numerics
def ci(v):
    """95% t interval of a list of per-seed values (analyze_narm.t_ci)."""
    return t_ci(np.asarray(v, float))


def welch(a, b):
    """mean(a) - mean(b) with a Welch-Satterthwaite 95% interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + (vb ** 2 / (len(b) - 1) if len(b) > 1 else 0.0)) if se > 0 else float("inf")
    d = float(a.mean() - b.mean())
    half = 0.0 if se == 0 else (tcrit(df) * se if np.isfinite(df) else float("nan"))
    return dict(mean=d, lo=d - half, hi=d + half, se=se, df=float(df))


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def rank_split(vals, gap_min=E3_GAP_MIN, min_group=E3_GAP_GROUP):
    """the gap rule of post hoc 5 (V4): sort, the largest gap between neighbours >= gap_min and both sides >= min_group seeds -> (low idx list, high idx list); else None."""
    v = np.asarray(vals, float)
    order = np.argsort(v, kind="stable")
    s = v[order]
    if len(s) < 2 * min_group:
        return None
    gaps = np.diff(s)
    best = None
    for j in range(len(gaps)):
        if j + 1 >= min_group and len(s) - (j + 1) >= min_group and gaps[j] >= gap_min and (best is None or gaps[j] > gaps[best]):
            best = j
    if best is None:
        return None
    return sorted(order[:best + 1].tolist()), sorted(order[best + 1:].tolist()), float(gaps[best])


def tail_mean(curve, frac=0.10):
    c = np.asarray(curve, float)
    m = max(2, math.ceil(frac * len(c)))
    return float(c[-m:].mean())


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(stats.spearmanr(x, y)[0])


# ====================================================================== rules (pure functions; the tests call them directly)
def e1_rule(c1_normal, c1_shuffle, c1_frozen, c0_normal, c0_shuffle, c0_frozen, c0_published, c1_conflict_drop):
    """E1.  Inputs are per-seed levels (mean over the 4 configs x 2 n of the arm-mean normalised success): C1 (12 seeds), C0 control (6 seeds), published C0 (12 seeds),
    and for C1 the per-seed drop (normal minus shuffle, normalised by the expert success) on the arm-episodes whose donor episode has the OTHER side.

    shuffle: the donor's other-arm observations carry a side that agrees with the target arm's own side in about half of the arm-episodes (C1 sides are shared).
    A policy that reads the other arms to coordinate sides should keep its success on the agreeing half and lose it on the conflicting half, so the share is taken on
    the conflicting arm-episodes (paired with the SAME episodes under the normal evaluation); the all-episode drop is reported but is not what the rule reads.
    frozen: the C1 drop minus the C0 control drop (Welch), as a share of the C1 gain."""
    c1n, c1s, c1f = (np.asarray(x, float) for x in (c1_normal, c1_shuffle, c1_frozen))
    c0n, c0s, c0f, c0p = (np.asarray(x, float) for x in (c0_normal, c0_shuffle, c0_frozen, c0_published))
    cd = np.asarray(c1_conflict_drop, float)
    gap = ci(c1n - c0p)
    out = dict(gap=gap, rules={})
    big = gap["mean"] >= E1_GAP_MIN
    d_sh, d_conf, null_sh = ci(c1n - c1s), ci(cd), ci(c0n - c0s)
    gate_sh = bool(null_sh["lo"] >= -E1_NULL_BAND and null_sh["hi"] <= E1_NULL_BAND)
    f_sh = dict(mean=d_conf["mean"] / gap["mean"], lo=d_conf["lo"] / gap["mean"], hi=d_conf["hi"] / gap["mean"]) if big else None
    v_sh = CANT
    if big and gate_sh:
        v_sh = CONS if f_sh["lo"] >= E1_F_CONS else INCONS if f_sh["hi"] <= E1_F_INCONS else CANT
    d_fr, null_fr = ci(c1n - c1f), ci(c0n - c0f)
    did = welch(c1n - c1f, c0n - c0f)
    gate_fr = bool(big and null_fr["hi"] <= gap["mean"])
    f_fr = dict(mean=did["mean"] / gap["mean"], lo=did["lo"] / gap["mean"], hi=did["hi"] / gap["mean"]) if big else None
    v_fr = CANT
    if big and gate_fr:
        v_fr = CONS if f_fr["lo"] >= E1_F_CONS else INCONS if f_fr["hi"] <= E1_F_INCONS else CANT
    out.update(shuffle=dict(drop_all=d_sh, drop_conflict=d_conf, null=null_sh, gate=gate_sh, share=f_sh),
               frozen=dict(drop=d_fr, null=null_fr, did=did, gate=gate_fr, share=f_fr),
               levels=dict(c1_normal=float(c1n.mean()), c1_shuffle=float(c1s.mean()), c1_frozen=float(c1f.mean()), c0_normal=float(c0n.mean()), c0_shuffle=float(c0s.mean()),
                           c0_frozen=float(c0f.mean()), c0_published=float(c0p.mean())))
    out["rules"] = {"shuffle": v_sh, "frozen": v_fr, "combined": v_sh if v_sh == v_fr else CANT}
    return out


def e2_rule(rise8):
    """E2 PRIMARY.  rise8: per-seed (12) rise of MIP at N = 8, the clipped normalised per-arm success under C1 (new rows) minus the published C0 row of the same cell and seed,
    mean over (8,2), (8,4) and n in {200, 800}.  H2 = the rise of MIP is still there at 8 arms.  t interval over the 12 seeds."""
    c = ci(rise8)
    ph = CONS if c["lo"] > E2_RISE_CONS else INCONS if c["hi"] < E2_RISE_INCONS else CANT
    return dict(rise8=c, phrase=ph)


def e2_share_rule(x8, x4):
    """E2 SECONDARY (shape check, reported, not the main rule).  x8, x4: per-seed excess failure of MIP over FM (mean over configs and n in {200, 800}) at N = 8 (new) and N = 4 (published), 12 seeds each.
    Returns the shape label and the phrase for the proportional (1/N) prediction."""
    x8, x4 = np.asarray(x8, float), np.asarray(x4, float)
    c4 = ci(x4)
    d = welch(x8, x4)
    dh = welch(x8, x4 / 2.0)
    out = dict(x8=ci(x8), x4=c4, d_vs_n4=d, d_vs_half=dh, x4_half=c4["mean"] / 2.0)
    if not c4["lo"] > 0:
        out.update(shape="undetermined (the N = 4 excess is not above 0)", phrase=CANT)
    elif dh["hi"] < 0:
        out.update(shape="declines more than 1/N", phrase=INCONS)
    elif dh["lo"] > 0:
        shape = "no decline (excess larger than at N = 4)" if d["lo"] > 0 else "declines less than 1/N" if d["hi"] < 0 else "larger than 1/N, a flat or weaker decline (not shown to decline)"
        out.update(shape=shape, phrase=INCONS)
    elif d["hi"] < 0:
        out.update(shape="declines, as 1/N", phrase=CONS)
    else:
        out.update(shape="undetermined", phrase=CANT)
    return out


def e3_label(success_new, low, high):
    """E3, one learning rate.  success_new: dict seed -> clipped normalised success at the new lr; low / high: the seed sets fixed by the published lr = 1e-3 run."""
    lo_v = np.array([success_new[s] for s in low])
    hi_v = np.array([success_new[s] for s in high])
    ml, mh = float(lo_v.mean()), float(hi_v.mean())
    n_gone = int((lo_v >= E3_GONE_EACH).sum())
    n_low = int((lo_v < E3_LOW_EACH).sum())
    if ml >= E3_GONE_MEAN and n_gone >= E3_GONE_COUNT:
        lab, ph = "low group gone", CONS
    elif ml <= E3_LOW_MEAN and n_low >= E3_LOW_COUNT and mh >= E3_HIGH_MEAN:
        lab, ph = "low group stays", INCONS
    elif ml <= E3_LOW_MEAN and mh < E3_HIGH_MEAN:
        lab, ph = "all lower", CANT
    else:
        lab, ph = "undetermined", CANT
    return dict(label=lab, phrase=ph, mean_low=ml, mean_high=mh, n_low_seeds_at_least_gone_level=n_gone, n_low_seeds_below_low_level=n_low)


def e3_rule(per_lr):
    """per_lr: {lr: e3_label dict}.  Both learning rates return the same label -> that label, else undetermined."""
    labs = {v["label"] for v in per_lr.values()}
    if len(labs) == 1:
        v = next(iter(per_lr.values()))
        return dict(label=v["label"], phrase=v["phrase"], same_at_both=True)
    return dict(label="differs between the two learning rates", phrase=CANT, same_at_both=False)


def e4_units(rows, label, n):
    """{(N, k, seed): list of u_contact} for one model and n (collision contact |y| / bar_half of every colliding arm-episode)."""
    return {(r["n_arms"], r["n_links"], r["seed_idx"]): list(r["u_contact"]) for r in rows if r["model"] == label and r["n_demos"] == n}


def e4_set_rule(units):
    """one (model, n) set: units with >= E4_MIN_COLLIDERS colliding arm-episodes; q = share with |y| / bar_half < E4_CENTRAL_U."""
    q = {k: float(np.mean(np.asarray(u) < E4_CENTRAL_U)) for k, u in units.items() if len(u) >= E4_MIN_COLLIDERS}
    out = dict(n_units=len(units), n_defined=len(q), q=q)
    if len(q) < E4_MIN_UNITS:
        out.update(phrase=CANT, median=None, share_ge=None, share_le=None)
        return out
    v = np.array(list(q.values()))
    med, ge, le = float(np.median(v)), float((v >= 0.5).mean()), float((v <= 0.5).mean())
    ph = CONS if (med >= E4_MED_CONS and ge >= E4_SHARE_UNITS) else INCONS if (med <= E4_MED_INCONS and le >= E4_SHARE_UNITS) else CANT
    out.update(phrase=ph, median=med, share_ge=ge, share_le=le)
    return out


def e4_rule(rows, drop_seen=False):
    sets = {}
    for lab, n in E4_SETS:
        u = e4_units(rows, lab, n)
        if drop_seen and (lab, n) == E4_SEEN_UNIT[:2]:
            u = {k: v for k, v in u.items() if k != E4_SEEN_UNIT[2:]}
        sets[f"{lab} n={n}"] = e4_set_rule(u)
    ph = {v["phrase"] for v in sets.values()}
    return dict(sets=sets, combined=ph.pop() if len(ph) == 1 else CANT)


# ====================================================================== reading and integrity
def read_jsonl(p):
    with open(p) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_row_problems(r, where):
    """provenance and finiteness of a run_s2 row."""
    P = []
    if r.get("git_dirty") is not False:
        P.append(f"{where}: git_dirty is not False")
    if not str(r.get("git_sha", "")).startswith(RUNNER_SHA):
        P.append(f"{where}: git_sha is not the frozen runner")
    if r.get("torch_version") != TORCH_REQ:
        P.append(f"{where}: torch_version")
    for f in ("norm_success", "success", "collision", "timeout", "expert_success", "final_loss"):
        if not finite(r.get(f)):
            P.append(f"{where}: {f} is not finite")
    if finite(r.get("success")) and finite(r.get("collision")) and finite(r.get("timeout")) and abs(r["success"] + r["collision"] + r["timeout"] - 1) > 1e-9:
        P.append(f"{where}: success + collision + timeout != 1")
    return P


def check_pair(r, pub, where):
    """a new run_s2 row against the published row of the same cell: the demo / eval / seed hashes must be identical."""
    if pub is None:
        return [f"{where}: no published row of the same cell"]
    return [f"{where}: {f} differs from the published row" for f in ("demo_sha", "eval_seed", "seed", "demo_seed") if r.get(f) != pub.get(f)]


def load_dir_rows(res_dir, names):
    rows, files, P = [], [], []
    for nm in names:
        p = Path(res_dir) / "tierC" / f"{nm}.jsonl"
        if not p.is_file():
            P.append(f"missing file results/narm/tierC/{nm}.jsonl")
            continue
        files.append(p)
        rows += [dict(r, _file=p.name) for r in read_jsonl(p)]
    return rows, files, P


def dup_problems(rows, keyf, what):
    seen, P = set(), []
    for r in rows:
        k = keyf(r)
        if k in seen:
            P.append(f"{what}: duplicated cell {k}")
        seen.add(k)
    return P, seen


def key6(r):
    return (r["coupling"], r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])


# ---------------------------------------------------------------------- E1
def e1_load(res):
    p = Path(res) / "tierC" / SHOW["e1"]
    if not p.is_file():
        return None, [], [f"missing file results/narm/tierC/{SHOW['e1']}"]
    return read_jsonl(p), [p], []


def crossarm_row_problems(r, exp):
    P = []
    w = f"{exp} {r.get('coupling')} {r.get('model')} N={r.get('n_arms')} k={r.get('n_links')} n={r.get('n_demos')} s={r.get('seed_idx')}"
    v = r.get("verify")
    if r.get("smoke") or not isinstance(v, dict) or v.get("ok") is not True:
        P.append(f"{w}: the retrained model does not reproduce its published row (verify.ok is not true)")
    if not str(r.get("runner_git_sha", "")).startswith(RUNNER_SHA) or r.get("runner_git_dirty") is not False or r.get("runner_torch") != TORCH_REQ:
        P.append(f"{w}: runner provenance")
    sc = r.get("script", {})
    if sc.get("git_dirty") is not False or not sc.get("git_sha"):
        P.append(f"{w}: the evaluation script was not run from a clean committed tree")
    if r.get("intercept_s_arm_equals_row") is not True:
        P.append(f"{w}: the intercepted evaluation is not the row's own evaluation")
    if r.get("eval_eps") != 300:
        P.append(f"{w}: eval_eps is not 300")
    return P


def e1_integrity(rows, published):
    P = []
    plan = set(ce.plan("e1"))
    d, seen = dup_problems(rows, lambda r: (r["coupling"], r["model"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]), "e1")
    P += d
    P += [f"e1: missing cell {c}" for c in sorted(plan - seen)] + [f"e1: unexpected cell {c}" for c in sorted(seen - plan)]
    for r in rows:
        P += crossarm_row_problems(r, "e1")
        w = f"e1 {r['coupling']} N={r['n_arms']} k={r['n_links']} n={r['n_demos']} s={r['seed_idx']}"
        if r.get("perm_fixed_points") != 0:
            P.append(f"{w}: the donor permutation has a fixed point")
        if not all(r.get("selfcheck_normal_single_arm_equals_full", {}).values()) or not r.get("selfcheck_normal_single_arm_equals_full"):
            P.append(f"{w}: the single-arm normal view differs from the full rollout")
        for v in ce.VARIANTS:
            x = r.get("variants", {}).get(v)
            if x is None or len(x.get("success", [])) != r["n_arms"]:
                P.append(f"{w}: variant {v} missing or wrong arm count")
                continue
            for i in range(r["n_arms"]):
                if not all(finite(x[f][i]) for f in ("success", "collision", "timeout")) or abs(x["success"][i] + x["collision"][i] + x["timeout"][i] - 1) > 1e-9:
                    P.append(f"{w}: variant {v} arm {i} shares")
        if not finite(r.get("expert_success")) or r["expert_success"] <= 0:
            P.append(f"{w}: expert_success")
        pr = published.get((r["coupling"], "MIP", r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]))
        if pr is None or r.get("demo_sha") != pr.get("demo_sha"):
            P.append(f"{w}: demo_sha differs from / missing in the published row")
        if r["coupling"] == "C1":
            ag = r.get("shuffle_donor_agree")
            if not isinstance(ag, list) or len(ag) != r["n_arms"]:
                P.append(f"{w}: shuffle_donor_agree missing or wrong arm count")
            else:
                for x in ag:
                    if sum(x.get(f, -1) for f in ("n_agree", "n_conflict", "n_mixed")) != r["eval_eps"] or x.get("n_mixed") != 0 or x.get("n_conflict", 0) <= 0:
                        P.append(f"{w}: donor side counts (episodes must split into agree + conflict, both non-empty)")
                        break
                    if not all(0 <= x[f] <= x[n] for f, n in (("succ_agree", "n_agree"), ("succ_agree_normal", "n_agree"), ("succ_conflict", "n_conflict"), ("succ_conflict_normal", "n_conflict"))):
                        P.append(f"{w}: donor side successes out of range")
                        break
    return P


def e1_levels(rows, coupling, seeds):
    """per-seed mean over the 4 configs x 2 n of the arm-mean normalised success, for normal / shuffle / frozen."""
    out = {v: [] for v in ("normal", "shuffle", "frozen")}
    for s in seeds:
        acc = {v: [] for v in out}
        for r in rows:
            if r["coupling"] != coupling or r["seed_idx"] != s:
                continue
            ex = r["expert_success"]
            acc["normal"].append(float(clip01(r["full"]["success"] / ex)))
            for v in ce.VARIANTS:
                acc[v].append(float(clip01(np.mean(r["variants"][v]["success"]) / ex)))
        for v in out:
            out[v].append(float(np.mean(acc[v])))
    return out


def e1_conflict_drop(rows, seeds):
    """per seed: mean over the C1 cells of (success under normal - success under shuffle) / expert success on the arm-episodes whose donor has the other side
    (counts pooled over the arms of the cell), and the same on the arm-episodes whose donor has the same side (descriptive)."""
    conf, agr = [], []
    for s in seeds:
        c, a_ = [], []
        for r in rows:
            if r["coupling"] != "C1" or r["seed_idx"] != s:
                continue
            ag = r["shuffle_donor_agree"]
            nc, na = sum(x["n_conflict"] for x in ag), sum(x["n_agree"] for x in ag)
            c.append((sum(x["succ_conflict_normal"] for x in ag) - sum(x["succ_conflict"] for x in ag)) / nc / r["expert_success"])
            a_.append((sum(x["succ_agree_normal"] for x in ag) - sum(x["succ_agree"] for x in ag)) / na / r["expert_success"])
        conf.append(float(np.mean(c)))
        agr.append(float(np.mean(a_)))
    return conf, agr


def published_level(published, label, coupling, configs, ns, seeds):
    out = []
    for s in seeds:
        out.append(float(np.mean([clip01(published[(coupling, label, N, k, n, s)]["norm_success"]) for (N, k) in configs for n in ns])))
    return out


def e1_tables(rows):
    """per (coupling, config, n): seed-mean of the arm-mean normalised success per condition (descriptive), and the donor-agreement split of the C1 shuffle."""
    cells = {}
    for r in rows:
        k = (r["coupling"], r["n_arms"], r["n_links"], r["n_demos"])
        c = cells.setdefault(k, dict(normal=[], shuffle=[], frozen=[]))
        ex = r["expert_success"]
        c["normal"].append(float(clip01(r["full"]["success"] / ex)))
        for v in ce.VARIANTS:
            c[v].append(float(clip01(np.mean(r["variants"][v]["success"]) / ex)))
    tab = [dict(coupling=k[0], config=[k[1], k[2]], n=k[3], n_seeds=len(v["normal"]), **{c: float(np.mean(v[c])) for c in v}) for k, v in sorted(cells.items())]
    keys = ("n_agree", "succ_agree", "succ_agree_normal", "n_conflict", "succ_conflict", "succ_conflict_normal")
    agree = {f: 0 for f in keys}
    for r in rows:
        if r["coupling"] == "C1":
            for a in r["shuffle_donor_agree"]:
                for f in keys:
                    agree[f] += a[f]
    for nm in ("agree", "conflict"):
        agree[f"rate_{nm}_normal"] = agree[f"succ_{nm}_normal"] / agree[f"n_{nm}"]
        agree[f"rate_{nm}_shuffle"] = agree[f"succ_{nm}"] / agree[f"n_{nm}"]
    return tab, agree


def build_e1(res, published):
    rows, files, P = e1_load(res)
    if rows is None:
        return dict(failures=P, inputs=[])
    P += e1_integrity(rows, published)
    out = dict(failures=P, inputs=[dict(path=str(f.relative_to(res)), sha256=sha256(f)) for f in files], n_rows=len(rows))
    if P:
        return out
    c1, c0 = e1_levels(rows, "C1", SEEDS12), e1_levels(rows, "C0", SEEDS6)
    c0p = published_level(published, "MIP", "C0", E1_CONFIGS, E1_NS, SEEDS12)
    conf, agr = e1_conflict_drop(rows, SEEDS12)
    out["rule"] = e1_rule(c1["normal"], c1["shuffle"], c1["frozen"], c0["normal"], c0["shuffle"], c0["frozen"], c0p, conf)
    out["agree_drop"] = ci(agr)
    out["tables"], out["agree"] = e1_tables(rows)
    out["n1_reference"] = {f"k={k}": float(np.mean(published_level(published, "MIP", "C0", [(1, k)], E1_NS, SEEDS12))) for k in (8, 16)}
    out["c0_published_same_cells_seed0_5"] = float(np.mean(c0p[:6]))
    return out


# ---------------------------------------------------------------------- E2
def e2_expected():
    return {(c, m, N, k, n, s) for c in ("C1",) for m in ("FlowMatching", "MIP") for (N, k) in E2_CONFIGS for n in NS for s in SEEDS12}


def e2_integrity(rows, published_all):
    P = []
    d, seen = dup_problems(rows, key6, "e2")
    P += d
    want = e2_expected()
    P += [f"e2: missing cell {c}" for c in sorted(want - seen)[:10]] + [f"e2: unexpected cell {c}" for c in sorted(seen - want)[:10]]
    by_cell = {}
    for r in rows:
        w = f"e2 {r.get('method')} N={r.get('n_arms')} k={r.get('n_links')} n={r.get('n_demos')} s={r.get('seed_idx')}"
        P += run_row_problems(r, w)
        if r.get("coupling") != "C1" or r.get("train_seed_offset") != 0 or r.get("arm_perm") != "none":
            P.append(f"{w}: coupling / seed offset / arm order")
        want_cfg = dict(FlowMatching=("zscore", 1024, 48000), MIP=("minmax", 512, 24000)).get(r.get("method"))
        if want_cfg is None or (r.get("act_norm"), r.get("width"), r.get("steps")) != want_cfg or r.get("lr") != 1e-3:
            P.append(f"{w}: method configuration")
        if r.get("train_base", None) is not None:
            pass
        if r.get("seed") != 170000 + r.get("seed_idx", -1) or r.get("eval_seed") != 170500 + r.get("seed_idx", -1):
            P.append(f"{w}: seed map")
        by_cell.setdefault((r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]), {})[r["method"]] = r
        pr = published_all.get(("C0", r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]))
        if pr is None or any(r.get(f) != pr.get(f) for f in ("eval_seed", "seed", "demo_seed")):
            P.append(f"{w}: eval / training / demo seed differs from the C0 row of the same cell")
    for k, d in by_cell.items():
        if len(d) == 2 and d["FlowMatching"].get("demo_sha") != d["MIP"].get("demo_sha"):
            P.append(f"e2 cell {k}: FM and MIP rows were not trained on the same demos")
    return P


def per_seed_excess(get, configs, ns, seeds=SEEDS12):
    """per seed: mean over configs and n of clip01(FM) - clip01(MIP); get(method, N, k, n, s) -> norm_success."""
    out = []
    for s in seeds:
        out.append(float(np.mean([float(clip01(get("FlowMatching", N, k, n, s))) - float(clip01(get("MIP", N, k, n, s))) for (N, k) in configs for n in ns])))
    return out


def load_published_all(root):
    """ce.load_published (MIP and MIP-L) plus the published FlowMatching rows (main, c1), which E2 needs for its seed check and FM columns."""
    out = ce.load_published(root)
    for fam in ("main", "c1"):
        for p in sorted((Path(root) / "results" / "narm" / fam).glob("*.jsonl")):
            for r in ce.read_jsonl(p):
                if r["method"] == "FlowMatching":
                    out[(r["coupling"], "FlowMatching", r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])] = r
    return out


def build_e2(res, published_all):
    rows, files, P = load_dir_rows(res, ["e2_s0", "e2_s6"])
    out = dict(failures=P, inputs=[dict(path=str(f.relative_to(res)), sha256=sha256(f)) for f in files])
    if P:
        return out
    P += e2_integrity(rows, published_all)
    out["failures"] = P
    out["n_rows"] = len(rows)
    if P:
        return out
    new = {(r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]): r["norm_success"] for r in rows}

    def get_new(m, N, k, n, s):
        return new[(m, N, k, n, s)]

    def get_pub(m, N, k, n, s):
        return published_all[("C1", m, N, k, n, s)]["norm_success"]
    x8 = per_seed_excess(get_new, E2_CONFIGS, E2_NS)
    x4 = per_seed_excess(get_pub, [(4, 4), (4, 8)], E2_NS)
    x2 = per_seed_excess(get_pub, [(2, 8), (2, 16)], E2_NS)

    def rise(getc1, cfgs, ns=E2_NS):
        """per seed: mean over cfgs and ns of clip01(MIP, C1) - clip01(MIP, published C0)."""
        return [float(np.mean([float(clip01(getc1("MIP", N, k, n, s))) - float(clip01(published_all[("C0", "MIP", N, k, n, s)]["norm_success"])) for (N, k) in cfgs for n in ns]))
                for s in SEEDS12]
    out["rule"] = e2_rule(rise(get_new, E2_CONFIGS))
    out["rise_seen"] = {"N=2": ci(rise(get_pub, [(2, 8), (2, 16)])), "N=4": ci(rise(get_pub, [(4, 4), (4, 8)]))}
    out["rise_by_config"] = {f"{N}x{k}": ci(rise(get_new if N == 8 else get_pub, [(N, k)])) for (N, k) in [(2, 8), (2, 16), (4, 4), (4, 8), (8, 2), (8, 4)]}
    out["c0_n8_mip_level_n200_800"] = float(np.mean([float(clip01(published_all[("C0", "MIP", N, k, n, s)]["norm_success"])) for (N, k) in E2_CONFIGS for n in E2_NS for s in SEEDS12]))
    out["share_rule"] = e2_share_rule(x8, x4)
    out["x2"] = ci(x2)
    out["auc_rise_mip"] = {f"{N}x{k}": ci([auc(NS, [float(clip01((get_new if N == 8 else get_pub)("MIP", N, k, n, s))) for n in NS])
                                          - auc(NS, [float(clip01(published_all[("C0", "MIP", N, k, n, s)]["norm_success"])) for n in NS]) for s in SEEDS12])
                           for (N, k) in [(2, 8), (2, 16), (4, 4), (4, 8), (8, 2), (8, 4)]}
    out["table"] = []
    for (N, k, src, get) in [(2, 8, "published", get_pub), (2, 16, "published", get_pub), (4, 4, "published", get_pub), (4, 8, "published", get_pub), (8, 2, "new", get_new), (8, 4, "new", get_new)]:
        for n in NS:
            fm = [float(clip01(get("FlowMatching", N, k, n, s))) for s in SEEDS12]
            mi = [float(clip01(get("MIP", N, k, n, s))) for s in SEEDS12]
            out["table"].append(dict(config=[N, k], n=n, source=src, fm=float(np.mean(fm)), mip=float(np.mean(mi)), fail_fm=1 - float(np.mean(fm)), fail_mip=1 - float(np.mean(mi)),
                                     excess=ci([a - b for a, b in zip(fm, mi)])))
    aucs = {}
    for (N, k, get) in [(2, 8, get_pub), (2, 16, get_pub), (4, 4, get_pub), (4, 8, get_pub), (8, 2, get_new), (8, 4, get_new)]:
        for m in ("FlowMatching", "MIP"):
            aucs[f"{N}x{k} {m}"] = ci([auc(NS, [get(m, N, k, n, s) for n in NS]) for s in SEEDS12])
    out["auc"] = aucs
    return out


# ---------------------------------------------------------------------- E3
def e3_integrity(by_tag, published_all):
    P = []
    for (kind, lr), tag in E3_TAGS.items():
        rows = by_tag.get(tag, [])
        want = {(s,) for s in SEEDS12}
        d, seen = dup_problems(rows, lambda r: (r["seed_idx"],), tag)
        P += d
        P += [f"{tag}: missing seed {c[0]}" for c in sorted(want - seen)] + [f"{tag}: unexpected seed {c[0]}" for c in sorted(seen - want)]
        wcfg = (1024, 48000) if kind == "L" else (512, 24000)
        label = "MIP-L" if kind == "L" else "MIP"
        for r in rows:
            w = f"{tag} s={r.get('seed_idx')}"
            P += run_row_problems(r, w)
            if (r.get("n_arms"), r.get("n_links"), r.get("n_demos"), r.get("coupling"), r.get("method")) != (1, 32, 200, "C0", "MIP"):
                P.append(f"{w}: cell")
            if (r.get("width"), r.get("steps"), r.get("act_norm")) != (wcfg[0], wcfg[1], "minmax") or r.get("lr") != lr:
                P.append(f"{w}: width / steps / act_norm / lr")
            if not isinstance(r.get("loss_curve"), list) or not r["loss_curve"] or abs(r["loss_curve"][-1] - r["final_loss"]) > 1e-5:
                P.append(f"{w}: loss_curve / final_loss")
            P += check_pair(r, published_all.get(("C0", label, 1, 32, 200, r.get("seed_idx"))), w)
    return P


def build_e3(res, published_all):
    by_tag, files, P = {}, [], []
    for tag in E3_TAGS.values():
        rows, f, p = load_dir_rows(res, [tag])
        by_tag[tag], files, P = rows, files + f, P + p
    out = dict(failures=P, inputs=[dict(path=str(f.relative_to(res)), sha256=sha256(f)) for f in files])
    if P:
        return out
    P += e3_integrity(by_tag, published_all)
    out["failures"] = P
    if P:
        return out
    pubL = {s: float(clip01(published_all[("C0", "MIP-L", 1, 32, 200, s)]["norm_success"])) for s in SEEDS12}
    pubM = {s: float(clip01(published_all[("C0", "MIP", 1, 32, 200, s)]["norm_success"])) for s in SEEDS12}
    split = rank_split([pubL[s] for s in SEEDS12])
    if split is None:
        out["failures"] = ["e3: the published lr = 1e-3 MIP-L run at (1,32), n = 200 has no low group by the gap rule (the grouping the experiment is built on does not exist)"]
        return out
    low, high, gap = split
    out["groups"] = dict(low=low, high=high, max_gap=gap, published_mean_low=float(np.mean([pubL[s] for s in low])), published_mean_high=float(np.mean([pubL[s] for s in high])))
    per_lr, tabs = {}, {}
    for lr in E3_LRS:
        sL = {r["seed_idx"]: float(clip01(r["norm_success"])) for r in by_tag[E3_TAGS[("L", lr)]]}
        sM = {r["seed_idx"]: float(clip01(r["norm_success"])) for r in by_tag[E3_TAGS[("M", lr)]]}
        per_lr[lr] = e3_label(sL, low, high)
        tailL = {r["seed_idx"]: tail_mean(r["loss_curve"]) for r in by_tag[E3_TAGS[("L", lr)]]}
        per_lr[lr].update(mean_all=float(np.mean(list(sL.values()))), min=float(min(sL.values())), max=float(max(sL.values())),
                          tail_mean_low=float(np.mean([tailL[s] for s in low])), tail_mean_high=float(np.mean([tailL[s] for s in high])),
                          spearman_success_tail=spearman([sL[s] for s in SEEDS12], [tailL[s] for s in SEEDS12]),
                          members_low_group_again=(lambda sp: None if sp is None else sorted(sp[0]))(rank_split([sL[s] for s in SEEDS12])))
        tabs[f"{lr:g}"] = dict(seed_success_L=[sL[s] for s in SEEDS12], seed_success_M=[sM[s] for s in SEEDS12], mean_M=float(np.mean(list(sM.values()))))
    tailpub = {r["seed_idx"]: tail_mean(r["loss_curve"]) for r in published_all.values() if False}
    out.update(per_lr={f"{k:g}": v for k, v in per_lr.items()}, tables=tabs, rule=e3_rule({f"{k:g}": v for k, v in per_lr.items()}),
               published_mean_M=float(np.mean(list(pubM.values()))), published_success_L=[pubL[s] for s in SEEDS12])
    return out


# ---------------------------------------------------------------------- E4
def e4_integrity(rows, published):
    P = []
    plan = set(ce.plan("e4"))
    d, seen = dup_problems(rows, lambda r: (r["coupling"], r["model"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]), "e4")
    P += d
    P += [f"e4: missing cell {c}" for c in sorted(plan - seen)[:10]] + [f"e4: unexpected cell {c}" for c in sorted(seen - plan)[:10]]
    for r in rows:
        P += crossarm_row_problems(r, "e4")
        w = f"e4 {r['model']} N={r['n_arms']} k={r['n_links']} n={r['n_demos']} s={r['seed_idx']}"
        if r.get("n_collision_contact_missing") != 0:
            P.append(f"{w}: a colliding arm without a rebuilt contact point")
        if not isinstance(r.get("u_contact"), list) or len(r["u_contact"]) != r.get("n_collision") or sum(r.get("hist_contact", [])) != r.get("n_collision"):
            P.append(f"{w}: contact records do not add up")
        elif not all(finite(x) and x >= 0 for x in r["u_contact"]) or (r["u_contact"] and max(r["u_contact"]) > 1.0625 + 1e-3):
            P.append(f"{w}: a contact outside the bar's reach")
        if not finite(r.get("full", {}).get("collision")) or abs(r["full"]["collision"] * r["n_arm_episodes"] - r["n_collision"]) > 1e-6:
            P.append(f"{w}: n_collision differs from the row's collision share")
        pr = published.get((r["coupling"], r["model"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"]))
        if pr is None or r.get("demo_sha") != pr.get("demo_sha"):
            P.append(f"{w}: demo_sha differs from / missing in the published row")
    return P


def build_e4(res, published):
    p = Path(res) / "tierC" / SHOW["e4"]
    if not p.is_file():
        return dict(failures=[f"missing file results/narm/tierC/{SHOW['e4']}"], inputs=[])
    rows = read_jsonl(p)
    P = e4_integrity(rows, published)
    out = dict(failures=P, inputs=[dict(path=str(p.relative_to(res)), sha256=sha256(p))], n_rows=len(rows))
    if P:
        return out
    main = e4_rule(rows)
    sens = e4_rule(rows, drop_seen=True)
    out["rule"] = main
    out["rule_without_seen_unit"] = sens
    out["final"] = main["combined"] if sens["combined"] == main["combined"] else CANT
    desc = {}
    for lab, n in E4_SETS:
        rs = [r for r in rows if r["model"] == lab and r["n_demos"] == n]
        u = np.concatenate([np.asarray(r["u_contact"], float) for r in rs]) if rs else np.array([])
        ncol, nall = sum(r["n_collision"] for r in rs), sum(r["n_arm_episodes"] for r in rs)
        desc[f"{lab} n={n}"] = dict(arm_episodes=nall, collisions=ncol, collision_share=ncol / nall, pooled_share_below_0_25=float((u < 0.25).mean()) if u.size else None,
                                    pooled_share_below_0_5=float((u < 0.5).mean()) if u.size else None, pooled_median_u=float(np.median(u)) if u.size else None,
                                    hist_contact=np.sum([r["hist_contact"] for r in rs], axis=0).tolist(),
                                    hist_plane={nm: np.sum([r["hist_plane"][nm] for r in rs], axis=0).tolist() for nm in ("collision", "success", "timeout")},
                                    never_reach_plane={nm: int(sum(r["never_reach_plane"][nm] for r in rs)) for nm in ("collision", "success", "timeout")},
                                    runner_cross_y_finite_among_collisions=int(sum(r["runner_cross_y_finite_among_collisions"] for r in rs)),
                                    x_contact_mean=float(np.mean([r["x_contact_mean"] for r in rs if r["x_contact_mean"] is not None])))
    out["descriptive"] = desc
    q800, q3200 = main["sets"]["MIP n=800"]["q"], main["sets"]["MIP n=3200"]["q"]
    common = sorted(set(q800) & set(q3200))
    out["central_share_change_800_to_3200"] = ci([q3200[k] - q800[k] for k in common]) if len(common) >= 3 else None
    for r_ in (main, sens):                                  # json keys must be strings; the per-unit central shares stay in the output
        for v in r_["sets"].values():
            v["q"] = {f"{k[0]}x{k[1]} seed {k[2]}": x for k, x in v["q"].items()}
    out["edges"] = [x if math.isfinite(x) else None for x in ce.U_EDGES]
    return out


# ====================================================================== rendering
def f3(x):
    return "NA" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.3f}"


def f4(x):
    return "NA" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.4f}"


def cis(c):
    return f"{f4(c['mean'])} [{f4(c['lo'])}, {f4(c['hi'])}]"


def rule_line(name, phrase, extra=""):
    return f"- {RULE_LINE}{name}：{phrase}" + (f"（{extra}）" if extra else "")


def render_e1(o):
    r = o["rule"]
    L = r["levels"]
    t = ["# narm 追加實驗 E1：其他臂的觀測是不是同側 MIP 上升的通道（additional experiment；未登記；規則在結果前寫定）", "", STATEMENT, "",
         "設計摘要：同一個重訓的 MIP 在三種輸入條件下逐目標臂評估（normal／shuffle＝其他臂的觀測區塊換成另一個 episode 同一時刻的觀測／frozen＝其他臂的觀測固定在該 episode 的初始觀測）；"
         "C1 四個配置 × n∈{200,800} × 12 seed，C0 對照 6 seed。shuffle 會讓目標臂看到與自己側別可能衝突的其他臂觀測；frozen 去掉其他臂的移動資訊但離開訓練分布；兩者的詮釋限制見附錄。", "",
         "## E1-1 水準（每 seed 先對 4 配置 × 2 個 n 取平均，再對 seed 平均；逐臂正規化成功率）", "",
         "| 條件 | normal | shuffle | frozen |", "|---|---|---|---|",
         f"| C1（12 seed） | {f3(L['c1_normal'])} | {f3(L['c1_shuffle'])} | {f3(L['c1_frozen'])} |",
         f"| C0 對照（6 seed，重訓） | {f3(L['c0_normal'])} | {f3(L['c0_shuffle'])} | {f3(L['c0_frozen'])} |", "",
         f"已發布的 C0（同樣 4 配置、n∈{{200,800}}、12 seed）：{f3(L['c0_published'])}（前 6 個 seed：{f3(o['c0_published_same_cells_seed0_5'])}）。"
         f"N＝1 的已發布水準（沒有其他臂資訊的參考；n∈{{200,800}}，12 seed）：k＝8 為 {f3(o['n1_reference']['k=8'])}、k＝16 為 {f3(o['n1_reference']['k=16'])}（(4,4) 的 k＝4 沒有 N＝1）。", "",
         "## E1-2 量與規則", "",
         f"- C1 normal 對已發布 C0 的差（逐 seed 配對，12 個）：{cis(r['gap'])}。（需 ≥ {E1_GAP_MIN} 才讀下面的規則。）",
         f"- shuffle 的下降，只看捐贈 episode 側別與自己相反的手臂回合（同一批回合的 normal − shuffle，逐 seed，除以專家成功率，12 個）：{cis(r['shuffle']['drop_conflict'])}；占上面那個差的比例："
         f"{f3(r['shuffle']['share']['mean']) if r['shuffle']['share'] else 'NA'} [{f3(r['shuffle']['share']['lo']) if r['shuffle']['share'] else 'NA'}, {f3(r['shuffle']['share']['hi']) if r['shuffle']['share'] else 'NA'}]。"
         f"（規則讀這一項。）所有回合的 shuffle 下降（描述）：{cis(r['shuffle']['drop_all'])}；側別相同的回合（描述；有在用其他臂的資訊來定側別時預期接近 0）：{cis(o['agree_drop'])}。",
         f"- frozen 的下降（C1，12 seed）：{cis(r['frozen']['drop'])}；C0 對照的 frozen 變化（6 seed）：{cis(r['frozen']['null'])}；差的差（C1 − C0，Welch 區間，df＝{f3(r['frozen']['did']['df'])}）：{cis(r['frozen']['did'])}；"
         f"占 C1 差的比例：{f3(r['frozen']['share']['mean']) if r['frozen']['share'] else 'NA'} [{f3(r['frozen']['share']['lo']) if r['frozen']['share'] else 'NA'}, {f3(r['frozen']['share']['hi']) if r['frozen']['share'] else 'NA'}]；"
         f"閘門（C0 的 frozen 變化區間上界 ≤ C1 差）：{'通過' if r['frozen']['gate'] else '未通過'}。", "",
         rule_line("E1 shuffle（比例下界 ≥ 0.50＝consistent；上界 ≤ 0.20＝inconsistent）", r["rules"]["shuffle"]),
         rule_line("E1 frozen（同上，用差的差）", r["rules"]["frozen"]),
         rule_line("E1 合併（兩者相同才回傳該句）", r["rules"]["combined"]), "",
         "## E1-3 描述（不進規則）", "", "| 示範 | 配置 | n | seed 數 | normal | shuffle | frozen |", "|---|---|---|---|---|---|---|"]
    for x in o["tables"]:
        t.append(f"| {x['coupling']} | ({x['config'][0]},{x['config'][1]}) | {x['n']} | {x['n_seeds']} | {f3(x['normal'])} | {f3(x['shuffle'])} | {f3(x['frozen'])} |")
    a = o["agree"]
    t += ["", f"C1 的 shuffle 依捐贈 episode 的側別分層（逐臂、逐 episode 合計）：側別相同 {a['n_agree']} 個，normal 成功率 {f3(a['rate_agree_normal'])}、shuffle 成功率 {f3(a['rate_agree_shuffle'])}；"
          f"側別相反 {a['n_conflict']} 個，normal 成功率 {f3(a['rate_conflict_normal'])}、shuffle 成功率 {f3(a['rate_conflict_shuffle'])}。（描述；成功率未除以專家成功率。）", ""]
    return "\n".join(t)


def render_e2(o):
    r, sr = o["rule"], o["share_rule"]
    t = ["# narm 追加實驗 E2：同側 N＝8 時 MIP 的上升還在不在（additional experiment；未登記；規則在結果前寫定）", "", STATEMENT, "",
         "設計摘要：C1 的 (8,2)、(8,4)，FM 與 MIP（主掃描設定），4 個 n，12 seed。**主量 rise8**＝MIP 的截斷後正規化逐臂成功率，C1（新）減已發布的 C0（同配置、同 n、同 seed 配對），對配置與 n∈{200,800} 平均。"
         "假說 H2＝8 臂時 MIP 的上升仍在。次要（標明受 FM 天花板影響、且 N＝2→4 已經比 1/N 陡，所以只是形狀檢查）：MIP 相對 FM 的多出失敗率是否按 1/N。", "",
         "## E2-1 主量與規則", "",
         f"- N＝2 的同一個量（已發布，(2,8)(2,16)）：{cis(o['rise_seen']['N=2'])}；N＝4（(4,4)(4,8)）：{cis(o['rise_seen']['N=4'])}。",
         f"- **N＝8（新）rise8：{cis(r['rise8'])}**；C0 在 N＝8 的 MIP 水準（n∈{{200,800}}，已發布）：{f3(o['c0_n8_mip_level_n200_800'])}，即上升的餘地約 {f3(1 - o['c0_n8_mip_level_n200_800'])}。",
         "- 逐配置的上升：" + "；".join(f"{k} {cis(v)}" for k, v in o["rise_by_config"].items()), "",
         rule_line(f"E2 對 H2『8 臂時 MIP 的上升仍在』（區間下界 ＞ {E2_RISE_CONS} → consistent；上界 ＜ {E2_RISE_INCONS} → inconsistent）", r["phrase"]), "",
         "## E2-2 逐配置逐 n（12 seed 平均；失敗率＝1 − 截斷後正規化成功率；並列報告，不進規則）", "",
         "| 配置 | n | 來源 | FM 失敗率 | MIP 失敗率 | 多出失敗率（FM 成功 − MIP 成功，區間） |", "|---|---|---|---|---|---|"]
    for x in o["table"]:
        t.append(f"| ({x['config'][0]},{x['config'][1]}) | {x['n']} | {x['source']} | {f3(x['fail_fm'])} | {f3(x['fail_mip'])} | {cis(x['excess'])} |")
    t += ["", "## E2-3 AUC 版本（四個 n；並列報告，不進規則；N＝8 的 n＝50 兩個方法都差，不與 N＝2、4 直接比大小）", "", "| 配置與方法 | AUC |", "|---|---|"]
    for k, v in o["auc"].items():
        t.append(f"| {k} | {cis(v)} |")
    t += ["", "MIP 的 AUC 上升（C1 的 AUC − 已發布 C0 的 AUC，逐 seed 配對）：" + "；".join(f"{k} {cis(v)}" for k, v in o["auc_rise_mip"].items()), "",
          "## E2-4 次要規則：多出失敗率是否按 1/N（形狀檢查；FM 接近天花板，N＝2→4 已比 1/N 陡）", "",
          f"- N＝2：{cis(o['x2'])}；N＝4：{cis(sr['x4'])}；N＝8：{cis(sr['x8'])}；N＝8 減 N＝4（Welch）：{cis(sr['d_vs_n4'])}；N＝8 減 N＝4 的一半（{f4(sr['x4_half'])}）：{cis(sr['d_vs_half'])}；形狀：{sr['shape']}",
          rule_line("E2 次要：對『N＝8 的多出失敗率約為 N＝4 的一半（按 1/N）』", sr["phrase"]), ""]
    return "\n".join(t)


def render_e3(o):
    g = o["groups"]
    t = ["# narm 追加實驗 E3：學習率（additional experiment；未登記；規則在結果前寫定）", "", STATEMENT, "",
         "設計摘要：(1,32)、n＝200、C0；MIP-L（minmax、寬 1024、48,000 步）與 MIP（寬 512、24,000 步）各在 lr∈{3e-4, 1e-4}，seed 0–11，示範與評估任務與 lr＝1e-3 的已發布列相同。", "",
         f"分群（由已發布的 lr＝1e-3 MIP-L 列，用事後描述 5 的間隙規則）：低群 seed {g['low']}（平均 {f3(g['published_mean_low'])}），高群 seed {g['high']}（平均 {f3(g['published_mean_high'])}），最大間隙 {f3(g['max_gap'])}。", "",
         "## E3-1 每個 lr", "", "| lr | 低群 seed 平均 | 高群 seed 平均 | 12 seed 平均 | 最小／最大 | 回傳的標籤 | 尾段損失（低群／高群） | Spearman（成功率，尾段損失） | 新資料的分群（低群成員） |", "|---|---|---|---|---|---|---|---|---|"]
    for lr, v in o["per_lr"].items():
        t.append(f"| {lr} | {f3(v['mean_low'])} | {f3(v['mean_high'])} | {f3(v['mean_all'])} | {f3(v['min'])}／{f3(v['max'])} | {v['label']} | "
                 f"{v['tail_mean_low']:.5f}／{v['tail_mean_high']:.5f} | {f3(v['spearman_success_tail'])} | {v['members_low_group_again'] if v['members_low_group_again'] is not None else '沒有分群'} |")
    t += ["", f"MIP（對照，12 seed 平均）：已發布 lr＝1e-3 為 {f3(o['published_mean_M'])}；" + "；".join(f"lr＝{lr} 為 {f3(v['mean_M'])}" for lr, v in o["tables"].items()) + "。", "",
          "逐 seed 的 MIP-L 成功率（seed 0–11）：", "", "| lr | " + " | ".join(str(s) for s in SEEDS12) + " |", "|---|" + "---|" * 12,
          "| 1e-3（已發布） | " + " | ".join(f3(x) for x in o["published_success_L"]) + " |"]
    for lr, v in o["tables"].items():
        t.append(f"| {lr} | " + " | ".join(f3(x) for x in v["seed_success_L"]) + " |")
    t += ["", "## E3-2 規則", ""]
    for lr, v in o["per_lr"].items():
        t.append(rule_line(f"E3 lr＝{lr}（對「低群與學習率有關」；標籤＝{v['label']}）", v["phrase"]))
    t.append(rule_line(f"E3 兩個 lr 合併（標籤＝{o['rule']['label']}）", o["rule"]["phrase"]))
    t.append("")
    return "\n".join(t)


def render_e4(o):
    t = ["# narm 追加實驗 E4：閉環時 MIP 從哪裡碰桿（additional experiment；未登記；規則在結果前寫定）", "", STATEMENT, "",
         "設計摘要：C0 的 11 個配置，MIP n∈{800,3200}、MIP-L n＝3200，各 3 seed；重訓並逐列核對與已發布列相同；撞桿位置由記錄下來的末端路徑重建（執行器的 cross_y 在撞桿的臂上幾乎都是 NaN，見附錄）。"
         "u＝撞桿點的 |y| ÷ 桿半長（0.16）；u＜0.5 算「中央」；若撞桿點在桿上均勻分布，u＜0.5 的比例是 0.5。", "",
         "## E4-1 規則", "", "| 集合 | 有定義的單位／單位數 | u＜0.5 比例的中位數 | 比例 ≥ 0.5 的單位占比 | 比例 ≤ 0.5 的單位占比 | 回傳 |", "|---|---|---|---|---|---|"]
    for k, v in o["rule"]["sets"].items():
        t.append(f"| {k} | {v['n_defined']}／{v['n_units']} | {f3(v['median'])} | {f3(v['share_ge'])} | {f3(v['share_le'])} | {v['phrase']} |")
    t += ["", rule_line("E4 撞桿位置集中在桿的中央（三個集合都相同才回傳該句）", o["rule"]["combined"]),
          rule_line("E4 同一規則，拿掉事前看過的那一個單位 (MIP, n＝800, (4,4), seed 0) 之後", o["rule_without_seen_unit"]["combined"]),
          rule_line("E4 最終（兩者不同時回傳 these data cannot tell）", o["final"]), ""]
    t += ["## E4-2 描述（不進規則）", "", "| 集合 | 手臂回合數 | 撞桿數 | 撞桿比例 | 合併的 u＜0.25 比例 | 合併的 u＜0.5 比例 | 合併的 u 中位數 | 撞桿點 x 平均 | 執行器 cross_y 在撞桿臂上有限值的個數 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in o["descriptive"].items():
        t.append(f"| {k} | {v['arm_episodes']} | {v['collisions']} | {f3(v['collision_share'])} | {f3(v['pooled_share_below_0_25'])} | {f3(v['pooled_share_below_0_5'])} | {f3(v['pooled_median_u'])} | "
                 f"{f4(v['x_contact_mean'])} | {v['runner_cross_y_finite_among_collisions']} |")
    ed = [("%g" % x) if x is not None else "inf" for x in o["edges"]]
    t += ["", "撞桿點 u 的直方圖（區間邊界 " + "、".join(ed) + "；合併）：", ""]
    for k, v in o["descriptive"].items():
        t.append(f"- {k}：{v['hist_contact']}；閉環路徑第一次到桿平面（x＝0.80）時 u 的直方圖——撞桿的臂 {v['hist_plane']['collision']}、成功的臂 {v['hist_plane']['success']}、逾時的臂 {v['hist_plane']['timeout']}；"
                 f"從未到桿平面：{v['never_reach_plane']}")
    c = o["central_share_change_800_to_3200"]
    t += ["", "MIP 由 n＝800 到 n＝3200，「u＜0.5 比例」的逐單位變化（同配置同 seed；兩邊都有定義的單位）：" + (cis(c) if c else "單位不足") + "。", ""]
    return "\n".join(t)


RENDER = {"e1": render_e1, "e2": render_e2, "e3": render_e3, "e4": render_e4}
BUILD = {"e1": lambda res, pub: build_e1(res, pub), "e2": lambda res, pub: build_e2(res, pub), "e3": lambda res, pub: build_e3(res, pub), "e4": lambda res, pub: build_e4(res, pub)}


def render_failure(exp, failures):
    return "\n".join([f"# narm 追加實驗 {exp.upper()}：完整性檢查沒有通過，不輸出任何表或數字", "", f"失敗 {len(failures)} 項（最多列 60 項）：", ""] + [f"- {x}" for x in failures[:60]] + [""])


def run(exp, results, out_dir, published=None):
    res = Path(results)
    out_dir = Path(out_dir)
    md, js = out_dir / f"tierC_{exp}.md", out_dir / f"tierC_{exp}.json"
    for stale in (md, js):
        stale.unlink(missing_ok=True)
    pub = published if published is not None else load_published_all(ROOT if res == ROOT / "results" / "narm" else res.parent.parent)
    from dpm import provenance
    o = BUILD[exp](res, pub)
    o["provenance"] = dict(provenance.capture())
    o["constants"] = dict(E1_GAP_MIN=E1_GAP_MIN, E1_NULL_BAND=E1_NULL_BAND, E1_F_CONS=E1_F_CONS, E1_F_INCONS=E1_F_INCONS, E3_GONE_MEAN=E3_GONE_MEAN, E3_GONE_EACH=E3_GONE_EACH,
                          E3_GONE_COUNT=E3_GONE_COUNT, E3_LOW_MEAN=E3_LOW_MEAN, E3_LOW_EACH=E3_LOW_EACH, E3_LOW_COUNT=E3_LOW_COUNT, E3_HIGH_MEAN=E3_HIGH_MEAN,
                          E4_MIN_COLLIDERS=E4_MIN_COLLIDERS, E4_MIN_UNITS=E4_MIN_UNITS, E4_CENTRAL_U=E4_CENTRAL_U, E4_MED_CONS=E4_MED_CONS, E4_MED_INCONS=E4_MED_INCONS,
                          E4_SHARE_UNITS=E4_SHARE_UNITS)
    out_dir.mkdir(parents=True, exist_ok=True)
    if o["failures"]:
        md.write_text(render_failure(exp, o["failures"]) + "\n" + provenance.footer())
        js.write_text(json.dumps(dict(failures=o["failures"], inputs=o.get("inputs", []), provenance=o["provenance"]), indent=1, ensure_ascii=False))
        print(f"{exp}: integrity failures {len(o['failures'])}; only the failure list was written")
        return 1
    md.write_text(RENDER[exp](o) + "\n" + provenance.footer())
    js.write_text(json.dumps(o, indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    print(f"{exp}: wrote {md} and {js}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", required=True, choices=["e1", "e2", "e3", "e4", "all"])
    ap.add_argument("--results", default=str(ROOT / "results" / "narm"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "narm" / "tierC_describe"))
    a = ap.parse_args(argv)
    rc = 0
    for e in (["e1", "e2", "e3", "e4"] if a.exp == "all" else [a.exp]):
        rc |= run(e, a.results, a.out_dir)
    return rc


if __name__ == "__main__":
    sys.exit(main())
