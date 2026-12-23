"""diag34 arm manifest (single source of truth for the job script, the gate and the analysis; docs/ANALYSIS_PLAN_diag34.md s2).

What lives here: the arm table (which cells every arm runs, with which runner arguments), the expected result files / row keys,
the cost model (measured baseline secs x INFERRED multipliers), the file-path whitelist and the per-tag row checks the job script
calls after every runner call.  It never prints a success rate.

CLI (used by scripts/diag34_job.sh):
  plan --job w01|w2 [--arms A,B]      one line per runner call: kind|tag|method|outsub|links|n_demos|seed_start|seeds|rows|args|arm
  check --tag T [--sha SHA]           rows / fields / seed mapping / sha / git_dirty / expert check of results/diag34/<T>.jsonl (exit 0/1)
  health --tag T                      GPU health cell: finite final_loss, <= 2x the baseline cell's, expert >= 0.98 (exit 0/1)
  rowstat --tag T                     "<rows> <mean secs of the first 8 rows>"
  bound --tag T                       1.5 x upper-bound secs per cell for that tag (timing guard)
  wall --arm A                        expected wall hours of arm A (Wave 2 admission)
  assert-sigma --calib JSON           the sigma constants equal the calibration output (plan s3)
  done --ran A,B --skipped C --sha S  write results/diag34/wave2_done.json (the w2 job finished; which gate-approved arms ran / were skipped by the cap)
"""
import argparse, json, math, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/s1"
DG = ROOT / "results/diag34"
HEALTH = DG / "health"

METHODS_FM, METHODS_MIP, METHODS_DDPM = "FlowMatching", "MIP", "Diffusion"
NS = (200, 800)
SEEDS = tuple(range(8))
EXPERT_GATE = 0.98
PLAN_TAG = "analysis-plan-diag34"
TORCH_VERSION = "2.14.1+cu130"        # the baseline rows' torch (plan s2.5); every new row must carry the same
# files pinned by the tag (plan s10.3).  The job preflight also pins the plan file; the analysis / gate do NOT (s13 is filled in after the tag).
PINNED = ["scripts/diag34_job.sh", "scripts/diag34_gate.py", "scripts/diag34_arms.py", "scripts/diag34_repro_check.py", "scripts/analyze_diag34.py", "scripts/analyze_s1a.py"]
WAVE2_DONE = DG / "wave2_done.json"
SIG_BASE, SIG_A1, SIG_R1 = 0.02, 0.0124, 0.0324
UPPER_FACTOR = 1.5                    # timing guard: abort if the mean of the first 8 rows exceeds 1.5 x upper bound
WALL_RATIO = 0.556                    # wall / sum of row secs, workers=2 (ANALYSIS_PLAN_v3_ext s4, measured on ext)
WAVE2_CAP_H = 2.0                     # Wave 2 admission cap (expected wall)

BASE = {  # baseline setting per method (identical to the baseline rows, ext_driver.sh CFG_FM / CFG_MIP / CFG_DDPM)
    METHODS_FM: dict(lr=1e-3, act_norm="zscore", width=512, steps=24000, sample_steps=20),
    METHODS_MIP: dict(lr=1e-3, act_norm="minmax", width=256, steps=24000, sample_steps=20),
    METHODS_DDPM: dict(lr=1e-3, act_norm="zscore", width=512, steps=24000, sample_steps=20),
}
# baseline rows (read-only): D=34 seed 0-7 in *_newD; D=12 seed 0-4 in main_v3m_jit_*, seed 5-7 in *_s57
BASELINE_FILES = {m: [f"main_v3m_jit_{m}.jsonl", f"ext_jit_{m}_s57.jsonl", f"ext_jit_{m}_newD.jsonl"] for m in (METHODS_FM, METHODS_MIP, METHODS_DDPM)}
BASELINE_PATHS = {(RES / f).resolve() for fs in BASELINE_FILES.values() for f in fs}

# ------------------------------------------------------------------ arms
# mult: per method, (train x expected, train x upper), (other x expected, other x upper)  -- ALL INFERENCE, not measured (plan s7)
ONE = ((1, 1), (1, 1))
def _w(): return ((2, 4), (1, 1))
def _s(): return ((3, 3), (1, 1))
def _ws(): return ((6, 12), (1, 1))
def _c(): return ((1, 1), (5, 6))
def _all_fm(): return ((6, 12), (5, 6))

def _arm(name, wave, D, sigma, methods, family, desc, **kw):
    return dict(name=name, wave=wave, D=D, sigma=sigma, methods=methods, family=family, desc=desc, **kw)

def _methods(width=1, steps=None, sample=None, fm_only=False, ddpm=False, mult=None):
    """per-method override dict; width is a multiplier of each method's own baseline width"""
    out = {}
    for m in ((METHODS_DDPM,) if ddpm else ((METHODS_FM,) if fm_only else (METHODS_FM, METHODS_MIP))):
        o = {}
        if width != 1:
            o["width"] = BASE[m]["width"] * width
        if steps:
            o["steps"] = steps
        if sample and m in (METHODS_FM, METHODS_DDPM):
            o["sample_steps"] = sample
        out[m] = o
    return out

ARMS = {
    "A1": _arm("A1", 1, 34, SIG_A1, _methods(), "J", "sigma 0.02 -> 0.0124 (D=34)"),
    "R1": _arm("R1", 1, 12, SIG_R1, _methods(), "J", "sigma 0.02 -> 0.0324 (D=12)"),
    "C34": _arm("C34", 1, 34, SIG_BASE, _methods(sample=100, fm_only=True), "C", "FM Euler steps 20 -> 100 (D=34)"),
    "W34": _arm("W34", 1, 34, SIG_BASE, _methods(width=4), "K", "width x4 (D=34)"),
    "S34": _arm("S34", 1, 34, SIG_BASE, _methods(steps=72000), "K", "steps 24000 -> 72000 (D=34)"),
    "A1v": _arm("A1v", 1, 34, SIG_A1, _methods(ddpm=True), "V", "DDPM-v, sigma 0.0124 (D=34), descriptive only"),
    "R1v": _arm("R1v", 1, 12, SIG_R1, _methods(ddpm=True), "V", "DDPM-v, sigma 0.0324 (D=12), descriptive only"),
    "W12": _arm("W12", 2, 12, SIG_BASE, _methods(width=4), "K", "width x4 (D=12 control)"),
    "S12": _arm("S12", 2, 12, SIG_BASE, _methods(steps=72000), "K", "steps x3 (D=12 control)"),
    "C12": _arm("C12", 2, 12, SIG_BASE, _methods(sample=100, fm_only=True), "C", "FM Euler 100 (D=12 control)"),
    "WS34": _arm("WS34", 2, 34, SIG_BASE, _methods(width=4, steps=72000), "K", "width x4 + steps x3 (D=34)"),
    "ALL34": _arm("ALL34", 2, 34, SIG_A1, {METHODS_FM: dict(width=2048, steps=72000, sample_steps=100), METHODS_MIP: dict(width=1024, steps=72000)}, "X",
                  "sigma 0.0124 + width x4 + steps x3 (+ FM Euler 100 only on FM) (D=34)"),
}
WAVE1_ORDER = ["A1", "R1", "C34", "W34", "S34", "A1v", "R1v"]          # cheap first; descriptive DDPM-v last so the 5.5 h cap cuts it first
WAVE2_ORDER = ["ALL34", "C12", "W12", "S12", "WS34"]                   # pre-written priority list (plan s2.4); the gate re-orders it by the 'decisive controls first' rule
WAVE1_MAIN = ["A1", "R1", "C34", "W34", "S34"]
CONTROL_OF = {"W34": "W12", "S34": "S12", "C34": "C12"}
MULT = {  # arm -> method -> (train(e,u), other(e,u)); default ONE
    "W34": _w(), "W12": _w(), "S34": _s(), "S12": _s(), "WS34": _ws(), "C34": _c(), "C12": _c()}


def mult_of(arm, method):
    if arm == "ALL34":
        return _all_fm() if method == METHODS_FM else _ws()
    return MULT.get(arm, ONE)


def arm_cfg(arm, method):
    """effective runner setting of (arm, method): baseline + overrides + sigma"""
    a = ARMS[arm]
    c = dict(BASE[method]); c.update(a["methods"][method]); c["sigma"] = a["sigma"]; c["D"] = a["D"]
    return c


def tag_of(arm, method):
    return f"dg34_{arm}_{method}"


def arm_tags(arm):
    return [tag_of(arm, m) for m in ARMS[arm]["methods"]]


def arm_args(arm, method):
    c = arm_cfg(arm, method)
    return (f"--lr 1e-3 --act_norm {c['act_norm']} --width {c['width']} --steps {c['steps']} --sample_steps {c['sample_steps']} "
            f"--q0_jitter {c['sigma']} --q0_jitter_mode full --q0_jitter_train")


def base_args(method, sigma=SIG_BASE, **ov):
    c = dict(BASE[method]); c.update(ov)
    return (f"--lr 1e-3 --act_norm {c['act_norm']} --width {c['width']} --steps {c['steps']} --sample_steps {c['sample_steps']} "
            f"--q0_jitter {sigma} --q0_jitter_mode full --q0_jitter_train")


# ------------------------------------------------------------------ specs per tag (what check/health verify)
REPRO2_TAG = "dg34_repro2_FlowMatching"


def tag_specs():
    S = {}
    for arm in ARMS:
        for m in ARMS[arm]["methods"]:
            c = arm_cfg(arm, m)
            S[tag_of(arm, m)] = dict(kind="arm", arm=arm, method=m, links=[c["D"]], ns=list(NS), seeds=list(SEEDS), cfg=c, dir=DG)
    for m in (METHODS_FM, METHODS_MIP):
        c = dict(BASE[m]); c["sigma"] = SIG_BASE
        S[f"dg34_repro_{m}"] = dict(kind="repro", arm="repro", method=m, links=[12, 34], ns=list(NS), seeds=[0], cfg=c, dir=DG)
    c2 = dict(BASE[METHODS_FM]); c2["sigma"] = SIG_BASE                       # w2 start: one cell again (plan s8.1), vs ext_jit_FlowMatching_newD
    S[REPRO2_TAG] = dict(kind="repro", arm="repro2", method=METHODS_FM, links=[34], ns=[200], seeds=[0], cfg=c2, dir=DG)
    cw = dict(BASE[METHODS_FM]); cw.update(width=2048); cw["sigma"] = SIG_BASE
    cs = dict(BASE[METHODS_MIP]); cs.update(steps=72000); cs["sigma"] = SIG_BASE
    S["dg34_health_W"] = dict(kind="health", arm="health_W", method=METHODS_FM, links=[34], ns=[200], seeds=[0], cfg=cw, dir=HEALTH)
    S["dg34_health_S"] = dict(kind="health", arm="health_S", method=METHODS_MIP, links=[34], ns=[200], seeds=[0], cfg=cs, dir=HEALTH)
    return S

TAGSPEC = tag_specs()


# ------------------------------------------------------------------ whitelist reader
class PathError(Exception):
    pass


def allowed_path(p, allow_health=False):
    """analysis whitelist: results/diag34/dg34_*.jsonl (direct children) and the baseline files; nothing else."""
    r = Path(p).resolve()
    if r in BASELINE_PATHS:
        return True
    if r.parent == DG.resolve() and r.name.startswith("dg34_") and r.suffix == ".jsonl":
        return True
    if allow_health and r.parent == HEALTH.resolve() and r.name.startswith("dg34_health_") and r.suffix == ".jsonl":
        return True
    return False


def read_wave2_done():
    """results/diag34/wave2_done.json written by the w2 job when it finished (plan s2.4); None if the file does not exist.  Contains arm names only."""
    if not WAVE2_DONE.exists():
        return None
    return json.loads(WAVE2_DONE.read_text())


def pinned_diff(root=None, tag=PLAN_TAG, files=None):
    """names of pinned files whose working-tree content differs from the tag (plan s10.3: scripts may not change after the tag).
    [] if the tag does not exist (pre-tag development: nothing to compare with)."""
    root = Path(root or ROOT)
    files = list(files or PINNED)
    try:
        if subprocess.run(["git", "rev-parse", "-q", "--verify", f"{tag}^{{commit}}"], cwd=root, capture_output=True).returncode != 0:
            return []
        r = subprocess.run(["git", "diff", "--name-only", tag, "--", *files], cwd=root, capture_output=True, text=True)
    except OSError as e:
        return [f"git 無法執行：{e}"]
    if r.returncode != 0:
        return [f"git diff 失敗：{r.stderr.strip()[:80]}"]
    return [l for l in r.stdout.splitlines() if l.strip()]


def read_rows(p, allow_health=False):
    if not allowed_path(p, allow_health):
        raise PathError(f"路徑不在白名單（只許 results/diag34/dg34_*.jsonl 與基準檔）：{p}")
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def tag_path(tag):
    return TAGSPEC[tag]["dir"] / f"{tag}.jsonl"


def baseline_rows(method):
    out = []
    for f in BASELINE_FILES[method]:
        out += [r for r in read_rows(RES / f) if r["n_links"] in (12, 34) and r["n_demos"] in NS]
    return out


def baseline_table(methods=(METHODS_FM, METHODS_MIP, METHODS_DDPM)):
    """{(method, D, n, seed_idx): row}; duplicates are an error"""
    tab = {}
    for m in methods:
        for r in baseline_rows(m):
            k = (m, r["n_links"], r["n_demos"], r["seed_idx"])
            if k in tab:
                raise ValueError(f"重複基準列 {k}")
            tab[k] = r
    return tab


# ------------------------------------------------------------------ cost model (measured baseline x inferred multipliers)
def base_cost(tab=None):
    """{(method, D): (train secs, other secs)} = means over the 16 baseline rows (n in {200,800} x 8 seeds)"""
    tab = tab or baseline_table()
    out = {}
    for m in (METHODS_FM, METHODS_MIP, METHODS_DDPM):
        for D in (12, 34):
            rr = [r for (mm, d, n, s), r in tab.items() if mm == m and d == D]
            assert len(rr) == 16, (m, D, len(rr))
            tr = sum(r["secs_train"] for r in rr) / 16
            tot = sum(r["secs"] for r in rr) / 16
            out[(m, D)] = (tr, tot - tr)
    return out


def arm_cost_secs(arm, cost=None):
    """(expected secs, upper secs) of the whole arm (all its cells)"""
    cost = cost or base_cost()
    a = ARMS[arm]; e = u = 0.0
    for m in a["methods"]:
        tr, ot = cost[(m, a["D"])]; (te, tu), (oe, ou) = mult_of(arm, m)
        e += 16 * (tr * te + ot * oe); u += 16 * (tr * tu + ot * ou)
    return e, u


def arm_wall_hours(arm, cost=None):
    e, u = arm_cost_secs(arm, cost)
    return e * WALL_RATIO / 3600, u * WALL_RATIO / 3600


def cell_secs_upper(tag, cost=None):
    """upper-bound secs of ONE cell of this tag (timing guard)"""
    cost = cost or base_cost()
    sp = TAGSPEC[tag]; m = sp["method"]; D = sp["links"][-1] if sp["kind"] != "repro" else 34
    tr, ot = cost[(m, D)]
    if sp["kind"] == "arm":
        (_, tu), (_, ou) = mult_of(sp["arm"], m)
    elif tag == "dg34_health_W":
        tu, ou = 4, 1
    elif tag == "dg34_health_S":
        tu, ou = 3, 1
    else:
        tu, ou = 1, 1
    return tr * tu + ot * ou


# ------------------------------------------------------------------ plan (job lines)
def plan(job, arms=None):
    lines = []
    def line(kind, tag, arm, links, ns, ss, seeds, args):
        sp = TAGSPEC[tag]
        rows = len(links.split(",")) * len(ns.split(",")) * seeds
        outsub = "health" if kind == "health" else ""
        lines.append("|".join(map(str, (kind, tag, sp["method"], outsub, links, ns, ss, seeds, rows, args, arm))))
    if job == "w01":
        for m in (METHODS_FM, METHODS_MIP):                                         # Wave 0: reproduction check
            line("repro", f"dg34_repro_{m}", "repro", "12,34", "200,800", 0, 1, base_args(m))
        line("health", "dg34_health_W", "health_W", "34", "200", 0, 1, base_args(METHODS_FM, width=2048))
        line("health", "dg34_health_S", "health_S", "34", "200", 0, 1, base_args(METHODS_MIP, steps=72000))
        seq = WAVE1_ORDER
    elif job == "w2":
        seq = arms if arms is not None else []
        if seq:                                                                       # w2 start: reproduce one cell again (env drift between w01 and w2)
            line("repro", REPRO2_TAG, "repro2", "34", "200", 0, 1, base_args(METHODS_FM))
    else:
        raise ValueError(job)
    for arm in seq:
        for m in ARMS[arm]["methods"]:
            line("arm", tag_of(arm, m), arm, str(ARMS[arm]["D"]), "200,800", 0, 8, arm_args(arm, m))
    return lines


# ------------------------------------------------------------------ row checks
def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def check_tag(tag, sha=None, allow_partial=False, rows=None, expert=True):
    """returns (problems, info). rows=None reads the file. Never returns a success rate.
    expert=False: the expert gate is NOT a problem here (the analysis voids the arm under N4 instead of stopping everything)."""
    sp = TAGSPEC[tag]; c = sp["cfg"]
    if rows is None:
        rows = read_rows(tag_path(tag), allow_health=True)
    probs = []
    exp = {(sp["method"], D, n, s) for D in sp["links"] for n in sp["ns"] for s in sp["seeds"]}
    keys = [(r.get("method"), r.get("n_links"), r.get("n_demos"), r.get("seed_idx")) for r in rows]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    miss, extra = sorted(exp - set(keys)), sorted(set(keys) - exp)
    if dup or extra or (miss and not allow_partial):
        probs.append(f"{tag}: 列數 {len(rows)}（預期 {len(exp)}）；重複 {dup[:3]}；缺格 {len(miss)} {miss[:2]}；多餘 {extra[:3]}")
    need = ["seed", "eval_seed", "demo_seed", "norm_success", "expert_success", "final_loss", "n_params", "mmd", "git_sha", "git_dirty", "secs"]
    for r in rows:
        bad = [k for k in need if k not in r]
        if bad:
            probs.append(f"{tag}: 欄位缺漏 {bad}"); break
        if r["seed"] != 140000 + r["seed_idx"] or r["eval_seed"] != 140500 + r["seed_idx"] or r["demo_seed"] != 240000 + r["seed_idx"]:
            probs.append(f"{tag}: seed 對應不符 {r['seed_idx']}"); break
        want = dict(q0_jitter=c["sigma"], q0_jitter_mode="full", q0_jitter_train=True, bar_half=0.16, T=60, eval_eps=100, probe_n=1000,
                    device="cuda", steps=c["steps"], const_goal=False)
        got = {k: r.get(k) for k in want}
        if got != want:
            probs.append(f"{tag}: 設定欄位不符 {sorted(k for k in want if got[k] != want[k])}"); break
        dflt = dict(width=256, act_norm="minmax", lr=1e-3, sample_steps=20)         # the runner writes these only when non-default
        got2 = {k: r.get(k, dflt[k]) for k in dflt}
        if got2 != {k: c[k] for k in dflt}:
            probs.append(f"{tag}: width/act_norm/lr/sample_steps 不符 {got2}"); break
        if r.get("torch_version") != TORCH_VERSION:
            probs.append(f"{tag}: torch_version {r.get('torch_version')}（預期 {TORCH_VERSION}）"); break
        if expert and r["expert_success"] < EXPERT_GATE:
            probs.append(f"{tag}: expert_success {r['expert_success']:.2f} < {EXPERT_GATE}"); break
        if r["git_dirty"] is not False:
            probs.append(f"{tag}: git_dirty={r['git_dirty']}"); break
    shas = {r.get("git_sha") for r in rows}
    if len(shas) > 1 or (sha and shas and shas != {sha}):
        probs.append(f"{tag}: git_sha {sorted(map(str, shas))}（預期 {sha or '單一值'}）")
    info = dict(rows=len(rows), expected=len(exp), complete=not miss, shas=sorted(map(str, shas)))
    return probs, info


def health_tag(tag):
    probs, info = check_tag(tag)
    r = read_rows(tag_path(tag), allow_health=True)
    sp = TAGSPEC[tag]
    if len(r) == 1:
        base = baseline_table((sp["method"],))[(sp["method"], sp["links"][0], sp["ns"][0], sp["seeds"][0])]
        fl = r[0]["final_loss"]
        if not _finite(fl):
            probs.append(f"{tag}: final_loss 不是有限值")
        elif fl > 2 * base["final_loss"]:
            probs.append(f"{tag}: final_loss {fl:.4g} > 2 x 基準格 {base['final_loss']:.4g}")
        info["loss_ratio"] = (fl / base["final_loss"]) if _finite(fl) else None
    return probs, info


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--job", required=True); p.add_argument("--arms", default=None)
    for c in ("check", "health", "rowstat", "bound"):
        p = sub.add_parser(c); p.add_argument("--tag", required=True); p.add_argument("--sha", default=None)
    p = sub.add_parser("wall"); p.add_argument("--arm", required=True)
    p = sub.add_parser("assert-sigma"); p.add_argument("--calib", required=True)
    p = sub.add_parser("done"); p.add_argument("--ran", default=""); p.add_argument("--skipped", default=""); p.add_argument("--sha", default=""); p.add_argument("--out", default=str(WAVE2_DONE))
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        arms = None if a.arms is None else [x for x in a.arms.split(",") if x]
        for l in plan(a.job, arms):
            print(l)
        return 0
    if a.cmd == "check":
        probs, info = check_tag(a.tag, a.sha)
        print(f"check {a.tag}: rows={info['rows']}/{info['expected']} sha={[s[:7] for s in info['shas']]}", *probs, sep="\n  " if probs else "")
        return 1 if probs else 0
    if a.cmd == "health":
        probs, info = health_tag(a.tag)
        print(f"health {a.tag}: rows={info['rows']}/{info['expected']} loss_ratio={info.get('loss_ratio')}", *probs, sep="\n  " if probs else "")
        return 1 if probs else 0
    if a.cmd == "rowstat":
        f = tag_path(a.tag)
        rows = read_rows(f, allow_health=True) if f.exists() else []
        first = rows[:8]
        print(len(rows), f"{sum(r['secs'] for r in first) / len(first):.1f}" if len(first) >= 8 else "-")
        return 0
    if a.cmd == "bound":
        print(f"{UPPER_FACTOR * cell_secs_upper(a.tag):.1f}")
        return 0
    if a.cmd == "wall":
        print(f"{arm_wall_hours(a.arm)[0]:.4f}")
        return 0
    if a.cmd == "done":
        sp = lambda x: [y for y in x.split(",") if y]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(ran=sp(a.ran), skipped=sp(a.skipped), sha=a.sha, finished=True), indent=1))
        print("wrote", a.out)
        return 0
    if a.cmd == "assert-sigma":
        cal = json.load(open(a.calib))["solved"]
        got = (cal["D34_to_D12"]["sigma_rounded"], cal["D12_to_D34"]["sigma_rounded"])
        ok = got == (SIG_A1, SIG_R1)
        print(f"sigma calib {got} vs plan {(SIG_A1, SIG_R1)}: {'ok' if ok else 'MISMATCH'}")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
