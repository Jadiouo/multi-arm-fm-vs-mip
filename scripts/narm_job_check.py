"""Helper of scripts/narm_job.sh (plan docs/ANALYSIS_PLAN_narm.md 13.4, 9 N1): parses a call list with run_s2's own parser and checks the
rows a call wrote. It NEVER prints a result value (no success rate, G, theta, no cross-method number): messages carry only counts,
field names and the configured (non-result) values.

  plan  CALLS_FILE [--root R]              one TSV line per call:  idx <TAB> tag <TAB> expected_rows <TAB> jsonl path
  check --line "<argv>" --sha S --torch V [--root R]   exit 0 ok / 41 mismatch (reasons on stdout)

CALLS_FILE: one run_s2 argv per line (whitespace separated, no quoting); blank lines and lines starting with # are ignored.
--root is the tree whose relative --out paths are meant (run_s2 resolves them against its own repo root)."""
import argparse, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_s2                                                    # the real parser: defaults / semantics cannot drift
from dpm import narm                                             # s3.1 calibration (sigma_for_rho)

DEFAULTS = run_s2.CFG_DEFAULTS if hasattr(run_s2, "CFG_DEFAULTS") else {}
CFG_EQ = ("bar_half", "T", "eval_eps", "coupling", "probe_n", "q0_jitter_mode", "rho_train", "rho_eval", "opt_sigma_train", "opt_sigma_eval",
          "train_seed_offset", "arm_perm")
SIGMA_017 = {2: 0.02062, 4: 0.01651, 8: 0.01247, 16: 0.00910, 32: 0.00654}   # ANALYSIS_PLAN_narm s3.1
ARG_NAME = {"opt_sigma_train": "sigma_train", "opt_sigma_eval": "sigma_eval"}            # row key -> argparse option name (others are equal)


def read_calls(path):
    out = []
    for n, l in enumerate(Path(path).read_text().splitlines(), 1):
        s = l.strip()
        if s and not s.startswith("#"):
            out.append((n, s.split()))
    return out


def parse_call(tokens):
    a = run_s2.parse(tokens)
    o = vars(a)
    run_s2.check_opts(o)
    return a, o


def expected(a, o):
    return len(run_s2.parse_configs(o)) * len(a.n_demos.split(",")) * a.seeds * len(a.methods.split(","))


def out_file(a, root):
    out = Path(a.out) if Path(a.out).is_absolute() else Path(root) / a.out
    return out / f"{a.tag}.jsonl"


def cmd_plan(args):
    seen = set()
    for n, tok in read_calls(args.calls):
        a, o = parse_call(tok)
        f = out_file(a, args.root)
        if f in seen:
            sys.exit(f"line {n}: output {f} is used by an earlier call (tag must be unique per call)")
        seen.add(f)
        print(f"{n}\t{a.tag}\t{expected(a, o)}\t{f}")


def same(x, y):
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    return x == y


def cmd_check(args):
    tok = args.line.split()
    a, o = parse_call(tok)
    f = out_file(a, args.root)
    want = expected(a, o)
    bad = []
    if not f.exists():
        print(f"FAIL: {f} does not exist")
        sys.exit(41)
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if len(rows) != want:
        bad.append(f"rows {len(rows)} != expected {want}")
    methods = a.methods.split(",")
    cfgs = set(run_s2.parse_configs(o))
    nds = {int(x) for x in a.n_demos.split(",")}
    sidx = set(range(a.seed_start, a.seed_start + a.seeds))
    mcfg = run_s2.method_cfgs(o, methods)
    cells, errs = {}, {}

    def err(name):
        errs[name] = errs.get(name, 0) + 1
    for r in rows:
        key = (r.get("method"), r.get("n_arms"), r.get("n_links"), r.get("n_demos"), r.get("seed_idx"))
        cells[key] = cells.get(key, 0) + 1
        if key[0] not in methods or (key[1], key[2]) not in cfgs or key[3] not in nds or key[4] not in sidx:
            err("cell outside the call")
        if r.get("git_dirty") is not False:
            err("git_dirty is not False")
        if r.get("git_sha") != args.sha:
            err("git_sha != pinned tag commit")
        if r.get("torch_version") != args.torch:
            err("torch_version")
        for k in CFG_EQ:
            av = o[ARG_NAME.get(k, k)]
            if not same(r.get(k, DEFAULTS.get(k)), av):
                err(k)
        if key[0] in mcfg:
            for k, v in mcfg[key[0]].items():
                if not same(r.get(k), v):
                    err(f"{key[0]}.{k}")
        if r.get("seed") != a.train_base + (key[4] if isinstance(key[4], int) else 0) or \
           r.get("eval_seed") != a.eval_base + (key[4] if isinstance(key[4], int) else 0) or \
           r.get("demo_seed") != (r.get("seed") or 0) + run_s2.DEMO_OFFSET:
            err("seed map")
        # ANALYSIS_PLAN_narm s3.1 [protocol]: per-joint sigma at rho0=0.017 must equal the frozen table
        for rk, sk in (("rho_train", "sigma_train"), ("rho_eval", "sigma_eval")):
            orho = o.get(rk)                                              # expected sigma from the call's rho, not the row's
            want_sig = SIGMA_017.get(key[2]) if orho == 0.017 and key[2] in SIGMA_017 else \
                (narm.sigma_for_rho(key[2], orho) if isinstance(orho, (int, float)) else None)
            if want_sig is not None and (not isinstance(r.get(sk), (int, float)) or abs(r[sk] - want_sig) > 1e-9):
                err(f"{sk} != s3.1 table")
        if r.get("argv") is None or list(r["argv"][1:]) != tok:
            err("argv != call list line")
    dup = sum(1 for v in cells.values() if v > 1)
    if dup:
        bad.append(f"{dup} duplicated cells")
    miss = [(m, n, k, nd, s) for (n, k) in cfgs for nd in nds for s in sidx for m in methods if (m, n, k, nd, s) not in cells]
    if miss and len(rows) == want:
        bad.append(f"{len(miss)} cells missing")
    for name, c in sorted(errs.items()):
        bad.append(f"{name}: {c} rows differ from the call/pin")
    if bad:
        print(f"FAIL {a.tag}: " + "; ".join(bad))
        sys.exit(41)
    print(f"check ok {a.tag}: rows={len(rows)}/{want}, fields ok (rho_train/rho_eval, bar_half, T, eval_eps, coupling, method cfg, seed map, "
          f"git_dirty=False, git_sha, torch_version, argv, no duplicates)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("calls")
    p.add_argument("--root", default=str(HERE.parent))
    c = sp.add_parser("check")
    c.add_argument("--line", required=True)
    c.add_argument("--sha", required=True)
    c.add_argument("--torch", required=True)
    c.add_argument("--root", default=str(HERE.parent))
    args = ap.parse_args()
    {"plan": cmd_plan, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
