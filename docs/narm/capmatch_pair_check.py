#!/usr/bin/env python3
"""Demo-pairing check for the width-and-steps-matched MIP experiment (docs/narm/tierB_addendum_3.md, s4).

usage: python docs/narm/capmatch_pair_check.py --new <worktree>/results/narm/capmatch/<tag>.jsonl --main-root <root>/results/narm

For every row of --new, finds the main-sweep MIP row of the SAME cell (coupling, n_arms, n_links, n_demos, seed_idx): C0 rows are looked up in
<main-root>/main/*.jsonl, C1 rows in <main-root>/c1/*.jsonl; then compares demo_sha, eval_seed, seed and demo_seed.
Prints ONLY: how many rows were compared, how many disagree / have no counterpart, and (at most 10) the cell and the field NAMES that differ.
It never prints a success rate or any other result column (only the four key fields above, and only their names, are ever looked at).
Exit 0: every row agrees.  Exit 1: any disagreement, any missing counterpart, a duplicated cell, an empty / unreadable --new file, or a missing main directory.
Standard library only.
"""
import argparse, glob, json, os, sys

CELL = ("coupling", "n_arms", "n_links", "n_demos", "seed_idx")
CMP = ("demo_sha", "eval_seed", "seed", "demo_seed")
SUBDIR = {"C0": "main", "C1": "c1"}
MAXSHOW = 10


def cell(r):
    return tuple(r.get(k) for k in CELL)


def read_rows(path):
    out = []
    with open(path) as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def load_main(main_root, coupling):
    """{cell: {field: value of the 4 compared fields}} of the MIP rows of the main sweep for this coupling; also the number of files read."""
    d = os.path.join(main_root, SUBDIR[coupling])
    files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
    idx, dup = {}, 0
    for f in files:
        for r in read_rows(f):
            if r.get("method") != "MIP" or r.get("coupling") != coupling:
                continue
            k = cell(r)
            if k in idx:
                dup += 1
            idx[k] = {f_: r.get(f_) for f_ in CMP}
    return idx, len(files), dup


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", required=True, help="results/narm/capmatch/<tag>.jsonl")
    ap.add_argument("--main-root", required=True, help="<root>/results/narm (contains main/ and c1/)")
    a = ap.parse_args(argv)

    problems = []          # (cell, text) ; text has field names only
    try:
        new = read_rows(a.new)
    except (OSError, ValueError) as e:
        print(f"PAIR CHECK FAIL: cannot read --new file ({type(e).__name__})")
        return 1
    if not new:
        print("PAIR CHECK FAIL: --new file is empty (0 rows)")
        return 1

    cache = {}
    seen = set()
    compared = bad = 0
    for r in new:
        k = cell(r)
        c = k[0]
        compared += 1
        if k in seen:
            bad += 1; problems.append((k, "duplicated cell in the new file")); continue
        seen.add(k)
        if c not in SUBDIR:
            bad += 1; problems.append((k, "coupling not C0/C1")); continue
        if c not in cache:
            cache[c] = load_main(a.main_root, c)
            if cache[c][1] == 0:
                print(f"PAIR CHECK FAIL: no *.jsonl under {os.path.join(a.main_root, SUBDIR[c])}")
                return 1
        m = cache[c][0].get(k)
        if m is None:
            bad += 1; problems.append((k, "no main-sweep MIP row for this cell")); continue
        diff = [f for f in CMP if r.get(f) != m[f]]
        if diff:
            bad += 1; problems.append((k, "differs: " + ",".join(diff)))
    dups = sum(v[2] for v in cache.values())
    if dups:
        problems.append((None, f"main sweep has {dups} duplicated MIP cell(s)"))
    ok = bad == 0 and not dups
    print(f"pair check {'ok' if ok else 'FAIL'}: compared {compared} rows, {bad} not matching"
          f" ({', '.join(f'{c}: main-sweep dir {SUBDIR[c]}/' for c in sorted(cache))})")
    for k, t in problems[:MAXSHOW]:
        print(f"  cell {dict(zip(CELL, k))} {t}" if k else f"  {t}")
    if len(problems) > MAXSHOW:
        print(f"  ... and {len(problems) - MAXSHOW} more")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
