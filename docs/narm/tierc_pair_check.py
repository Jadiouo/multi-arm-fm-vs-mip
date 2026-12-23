#!/usr/bin/env python3
"""Pairing check for the tier C run_s2 experiments E2 and E3 (docs/narm/tierC_addendum_6.md, s7).

usage: python docs/narm/tierc_pair_check.py --new <worktree>/results/narm/tierC/<tag>.jsonl --main-root <root>/results/narm

Every row of --new is compared with the published row of the SAME cell (method, n_arms, n_links, n_demos, seed_idx) of the main sweep (C0: <main-root>/main/*.jsonl; the
width-1024 MIP-L runs of E3 are compared with the main-sweep MIP row, as capmatch_pair_check.py does, because the demos of a cell do not depend on the model):
  coupling C0 (E3):  demo_sha, eval_seed, seed, demo_seed must be equal.
  coupling C1 (E2):  eval_seed, seed, demo_seed must be equal to the C0 row of the same cell (N = 8 has no published C1 row); demo_sha must DIFFER from it (the
                     same-side demos are not the independent ones - equal would mean the coupling was not applied); the FM and MIP rows of one cell in --new must
                     share demo_sha.
Prints only counts, cell coordinates and field NAMES - never a success rate or any other result column.  Exit 0 ok, 1 any problem (duplicate cell, missing counterpart,
unreadable / empty file, missing main directory).  Standard library only.
"""
import argparse, glob, json, os, sys

CELL = ("method", "n_arms", "n_links", "n_demos", "seed_idx")
SEEDS = ("eval_seed", "seed", "demo_seed")
MAXSHOW = 10


def rows(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", required=True)
    ap.add_argument("--main-root", required=True)
    a = ap.parse_args(argv)
    try:
        new = rows(a.new)
    except (OSError, ValueError) as e:
        print(f"PAIR CHECK FAIL: cannot read --new file ({type(e).__name__})")
        return 1
    if not new:
        print("PAIR CHECK FAIL: --new file is empty (0 rows)")
        return 1
    files = sorted(glob.glob(os.path.join(a.main_root, "main", "*.jsonl")))
    if not files:
        print(f"PAIR CHECK FAIL: no *.jsonl under {os.path.join(a.main_root, 'main')}")
        return 1
    pub = {}
    for f in files:
        for r in rows(f):
            if r.get("coupling") == "C0" and r.get("method") in ("MIP", "FlowMatching"):
                pub[tuple(r.get(k) for k in CELL)] = {k: r.get(k) for k in SEEDS + ("demo_sha",)}
    problems, seen, bad_cells, by_cell = [], set(), 0, {}
    for r in new:
        k = tuple(r.get(c) for c in CELL)
        coords = dict(zip(CELL, k))
        if k in seen:
            problems.append((coords, "duplicated cell in the new file")); bad_cells += 1; continue
        seen.add(k)
        p = pub.get(k)
        if p is None:
            problems.append((coords, "no main-sweep row for this cell")); bad_cells += 1; continue
        diff = [f for f in SEEDS if r.get(f) != p[f]]
        if r.get("coupling") == "C0":
            if r.get("demo_sha") != p["demo_sha"]:
                diff.append("demo_sha")
        elif r.get("coupling") == "C1":
            if r.get("demo_sha") == p["demo_sha"]:
                diff.append("demo_sha (equal to the independent-demo row: coupling not applied)")
            by_cell.setdefault(k[1:], set()).add(r.get("demo_sha"))
        else:
            diff.append("coupling")
        if diff:
            problems.append((coords, "differs: " + ",".join(diff))); bad_cells += 1
    for c, shas in by_cell.items():
        if len(shas) != 1:
            problems.append((dict(zip(CELL[1:], c)), "methods of one cell do not share demo_sha")); bad_cells += 1
    ok = not problems
    print(f"pair check {'ok' if ok else 'FAIL'}: compared {len(new)} rows with the main sweep (C0 rows), {bad_cells} problems")
    for c, t in problems[:MAXSHOW]:
        print(f"  cell {c} {t}")
    if len(problems) > MAXSHOW:
        print(f"  ... and {len(problems) - MAXSHOW} more")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
