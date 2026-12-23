"""Pilot summary + ANALYSIS_PLAN 10.3 (K1/K2) and 10.5 (grid rule). usage: summarize_s1.py <jsonl> [--g0 4]"""
import json, sys, math
from collections import defaultdict
import numpy as np

G0 = [10, 15, 25, 50, 100, 200, 400, 800, 1600, 3200]

def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]

def auc(ns, ss):
    x = np.log2(ns); s = np.clip(ss, 0, 1)
    return float(np.trapezoid(s, x) / (x[-1] - x[0]))

def grid_rule(mstar, g0):
    L = min(g0)
    R = 3200 if mstar is None else min([g for g in g0 if g >= 4 * mstar] or [3200])
    inner = [g for g in g0 if L < g < R]
    if len(inner) <= 3:
        pick = inner
    else:
        tgt = [2 ** (math.log2(L) + (math.log2(R) - math.log2(L)) * k / 4) for k in (1, 2, 3)]
        pick = []
        for t in tgt:
            c = sorted([g for g in inner if g not in pick], key=lambda g: (abs(math.log2(g) - math.log2(t)), g))
            pick.append(c[0])
    return sorted([L] + pick + [R])

def main(f, g0=G0):
    rows = load(f)
    S = defaultdict(list); P = defaultdict(list); E = defaultdict(list)
    for r in rows:
        k = (r["method"], r["n_links"], r["n_demos"])
        S[k].append(r["norm_success"]); P[k].append(r["probe_mid"]); E[k].append(r["probe_never"])
    methods = sorted({k[0] for k in S}); links = sorted({k[1] for k in S}); ns = sorted({k[2] for k in S})
    print(f"# {f}: {len(rows)} cells, seeds/cell = {sorted({len(v) for v in S.values()})}")
    for L in links:
        print(f"\n## n_links={L}   s-bar (norm success) per demo count; AUC; probe middle (seed mean) | never")
        print("method        " + " ".join(f"{n:>6d}" for n in ns) + "    AUC | " + " ".join(f"mid{n:>4d}" for n in ns))
        for m in methods:
            ss = [np.mean(S[(m, L, n)]) for n in ns]
            print(f"{m:13s} " + " ".join(f"{x:6.3f}" for x in ss) + f"  {auc(ns, ss):.3f} | " +
                  " ".join(f"{np.mean(P[(m, L, n)]):7.3f}" for n in ns) + "  never=" +
                  ",".join(f"{np.mean(E[(m, L, n)]):.2f}" for n in ns))
    lo, hi = ns[0], ns[-1]
    k1 = {L: min(np.mean(S[(m, L, lo)]) for m in methods) for L in links}
    k2 = {L: max(np.mean(S[(m, L, hi)]) for m in methods) for L in links}
    print(f"\nK1 (min over methods of s-bar at n_demos={lo}, need <0.9 for every n_links): {k1} -> {all(v < 0.9 for v in k1.values())}")
    print(f"K2 (max over methods at n_demos={hi}, need >=0.5): {k2} -> {all(v >= 0.5 for v in k2.values())}")
    pooled = {n: min(np.mean([np.mean(S[(m, L, n)]) for L in links]) for m in methods) for n in ns}
    mstar = None
    for n in ns:
        if all(pooled[x] >= 0.9 for x in ns if x >= n):
            mstar = n; break
    print(f"pooled min-over-methods s-bar: {pooled}; m* = {mstar}")
    print(f"grid by 10.5: {grid_rule(mstar, g0)}")
    secs = [r["secs"] for r in rows]
    print(f"cell secs: mean {np.mean(secs):.0f}, train {np.mean([r['secs_train'] for r in rows]):.0f}, "
          f"eval {np.mean([r['secs_eval'] for r in rows]):.0f}, probe {np.mean([r['secs_probe'] for r in rows]):.0f}, "
          f"demo/group {np.mean([r['secs_demo'] for r in rows]):.0f}")
    print("final loss mean by method:", {m: round(float(np.mean([r['final_loss'] for r in rows if r['method'] == m])), 4) for m in methods})

if __name__ == "__main__":
    g0 = G0 if "--g0" not in sys.argv else sorted(G0 + [int(sys.argv[sys.argv.index("--g0") + 1])])
    main(sys.argv[1], g0)
