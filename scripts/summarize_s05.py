"""Summaries for S0.5 (reads results/s0_5/*.jsonl, writes *.txt tables).
  python scripts/summarize_s05.py e1|e2|e3 <tag> [<tag> ...]
Pre-registered rules (see PROGRESS.md 'S0.5 事先規則' and docs/ANALYSIS_PLAN.md):
  E1 select: lowest mean collision; within pooled seed std of eps -> eps.
  E2 separation: FM - r >= 0.10 and min_seed(FM) > max_seed(r), for r in {BC, MIP}.
  N90: smallest grid n* with s(n') >= 0.9 for all n' >= n*, log-linear interpolation; n* = grid min -> left-censored.
  AUC: trapezoid of s over log2 n, divided by the log2 range.
"""
import json, sys
from pathlib import Path
import numpy as np

R = Path("results/s0_5")


def load(tags):
    rows = []
    for t in tags:
        rows += [json.loads(l) for l in (R / f"{t}.jsonl").read_text().splitlines()]
    return rows


def key(r):
    return r["method"] + ("[" + r["param"] + "]" if r["param"] != "-" else "")


def ms(v, f="{:.3f}"):
    v = np.asarray(v, float)
    return (f + " ± " + f).format(v.mean(), v.std())


def pooled_mid_ci(rs, n_boot=2000, seed=0):
    """Stratified bootstrap: resample probe samples within each seed, average the per-seed middle fractions."""
    rng = np.random.default_rng(seed)
    mids = [(np.abs(np.asarray(r["probe_lat"])) <= 0.3).astype(float) for r in rs]
    b = [np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in mids]) for _ in range(n_boot)]
    return float(np.mean([m.mean() for m in mids])), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def table(rows, groupby):
    L = ["| group | n seeds | success | collision | probe left | probe middle (per-seed) | probe middle pooled [95% CI] | probe right | mode TV | jerk | mean secs |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault(groupby(r), []).append(r)
    for g, rs in groups.items():
        m, lo, hi = pooled_mid_ci(rs)
        L.append(f"| {g} | {len(rs)} | {ms([r['success'] for r in rs])} | {ms([r['collision'] for r in rs])} | "
                 f"{ms([r['probe_left'] for r in rs], '{:.2f}')} | {ms([r['probe_mid'] for r in rs], '{:.2f}')} | "
                 f"{m:.3f} [{lo:.3f}, {hi:.3f}] | {ms([r['probe_right'] for r in rs], '{:.2f}')} | "
                 f"{np.nanmean([r['mode_tv'] for r in rs]):.3f} | {np.mean([r['jerk'] for r in rs]):.1f} | {np.mean([r['secs'] for r in rs]):.0f} |")
    return L, groups


def e1(tags):
    rows = load(tags)
    L, g = table(rows, key)
    L = ["# E1 DDPM parameterisation (D=2, base toy, 200 demos)", ""] + L + [""]
    col = {k: np.array([r["collision"] for r in v]) for k, v in g.items()}
    best = min(col, key=lambda k: col[k].mean())
    ke = "Diffusion[eps]"
    pooled = np.sqrt((col[best].var() + col[ke].var()) / 2)
    gap = col[ke].mean() - col[best].mean()
    pick = ke if (best == ke or gap <= pooled) else best
    L.append(f"lowest collision: {best} ({col[best].mean():.3f}); eps {col[ke].mean():.3f}; gap {gap:.3f}; pooled std {pooled:.3f} -> SELECTED: {pick}")
    return L


def sep(g, a, b):
    sa = np.array([r["success"] for r in g[a]]); sb = np.array([r["success"] for r in g[b]])
    return sa.mean() - sb.mean(), sa.min() > sb.max()


def e2(tags):
    rows = load(tags)
    L, g = table(rows, key)
    L = ["# E2 narrow-start symmetric variant (D=2, 200 demos)", ""] + L + [""]
    fm = "FlowMatching"
    ok = []
    for r in ("BC-MLP", "MIP"):
        d, nov = sep(g, fm, r)
        ok.append(d >= 0.10 and nov)
        L.append(f"FM - {r}: success gap {d:+.3f}, FM min-seed > {r} max-seed: {nov} -> {'separated' if ok[-1] else 'not separated'}")
    dd = [k for k in g if k.startswith("Diffusion")][0]
    d, nov = sep(g, fm, dd); L.append(f"(info) FM - {dd}: {d:+.3f}, no-overlap {nov}")
    L.append("E2 verdict: " + ("SEPARATED" if all(ok) else "PARTIAL" if any(ok) else "NOT SEPARATED"))
    return L


def curve(rows, k):
    ns = sorted({r["n_demos"] for r in rows})
    s = np.array([np.mean([r["success"] for r in rows if key(r) == k and r["n_demos"] == n]) for n in ns])
    return np.array(ns), s


def n90(ns, s, thr=0.9):
    ok = s >= thr
    j = None
    for i in range(len(ns)):
        if ok[i:].all():
            j = i; break
    if j is None:
        return float(ns[-1]), "right-censored (>%d)" % ns[-1]
    if j == 0:
        return float(ns[0]), "LEFT-censored (<=%d)" % ns[0]
    x0, x1 = np.log(ns[j - 1]), np.log(ns[j]); w = (thr - s[j - 1]) / max(s[j] - s[j - 1], 1e-9)
    return float(np.exp(x0 + w * (x1 - x0))), "ok"


def auc(ns, s):
    x = np.log2(ns)
    y = np.clip(s, 0, 1)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)) / (x[-1] - x[0]))


def e3(tags):
    rows = load(tags)
    var = sorted({r["variant"] for r in rows})
    L = []
    for v in var:
        rv = [r for r in rows if r["variant"] == v]
        L += [f"# E3 data-efficiency, variant={v}, demos {sorted({r['n_demos'] for r in rv})}", ""]
        ks = sorted({key(r) for r in rv})
        ns = sorted({r["n_demos"] for r in rv})
        L.append("| method | " + " | ".join(f"n={n} succ (coll)" for n in ns) + " | N90 | AUC (mean) | AUC per-seed std |")
        L.append("|---|" + "---|" * (len(ns) + 3))
        aucs = {}
        for k in ks:
            n_, s_ = curve(rv, k)
            cells = []
            for n in ns:
                rr = [r for r in rv if key(r) == k and r["n_demos"] == n]
                cells.append(f"{np.mean([r['success'] for r in rr]):.3f} ({np.mean([r['collision'] for r in rr]):.3f})")
            seeds = sorted({r["seed_idx"] for r in rv})
            per = []
            for sd in seeds:
                ss = np.array([np.mean([r["success"] for r in rv if key(r) == k and r["n_demos"] == n and r["seed_idx"] == sd]) for n in ns])
                per.append(auc(np.array(ns), ss))
            N, tag = n90(n_, s_)
            aucs[k] = (auc(n_, s_), np.std(per))
            L.append(f"| {k} | " + " | ".join(cells) + f" | {N:.1f} {tag} | {aucs[k][0]:.3f} | {aucs[k][1]:.3f} |")
        rng_ = max(a for a, _ in aucs.values()) - min(a for a, _ in aucs.values())
        ps = np.sqrt(np.mean([sd ** 2 for _, sd in aucs.values()]))
        L.append(f"\nAUC range across methods {rng_:.3f} vs 2x pooled seed std {2*ps:.3f} -> AUC discriminates: {rng_ > 2*ps}\n")
    return L


if __name__ == "__main__":
    fn = dict(e1=e1, e2=e2, e3=e3)[sys.argv[1]]
    L = fn(sys.argv[3:])
    out = R / f"{sys.argv[2]}_table.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
