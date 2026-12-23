"""Noise numbers for docs/rulers.md, measured on the v3 main sweep (read-only on results/s1/main_v3m_*.jsonl).

Measures, per version (fixed, jit):
  - single-cell seed sd: sd (ddof=1) over the 5 seeds of norm_success for each (method, D, n) cell (4x6x5 = 120 cells);
    reports median / mean / max.
  - per-seed H1-B slope sd: for each seed, AUC (trapezoid over log2 n, /log2(3200/10), clipped to [0,1]) of the per-seed
    normalized success; AUC_FM - AUC_MIP per D; OLS slope against ln D; sd (ddof=1) over the 5 per-seed slopes.
    (AUC/slope definitions mirror scripts/analyze_s1a.py; here per seed instead of seed-averaged.)
usage: .venv/bin/python scripts/rulers_noise.py   -> results/s1/rulers_noise.json
"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import provenance  # noqa: E402

OUT = ROOT / "results" / "s1"
METHODS = ["BC-MLP", "MIP", "Diffusion", "FlowMatching"]
LINKS = [2, 3, 5, 8, 12, 20]
GRID = [10, 50, 200, 800, 3200]
NSEED = 5
iM, iF = 1, 3
X = np.log2(GRID)


def load(ver):
    S = np.full((4, len(LINKS), len(GRID), NSEED), np.nan)
    for mi, m in enumerate(METHODS):
        for line in open(OUT / f"main_v3m_{ver}_{m}.jsonl"):
            r = json.loads(line)
            S[mi, LINKS.index(r["n_links"]), GRID.index(r["n_demos"]), r["seed_idx"]] = r["norm_success"]
    assert not np.isnan(S).any(), f"missing cells in {ver}"
    return S


def auc(sb):
    sb = np.clip(sb, 0, 1)
    return float(((sb[1:] + sb[:-1]) / 2 * np.diff(X)).sum() / (X[-1] - X[0]))


def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())


def main():
    lnD = np.log(LINKS)
    res = {}
    for ver in ("fixed", "jit"):
        S = load(ver)
        sd = S.std(-1, ddof=1)
        ad = np.array([[auc(S[iF, j, :, s]) - auc(S[iM, j, :, s]) for s in range(NSEED)] for j in range(len(LINKS))])
        sls = [slope(lnD, ad[:, s]) for s in range(NSEED)]
        res[ver] = dict(
            cell_seed_sd=dict(n_cells=int(sd.size), median=float(np.median(sd)), mean=float(sd.mean()), max=float(sd.max())),
            per_seed_B_slopes=sls, per_seed_B_slope_sd=float(np.std(sls, ddof=1)),
            per_seed_B_slope_mean=float(np.mean(sls)),
        )
    res["delta_B"] = 0.0217
    res["meta"] = provenance.capture()
    (OUT / "rulers_noise.json").write_text(json.dumps(res, indent=1))
    for ver in ("fixed", "jit"):
        r = res[ver]
        print(ver, "cell sd median %.4f mean %.4f max %.4f | per-seed B slope sd %.4f (slopes %s)" % (
            r["cell_seed_sd"]["median"], r["cell_seed_sd"]["mean"], r["cell_seed_sd"]["max"], r["per_seed_B_slope_sd"],
            np.round(r["per_seed_B_slopes"], 4).tolist()))


if __name__ == "__main__":
    main()
