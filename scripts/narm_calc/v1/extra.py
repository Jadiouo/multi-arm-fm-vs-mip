# Copied unchanged (apart from this line) from .scratch/narm_v1_calc/extra.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
"""Extra numbers quoted in PLAN_narm_v1.md: sigma_max for S=16 and other delta_theta; 11-config OLS-vs-FE bias under H-D (platform-1 G(D) shape)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import power as P
cf = P.cfgs(11); w = P.fe_weights(cf)
def smax(S, d, infl=1.2, M=8000):
    lo, hi = 0.02, 0.4
    for _ in range(20):
        mid = (lo + hi) / 2
        G = P.rng.normal(0, mid * infl, (M, S, len(cf))); th = G @ w
        m = th.mean(1); se = th.std(1, ddof=1) / np.sqrt(S); c = stats.t.ppf(.975, S - 1)
        if np.mean((m - c * se > -d) & (m + c * se < d)) >= .8: lo = mid
        else: hi = mid
    return round(lo, 4)
print('S=16 delta=.04 sigma_max', smax(16, .04))
for d in (0.03, 0.05, 0.06): print('S=12 delta', d, 'sigma_max', smax(12, d))
N = np.array([c[0] for c in cf]); K = np.array([c[1] for c in cf]); D = N * K
print('corr lnN lnk', np.corrcoef(np.log(N), np.log(K))[0, 1].round(3), ' lnN lnD', np.corrcoef(np.log(N), np.log(D))[0, 1].round(3))
Dp = np.array([2, 3, 5, 8, 12, 16, 20, 26, 34]); Gp = np.array([.1085, .0830, .1458, .1307, .1308, .0465, .0114, -.0484, -.1353])  # ext_report.md 2A
f = np.interp(np.log(D), np.log(Dp), Gp)
X = np.column_stack([np.ones(len(cf)), np.log(N), np.log(K)]); b = np.linalg.lstsq(X, f, rcond=None)[0]; res = f - X @ b
print('11cfg (lnN,lnk) OLS under H-D true: theta_hat', round(b[1] - b[2], 4), 'LOF ratio', round(np.sqrt((res**2).sum() / 8) / (0.065 / np.sqrt(8)), 2))
XF = np.column_stack([np.log(N)] + [(D == d).astype(float) for d in sorted(set(D))]); print('FE theta under H-D true', round(float(np.linalg.lstsq(XF, f, rcond=None)[0][0]), 6))
