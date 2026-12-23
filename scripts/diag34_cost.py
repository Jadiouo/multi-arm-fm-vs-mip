"""diag34 cost model (CPU, read-only on results/s1). Per-cell secs of the baseline (n in {200,800}), then arm costs under the
plan's multipliers. Multipliers are INFERENCE (not measured): width x4 -> train x2 (upper x4); steps x3 -> train x3;
W+S -> x6 (upper x12); sampling steps 100 -> 'other' part x5 (upper x6). Wall = secs x 0.556 (workers=2, ANALYSIS_PLAN_v3_ext s4)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = str(ROOT / "results/s1") + "/"; rows = []
for m in ("FlowMatching", "MIP"):
    for f in (f"main_v3m_jit_{m}.jsonl", f"ext_jit_{m}_s57.jsonl", f"ext_jit_{m}_newD.jsonl"):
        rows += [json.loads(l) for l in open(R + f)]
base = {}
for m in ("FlowMatching", "MIP"):
    for D in (12, 34):
        rr = [r for r in rows if r["method"] == m and r["n_links"] == D and r["n_demos"] in (200, 800)]
        tr = np.mean([r["secs_train"] for r in rr]); tot = np.mean([r["secs"] for r in rr]); base[(m, D)] = (tr, tot - tr)
        print(m, D, len(rr), "train", round(tr, 1), "other", round(tot - tr, 1), "total", round(tot, 1))
one = (1, 1)
ARMS = [("A1", 34, one, one, ("FlowMatching", "MIP")), ("R1", 12, one, one, ("FlowMatching", "MIP")),
        ("W34", 34, (2, 4), one, ("FlowMatching", "MIP")), ("W12", 12, (2, 4), one, ("FlowMatching", "MIP")),
        ("S34", 34, (3, 3), one, ("FlowMatching", "MIP")), ("S12", 12, (3, 3), one, ("FlowMatching", "MIP")),
        ("WS34", 34, (6, 12), one, ("FlowMatching", "MIP")), ("C34", 34, one, (5, 6), ("FlowMatching",)),
        ("C12", 12, one, (5, 6), ("FlowMatching",)), ("ALL34", 34, (6, 12), {"FlowMatching": (5, 6), "MIP": one}, ("FlowMatching", "MIP"))]
te = tu = 0
for nm, D, tm, om, ms in ARMS:
    e = u = 0
    for m in ms:
        tr, ot = base[(m, D)]; o = om[m] if isinstance(om, dict) else om
        e += 16 * (tr * tm[0] + ot * o[0]); u += 16 * (tr * tm[1] + ot * o[1])
    te += e; tu += u
    print(nm, "cells", 16 * len(ms), "expected h", round(e / 3600, 2), "upper h", round(u / 3600, 2))
print("TOTAL secs h expected", round(te / 3600, 2), "upper", round(tu / 3600, 2), "| wall x0.556:", round(te * .556 / 3600, 2), round(tu * .556 / 3600, 2), "| upper wall x0.7:", round(tu * .7 / 3600, 2))

# ---- staged design (plan s7, review r1 s5): the block above is the ORIGINAL 288-cell calculation (kept so the moved script's old output is unchanged);
# the numbers below come from scripts/diag34_arms.py (same measured baseline secs, same INFERRED multipliers). Wall = secs x 0.556.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag34_arms as AR
print("\n=== STAGED (Wave 0 + Wave 1 in one job; Wave 2 gated) ===")
cost = AR.base_cost()
def cells_secs(method, D, n_cells_each_D=2, upper=1.0):
    tr, ot = cost[(method, D)]
    return tr + ot
w0 = sum(2 * cells_secs(m, D) for m in (AR.METHODS_FM, AR.METHODS_MIP) for D in (12, 34))                    # 4 cells/method: 2 D x 2 n
hw = (cost[(AR.METHODS_FM, 34)][0] * 2 + cost[(AR.METHODS_FM, 34)][1], cost[(AR.METHODS_FM, 34)][0] * 4 + cost[(AR.METHODS_FM, 34)][1])
hs = (cost[(AR.METHODS_MIP, 34)][0] * 3 + cost[(AR.METHODS_MIP, 34)][1],) * 2
w0h = (w0 + hw[0] + hs[0], w0 + hw[1] + hs[1])
print(f"Wave 0 (8 repro cells + 2 health cells): expected {w0h[0] / 3600:.2f} h secs, upper {w0h[1] / 3600:.2f} h secs")
tot = [w0h[0], w0h[1]]
for a in AR.WAVE1_ORDER:
    e, u = AR.arm_cost_secs(a, cost); tot[0] += e; tot[1] += u
    print(f"{a:5s} cells {16 * len(AR.ARMS[a]['methods']):2d} expected {e / 3600:.2f} h upper {u / 3600:.2f} h")
w1_main = sum(AR.arm_cost_secs(a, cost)[0] for a in AR.WAVE1_MAIN) / 3600
print(f"Wave 1 main arms (A1,R1,C34,W34,S34) expected {w1_main:.2f} h secs")
print(f"Wave 0 + Wave 1 TOTAL secs h: expected {tot[0] / 3600:.2f}, upper {tot[1] / 3600:.2f} | wall x{AR.WALL_RATIO}: {tot[0] * AR.WALL_RATIO / 3600:.2f}, {tot[1] * AR.WALL_RATIO / 3600:.2f} | upper wall x0.7 (unmeasured): {tot[1] * .7 / 3600:.2f}")
print("Wave 2 arms (priority order, each runs only if its gate is true):")
for a in AR.WAVE2_ORDER:
    e, u = AR.arm_cost_secs(a, cost); we, wu = AR.arm_wall_hours(a, cost)
    print(f"{a:5s} cells {16 * len(AR.ARMS[a]['methods']):2d} expected {e / 3600:.2f} h secs ({we:.2f} h wall) upper {u / 3600:.2f} h secs ({wu:.2f} h wall)")
w01_wall = (tot[0] * AR.WALL_RATIO / 3600, tot[1] * AR.WALL_RATIO / 3600)
print(f"Wave 2 admission cap {AR.WAVE2_CAP_H} h expected wall. Worst case total wall = Wave0+1 + cap: expected {w01_wall[0] + AR.WAVE2_CAP_H:.2f} h, upper {w01_wall[1] + AR.WAVE2_CAP_H:.2f} h "
      f"(upper if the last admitted Wave 2 arm runs to its upper bound: see per-arm upper wall)")
print("SUM of every arm incl. all Wave 2 (NOT a plan; would need all gates true): expected wall "
      f"{(tot[0] + sum(AR.arm_cost_secs(a, cost)[0] for a in AR.WAVE2_ORDER)) * AR.WALL_RATIO / 3600:.2f} h")
