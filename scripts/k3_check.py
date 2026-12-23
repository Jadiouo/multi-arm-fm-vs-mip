"""K3 (ANALYSIS_PLAN 10.3): expert success >= 0.98 for n_links in {2,3,5,8,12,20} on 100 eval tasks (seed 107500)."""
import sys, json
sys.path.insert(0, ".")
from dpm import arm, arm_eval
bar_half, T = float(sys.argv[1]), int(sys.argv[2])
arm_eval.set_config(bar_half, T)
res = {n: arm.generate_demos(n, 100, 107500, "A").meta["success_rate"] for n in (2, 3, 5, 8, 12, 20)}
print(json.dumps(dict(bar_half=bar_half, T=T, expert=res, ok=all(v >= 0.98 for v in res.values()))))
