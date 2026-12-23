"""diag34 calibration (CPU only, numpy; no torch training, no GPU, no new result rows).
1. end-effector start scatter of dpm.arm.jitter_q0(D, N, seed, sigma, 'full') pushed through dpm.arm.fk, vs sigma, for D in the plan.
2. solve sigma_D so that the scatter equals a target (bisection; scatter is nearly linear in sigma but is solved, not assumed).
3. check the solved sigmas against the expert gate (generate_demos success_rate >= 0.98 on the eval tasks, 100 eps, eval seeds 140500..140507)
   and against joint limits (start posture + 2 sigma).
Writes --out (default .scratch/diag34_calib.json). Read-only on results/. Moved from .scratch/ to scripts/ (review r1 M4) so the plan tag freezes it. Same measurement as results/s1/ext_report.md s8 (N=4000, seed=1, ddof=0)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import arm

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / ".scratch/diag34_calib.json"), help="output json (default .scratch/diag34_calib.json)")
OUT = ap.parse_args().out

N, SEED = 4000, 1
def scatter(D, sigma, mode="full"):
    q = arm.jitter_q0(D, N, SEED, sigma, mode)
    p = arm.fk(q)
    vx, vy = p[:, 0].var(), p[:, 1].var()          # ddof=0, population
    return dict(axis_rms=float(np.sqrt((vx + vy) / 2)), radial_rms=float(np.sqrt(vx + vy)))

def solve(D, target_radial, lo=1e-4, hi=0.2):
    for _ in range(80):
        mid = (lo + hi) / 2
        if scatter(D, mid)["radial_rms"] < target_radial: lo = mid
        else: hi = mid
    return (lo + hi) / 2

out = {"meta": dict(N=N, seed=SEED, ddof=0, mode="full", note="radial_rms = sqrt(var_x+var_y); axis_rms = radial/sqrt(2)")}
base = {D: scatter(D, 0.02) for D in (2, 3, 5, 8, 12, 16, 20, 26, 34)}
out["baseline_sigma_0.02"] = base
# linearity check: scatter / sigma over sigma
out["linearity_D34"] = {str(s): scatter(34, s)["radial_rms"] / s for s in (0.005, 0.01, 0.02, 0.04)}
out["linearity_D12"] = {str(s): scatter(12, s)["radial_rms"] / s for s in (0.005, 0.01, 0.02, 0.04, 0.06)}
tg = {"D34_to_D12": (34, base[12]["radial_rms"]), "D34_to_D3": (34, base[3]["radial_rms"]), "D12_to_D34": (12, base[34]["radial_rms"])}
sol = {}
for k, (D, t) in tg.items():
    s = solve(D, t)
    sol[k] = dict(D=D, target_radial=t, sigma=s, sigma_rounded=round(s, 4), got=scatter(D, round(s, 4)),
                  ratio_to_0p02=s / 0.02)
out["solved"] = sol
# alternative rule: keep the joint-space norm sigma*sqrt(D) equal to the reference D (obs-space reading of the same hypothesis)
out["alt_joint_norm_rule"] = {
    "D34_to_D12": dict(sigma=0.02 * np.sqrt(12 / 34), tip=scatter(34, 0.02 * np.sqrt(12 / 34))["radial_rms"]),
    "D34_to_D3": dict(sigma=0.02 * np.sqrt(3 / 34), tip=scatter(34, 0.02 * np.sqrt(3 / 34))["radial_rms"]),
    "D12_to_D34": dict(sigma=0.02 * np.sqrt(34 / 12), tip=scatter(12, 0.02 * np.sqrt(34 / 12))["radial_rms"]),
    "review_r1_sqrt_rule_D34_to_D3": dict(sigma=0.02 * np.sqrt(3 / 34), tip=scatter(34, 0.02 * np.sqrt(3 / 34))["radial_rms"]),
}
# null mode at D=34 / 12 (tip fixed by construction): residual tip scatter and joint-space size
for D in (12, 34):
    q = arm.jitter_q0(D, 500, SEED, 0.02, "null"); p = arm.fk(q)
    out[f"null_mode_D{D}"] = dict(tip_radial_rms=float(np.sqrt(p[:, 0].var() + p[:, 1].var())),
                                  joint_dev_rms=float(np.sqrt(((q - arm.start_posture(D)[None]) ** 2).mean())))
# expert gate + joint limits for every sigma we may use
chk = {}
cases = [(34, 0.02), (12, 0.02)] + [(v["D"], v["sigma_rounded"]) for v in sol.values()]
for D, s in cases:
    succ = []
    for es in range(140500, 140508):
        ed = arm.generate_demos(D, 100, es, sweep="A", q0_sigma=s, q0_mode="full")
        succ.append(float(ed.meta["success_rate"]))
    q = arm.jitter_q0(D, 800, 140500, s, "full")
    chk[f"D{D}_sigma{s}"] = dict(expert_success_min=min(succ), expert_success_all=succ,
                                 max_abs_q0=float(np.abs(q).max()), JLIM=getattr(arm, "JLIM", None))
out["expert_gate"] = chk
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
