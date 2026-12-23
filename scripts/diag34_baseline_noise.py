"""diag34: noise of the planned comparison quantity measured on EXISTING baseline rows only (no new data).
G(n-set) = mean over n in n-set of (norm_success_FM - norm_success_MIP), per seed, at D=34 and D=12 (seed_idx 0..7).
Reads main_v3m_jit_* (D=12 seed 0-4), ext_jit_*_s57 (D=12 seed 5-7), ext_jit_*_newD (D=34 seed 0-7). Read-only on results/. Moved from .scratch/ to scripts/ (review r1 M4)."""
import argparse, json, itertools, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = str(ROOT / "results/s1") + "/"
ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=str(ROOT / ".scratch"), help="where diag34_baseline_noise.json / diag34_thresholds.json go")
OUTDIR = Path(ap.parse_args().outdir)
OUTDIR.mkdir(parents=True, exist_ok=True)
def rows(f): return [json.loads(l) for l in open(R + f) if l.strip()]
tab = {}
for m in ("FlowMatching", "MIP"):
    for f in (f"main_v3m_jit_{m}.jsonl", f"ext_jit_{m}_s57.jsonl", f"ext_jit_{m}_newD.jsonl"):
        for r in rows(f):
            if r["n_links"] in (12, 34):
                tab[(m, r["n_links"], r["n_demos"], r["seed_idx"])] = r["norm_success"]
def G(D, ns, seeds):
    return np.array([np.mean([tab[("FlowMatching", D, n, s)] - tab[("MIP", D, n, s)] for n in ns]) for s in seeds])
out = {}
for ns in ([50, 800], [200, 800], [50, 200, 800], [800]):
    for D in (34, 12):
        g = G(D, ns, range(8)); g4 = G(D, ns, range(4))
        out[f"D{D}_n{ns}"] = dict(mean8=g.mean(), sd8=g.std(ddof=1), mean4=g4.mean(), sd4=g4.std(ddof=1), per_seed=g.round(3).tolist())
# per-cell sd of each method (n=50,800)
for m in ("FlowMatching", "MIP"):
    for D in (34, 12):
        for n in (50, 800):
            v = np.array([tab[(m, D, n, s)] for s in range(8)])
            out[f"cell_{m}_D{D}_n{n}"] = dict(mean=v.mean(), sd=v.std(ddof=1), vals=v.round(2).tolist())
# bootstrap-over-seeds SE of a difference of two independent S-seed means (what a non-paired arm-vs-baseline contrast would have)
for key in ("D34_n[50, 800]", "D12_n[50, 800]"):
    sd = out[key]["sd8"]
    out[key]["se_diff_S"] = {S: float(np.sqrt(2) * sd / np.sqrt(S)) for S in (4, 6, 8)}
json.dump(out, open(OUTDIR / "diag34_baseline_noise.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: (np.round(b, 3).tolist() if not isinstance(b, dict) else b) for a, b in v.items()})

# ---- thresholds for the plan (primary n-set {200, 800}); all from the existing 8 baseline seeds, no new data ----
from statistics import NormalDist
NS = [200, 800]
K1, K2 = 2.4, 4.0          # t_{7,0.975}=2.365 (rounded up), t_{7,0.9975}=4.03 (Bonferroni, m~10 primary contrasts; rounded)
thr = {}
for D in (34, 12):
    fm = np.array([np.mean([tab[("FlowMatching", D, n, s)] for n in NS]) for s in range(8)])
    mp = np.array([np.mean([tab[("MIP", D, n, s)] for n in NS]) for s in range(8)])
    g = fm - mp
    for k, v in (("G", g), ("FM", fm), ("MIP", mp)):
        sd = v.std(ddof=1); se = math.sqrt(2) * sd / math.sqrt(8)      # SE of (arm mean - baseline mean), independent seeds assumed (pairing NOT credited)
        thr[f"D{D}_{k}"] = dict(mean=float(v.mean()), sd=float(sd), se_diff=float(se), tau_lo=K1 * se, tau_hi=K2 * se)
    for n in NS:
        gn = np.array([tab[("FlowMatching", D, n, s)] - tab[("MIP", D, n, s)] for s in range(8)])
        thr[f"D{D}_G_n{n}"] = dict(mean=float(gn.mean()), sd=float(gn.std(ddof=1)))
Gam = thr["D12_G"]["mean"] - thr["D34_G"]["mean"]
thr["Gamma"] = Gam; thr["half_Gamma"] = Gam / 2
# approx power (normal approx., independent seeds) to see a true shift d at D=34 / D=12 with the tau_hi rule
nd = NormalDist()
for D in (34, 12):
    se = thr[f"D{D}_G"]["se_diff"]; th = thr[f"D{D}_G"]["tau_hi"]
    thr[f"D{D}_power_tauhi"] = {str(d): float(1 - nd.cdf((th - d) / se)) for d in (0.05, 0.10, 0.15, 0.20, 0.30)}
    tl = thr[f"D{D}_G"]["tau_lo"]
    thr[f"D{D}_power_taulo"] = {str(d): float(1 - nd.cdf((tl - d) / se)) for d in (0.05, 0.10, 0.15, 0.20, 0.30)}
json.dump(thr, open(OUTDIR / "diag34_thresholds.json", "w"), indent=1)
print("\nTHRESHOLDS"); 
for k, v in thr.items(): print(k, v if not isinstance(v, dict) else {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
