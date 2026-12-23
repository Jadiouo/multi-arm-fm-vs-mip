"""Open-loop probe figure: at the exactly symmetric start (y=0), 50 sampled action chunks per method, drawn as
trajectories over the obstacle. BC/MIP (regression) should collapse to one path through the middle;
Diffusion/FM should split to both sides. BC is drawn for all 3 seeds (different linestyles).

Uses results/s0/m2_probe_samples.json written by run_m2.py; with --train it retrains (same seeds/steps).
"""
import argparse, json
from pathlib import Path
import numpy as np
import dpm
dpm.setup_cpu()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dpm import nav

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/s0")
ap.add_argument("--train", action="store_true")
ap.add_argument("--steps", type=int, default=24000)
ap.add_argument("--n_demos", type=int, default=200)
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
out = Path(a.out)
methods = ["BC-MLP", "MIP", "Diffusion", "FlowMatching"]
f = out / "m2_probe_samples.json"
if a.train or not f.exists():
    import torch
    from dpm.data import make_chunk_dataset
    from dpm.policies import POLICIES
    data = {m: {} for m in methods}
    for s in range(a.seeds):
        seed = dpm.SEED_BASE + s
        ds = make_chunk_dataset(nav.make_demos(a.n_demos, seed), 16)
        for m in methods:
            pol = POLICIES[m](steps=a.steps, seed=seed); pol.fit(ds)
            torch.manual_seed(seed + 7)
            data[m][str(s)] = pol.sample(nav.PROBE_OBS, 50)[0].tolist()
    json.dump(data, open(f, "w"))
data = json.load(open(f))

def path(ch):  # [H_p, 2] raw actions -> positions from the start (0,0)
    v = nav.clip_speed(np.asarray(ch))
    return np.vstack([[0, 0], np.cumsum(nav.DT * v, 0)])

styles = {"0": ("-", 1.0), "1": ("--", 1.0), "2": (":", 1.6)}
cols = {"BC-MLP": "tab:green", "MIP": "tab:orange", "Diffusion": "tab:red", "FlowMatching": "tab:blue"}
fig, axs = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
for ax, m in zip(axs.ravel(), methods):
    ax.add_patch(plt.Circle(nav.OBST, nav.R, color="0.75", zorder=0))
    ax.axhline(0, color="0.85", lw=0.8, zorder=0)
    seeds = sorted(data[m]) if m == "BC-MLP" else ["0"]   # BC differs per seed -> draw all three
    for sd in seeds:
        ls, lw = styles[sd]
        ch = np.asarray(data[m][sd])
        for c in ch:
            p = path(c)
            ax.plot(p[:, 0], p[:, 1], color=cols[m], ls=ls, lw=lw, alpha=0.35 if m != "BC-MLP" else 0.8)
        lat = np.array([path(c)[-1, 1] for c in ch])
        ax.plot([], [], color=cols[m], ls=ls, label=f"seed {int(sd)}: L {np.mean(lat>0.3):.2f} / mid {np.mean(abs(lat)<=0.3):.2f} / R {np.mean(lat<-0.3):.2f}")
    ax.set_title(m + ("  (all 3 seeds)" if m == "BC-MLP" else "  (seed 0)"))
    ax.set_aspect("equal"); ax.set_xlim(-0.3, 4.2); ax.set_ylim(-1.3, 1.3)
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    ax.plot(0, 0, "k*", ms=8)
fig.suptitle("Open-loop probe at symmetric start (y=0): 50 sampled action chunks (1.6 time units); grey disc = obstacle at x=3", fontsize=10)
fig.tight_layout(); fig.savefig(out / "m2_probe.png", dpi=130)
print("wrote", out / "m2_probe.png")
