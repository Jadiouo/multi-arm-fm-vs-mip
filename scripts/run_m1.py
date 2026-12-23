"""M1: DDPM on a 2D two-cluster distribution; plot the denoising process."""
import argparse
from pathlib import Path
import numpy as np
import dpm
dpm.setup_cpu()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dpm.data import ChunkDataset
from dpm.policies import DDPMPolicy

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--ddim", type=int, default=50)
ap.add_argument("--out", default="results/s0")
ap.add_argument("--schedule", default="cosine", choices=["cosine", "linear"])
ap.add_argument("--tag", default="", help="output suffix, e.g. _v0")
a = ap.parse_args()
seed = dpm.SEED_BASE
rng = np.random.default_rng(seed)
n = 4000
c = rng.integers(0, 2, n)
centers = np.array([[-2.0, 1.0], [2.0, -1.0]])
pts = (centers[c] + 0.4 * rng.standard_normal((n, 2))).astype(np.float32)
ds = ChunkDataset(np.zeros((n, 1), np.float32), pts[:, None, :])  # unconditional: constant obs, H_p=1, D=2
pol = DDPMPolicy(steps=a.steps, ddim_steps=a.ddim, seed=seed, hidden=128, depth=3, schedule=a.schedule)
print("fit:", pol.fit(ds)["final_loss"])
pol.trace = []
S = pol.sample(np.zeros((1000, 1), np.float32), 1)[:, 0]
tr = [pol.an.decode(t.clamp(-1, 1).numpy().reshape(-1, 1, 2))[:, 0] if i == len(pol.trace) - 1 else
      pol.an.decode(t.numpy().reshape(-1, 1, 2))[:, 0] for i, t in enumerate(pol.trace)]
sel = np.linspace(0, len(tr) - 1, 6).astype(int)
fig, axs = plt.subplots(1, 7, figsize=(21, 3.2), sharex=True, sharey=True)
axs[0].scatter(*pts[:1000].T, s=3, c="k", alpha=0.4); axs[0].set_title("data")
for ax, i in zip(axs[1:], sel):
    ax.scatter(*tr[i].T, s=3, c="tab:blue", alpha=0.4)
    ax.set_title("noise" if i == 0 else f"DDIM step {i}/{len(tr)-1}")
for ax in axs: ax.set_aspect("equal"); ax.set_xlim(-5, 5); ax.set_ylim(-4, 4)
fig.tight_layout()
Path(a.out).mkdir(parents=True, exist_ok=True)
fig.savefig(Path(a.out) / f"m1_denoising{a.tag}.png", dpi=110)
d = np.linalg.norm(S[:, None] - centers[None], axis=-1).argmin(1)
print("fraction near cluster 0 / 1:", (d == 0).mean(), (d == 1).mean(), "mean dist to nearest center", np.linalg.norm(S - centers[d], axis=1).mean())
bridge = float((np.abs(S[:, 0]) < 1).mean()); bridge_data = float((np.abs(pts[:, 0]) < 1).mean())
print(f"bridge |x|<1: samples {bridge:.4f}  data {bridge_data:.4f}")
import json
json.dump(dict(schedule=a.schedule, ddim=a.ddim, steps=a.steps, bridge_frac=bridge, data_bridge_frac=bridge_data,
               frac_cluster0=float((d == 0).mean()), mean_dist=float(np.linalg.norm(S - centers[d], axis=1).mean())),
          open(Path(a.out) / f"m1_stats{a.tag}.json", "w"))
