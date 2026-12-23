"""M2: bimodal navigation. 4 methods x seeds, closed-loop eval. Writes results/s0/m2_*."""
import argparse, json, time
from pathlib import Path
import numpy as np

import dpm
dpm.setup_cpu()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dpm import nav
from dpm.data import make_chunk_dataset
from dpm.policies import POLICIES

ap = argparse.ArgumentParser()
ap.add_argument("--n_demos", type=int, default=200)
ap.add_argument("--steps", type=int, default=24000)
ap.add_argument("--eval_eps", type=int, default=100)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--methods", default="BC-MLP,MIP,Diffusion,FlowMatching")
ap.add_argument("--out", default="results/s0")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
methods = a.methods.split(",")
rows, trajs, info = {m: [] for m in methods}, {}, {}
probe = {m: {} for m in methods}  # 50 open-loop chunks at the symmetric start, per seed (for run_probe.py)

for s in range(a.seeds):
    seed = dpm.SEED_BASE + s
    demos = nav.make_demos(a.n_demos, seed)
    ds = make_chunk_dataset(demos, 16)
    left = float(np.mean([e.mode == 1 for e in demos]))
    y0 = np.array([e.obs[0, 1] for e in demos]); md = np.array([e.mode for e in demos])
    info[s] = dict(demo_left_frac=left, corr_start_y_mode=float(np.corrcoef(y0, md)[0, 1]), n_samples=len(ds))
    print(f"seed {seed}: demos left={left:.3f} corr(y0,mode)={info[s]['corr_start_y_mode']:+.3f} samples={len(ds)}", flush=True)
    for m in methods:
        t0 = time.time()
        pol = POLICIES[m](steps=a.steps, seed=seed)
        fit = pol.fit(ds)
        eps = nav.rollout(pol, a.eval_eps, seed=dpm.SEED_BASE + 1000 + s)
        r = nav.summarize(eps, left); r.update(n_params=pol.n_params(), final_loss=fit["final_loss"], **nav.axis_start_probe(pol))
        rows[m].append(r)
        import torch
        torch.manual_seed(seed + 7)
        probe[m][str(s)] = pol.sample(nav.PROBE_OBS, 50)[0].tolist()
        if s == 0:
            trajs[m] = [e["xy"] for e in eps[:30]], [e["mode"] for e in eps[:30]]
        print(f"  {m:13s} succ={r['success']:.2f} coll={r['collision']:.2f} tv={r['mode_tv']:.2f} "
              f"left={r['left_frac']:.2f} def={r['frac_mode_defined']:.2f} sw={r['switch']:.2f} "
              f"probe L/M/R={r['probe_left']:.2f}/{r['probe_mid']:.2f}/{r['probe_right']:.2f} jerk={r['jerk']:.1f} loss={r['final_loss']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if s == 0:
        demo_jerk = float(np.mean([nav.jerk(e.act) for e in demos]))
        demo_trajs = [np.cumsum(np.vstack([e.obs[0, :2][None], nav.DT * e.act]), 0) for e in demos[:30]]
        demo_modes = [e.mode for e in demos[:30]]
    json.dump(dict(args=vars(a), rows=rows, info=info, demo_jerk=demo_jerk), open(out / "m2_raw.json", "w"), indent=1)

def ms(m, k, f="{:.3f}"):
    v = np.array([r[k] for r in rows[m]], float)
    return (f + " ± " + f).format(np.nanmean(v), np.nanstd(v))

L = [f"# M2 bimodal navigation (D=2), {a.n_demos} demos, {a.seeds} seeds, {a.eval_eps} eval episodes/seed", "",
     f"Seeds {dpm.SEED_BASE}..{dpm.SEED_BASE+a.seeds-1}; mean ± std over seeds (std is population std, n={a.seeds}).",
     f"Demo left fraction per seed: {[round(info[s]['demo_left_frac'],3) for s in info]}; "
     f"corr(start y, mode) per seed: {[round(info[s]['corr_start_y_mode'],3) for s in info]}; demo jerk {demo_jerk:.1f}.", "",
     "| method | params | success | collision | mode TV | left frac | mode defined | switch rate | jerk | probe left | probe middle | probe right |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for m in methods:
    L.append(f"| {m} | {rows[m][0]['n_params']:,} | {ms(m,'success')} | {ms(m,'collision')} | {ms(m,'mode_tv')} | "
             f"{ms(m,'left_frac')} | {ms(m,'frac_mode_defined')} | {ms(m,'switch')} | {ms(m,'jerk','{:.1f}')} | {ms(m,'probe_left','{:.2f}')} | {ms(m,'probe_mid','{:.2f}')} | {ms(m,'probe_right','{:.2f}')} |")
L += ["", "mode TV = |left_frac(rollouts) - left_frac(demos)|, over rollouts that cross x=3 (`mode defined`); "
      "colliding episodes that stop before x=3 are excluded from TV. switch = y-side flips inside |x-3|<1.6. "
      "probe = open-loop check at the exactly symmetric start obs: fraction of 300 sampled chunks whose net lateral "
      "displacement is >+0.3 (left), <-0.3 (right) or in between (middle = averaged, heads into the obstacle)."]
json.dump(probe, open(out / "m2_probe_samples.json", "w"))
(out / "m2_table.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
for ax, m in zip(axs.ravel(), methods):
    ax.add_patch(plt.Circle(nav.OBST, nav.R, color="0.7"))
    for xy, md in zip(*trajs[m]):
        ax.plot(xy[:, 0], xy[:, 1], color={1: "tab:blue", -1: "tab:red", 0: "k"}[md], alpha=0.6, lw=1)
    ax.set_title(f"{m}  (blue=left, red=right, black=no crossing)"); ax.set_aspect("equal")
axs[1, 0].set_xlabel("x"); axs[1, 1].set_xlabel("x")
fig.tight_layout(); fig.savefig(out / "m2_trajectories.png", dpi=120)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.add_patch(plt.Circle(nav.OBST, nav.R, color="0.7"))
for xy, md in zip(demo_trajs, demo_modes):
    ax.plot(xy[:, 0], xy[:, 1], color="tab:blue" if md == 1 else "tab:red", alpha=0.5, lw=1)
ax.set_aspect("equal"); ax.set_title("demonstrations"); fig.tight_layout(); fig.savefig(out / "m2_demos.png", dpi=110)
