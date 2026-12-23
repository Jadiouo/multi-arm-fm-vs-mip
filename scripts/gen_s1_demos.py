"""S1-a: generate 20 sweep-A demos per n, plot results/s1/demos_n{n}.png, write results/s1/demo_quality.md/json."""
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dpm.arm import (generate_demos, unimodality_stats, arm_points, BAR_X, BAR_HALF, BAR_THICK, START,
                     GOAL_LO, GOAL_HI, SEED_BASE)

NS = (2, 3, 5, 8, 12, 20)
NUM = 20
rows = []
for n in NS:
    ds = generate_demos(n, NUM, SEED_BASE, sweep="A")
    m = ds.meta
    u = unimodality_stats(ds)
    rows.append(dict(**{k: v for k, v in m.items() if k != "per_demo"}, unimodality=u))
    fig, ax = plt.subplots(figsize=(6, 5))
    col = {1: "tab:blue", -1: "tab:orange"}
    for ep, X, g in zip(ds.episodes, ds.ee_traj, ds.goals):
        ax.plot(X[:, 0], X[:, 1], color=col[ep.mode], alpha=0.7, lw=1.2)
        ax.plot(*g, "x", color=col[ep.mode], ms=5)
    ax.add_patch(plt.Rectangle((BAR_X - BAR_THICK, -BAR_HALF), 2 * BAR_THICK, 2 * BAR_HALF, color="k", zorder=5))
    ax.add_patch(plt.Rectangle(GOAL_LO, *(GOAL_HI - GOAL_LO), fill=False, ls=":", ec="gray"))
    ax.plot(*START, "go", ms=7, label="start")
    ax.plot([0], [0], "ks", ms=6)
    q0 = ds.q_traj[0, 0]
    p = arm_points(q0)
    ax.plot(p[:, 0], p[:, 1], "-", color="gray", lw=2, alpha=0.5)
    ax.plot([], [], color="tab:blue", label="mode +1 (above bar)")
    ax.plot([], [], color="tab:orange", label="mode -1 (below bar)")
    ax.plot([], [], "k-", lw=4, label="narrow-slit bar")
    ax.set_xlim(0.0, 1.0); ax.set_ylim(-0.4, 0.4); ax.set_aspect("equal")
    ax.set_title(f"n={n} (D={n}), sweep A, {NUM} demos, success {m['success_rate']:.0%}")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"results/s1/demos_n{n}.png", dpi=110)
    plt.close(fig)
    print(n, f"{m['sec_per_demo']*1000:.1f} ms/demo", flush=True)

with open("results/s1/demo_quality.json", "w") as f:
    json.dump(rows, f, indent=1)
with open("results/s1/demo_quality.md", "w") as f:
    f.write("| n | success | min ee-bar dist | joint-limit viol | ee jerk | joint jerk | max dq/step | gen s (20 demos) | ms/demo | r2_goal(min) | bc_max | sep(min) |\n|" + "---|" * 12 + "\n")
    for r in rows:
        u = r["unimodality"]
        f.write(f"| {r['n']} | {r['success_rate']:.2f} | {r['min_obstacle_dist_ee']:.3f} | {r['joint_limit_violation']:.1e} | "
                f"{r['jerk_ee_mean']:.2f} | {r['jerk_joint_mean']:.2f} | {r['max_joint_step']:.3f} | {r['gen_seconds']:.2f} | "
                f"{r['sec_per_demo']*1e3:.1f} | {min(v['r2_goal'] for v in u.values()):.3f} | "
                f"{max(v['bc_max'] for v in u.values()):.3f} | {min(v['sep'] for v in u.values()):.2f} |\n")
    tot = sum(r["sec_per_demo"] for r in rows)
    f.write(f"\nSum over the 6 n of sec/demo = {tot*1e3:.1f} ms -> 3200 demos x 6 n ~ {3200*tot:.0f} s (single process, CPU).\n")
print(open("results/s1/demo_quality.md").read())
