"""Draw what the multi-arm simulation looks like, for the README.

Writes docs/assets/narm_scene.png (one arm, its obstacle and two expert paths) and docs/assets/narm_demos.gif (4 arms,
independent-side demonstrations next to same-side demonstrations).

Data source: EXPERT DEMONSTRATIONS ONLY (the scripted inverse-kinematics controller, dpm.arm.run_demo, through
dpm.narm.generate_demos). No policy is trained, loaded or rolled out. Link and joint positions are read from MuJoCo.
Settings are those of the main runs: bar half-length 0.16, T = 60, start scatter rho0 = 0.017, k = 4 links, N = 4 arms,
and the n = 200 training demonstrations of seed index 0 (demo seed 270000). Both GIF groups use the same seed, so
goals and start poses are identical and only the sides differ. The episode shown is the first one in which the
independent demonstrations send two arms above and two below (chosen for readability, not a result).
The PNG uses that episode's arm 1 start pose and goal and runs the expert once per side.

  .venv/bin/python scripts/narm_fig_scene.py [--sheet SHEET.png]    # --sheet: also tile a few GIF frames for checking
"""
from __future__ import annotations
import argparse
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import arm, arm_eval, narm  # noqa: E402

N_ARMS, K, NUM, SEED = 4, 4, 200, 270000
BAR_HALF, T, RHO = 0.16, 60, 0.017

ABOVE, BELOW = "#E08700", "#0072B2"
BAR_COLOR, ARM_COLOR, INK = "#B22222", "#3A3A3A", "#222222"
SIDE_COLOR = {1: ABOVE, -1: BELOW}


def joint_positions(env: arm.ArmEnv, qs: np.ndarray) -> np.ndarray:
    """[len(qs), k+1, 2]: base, joints and end effector, from MuJoCo body / site positions."""
    bodies = [env.model.body(f"l{i}").id for i in range(env.n)]
    out = []
    for q in qs:
        env.data.qpos[:] = q
        mujoco.mj_forward(env.model, env.data)
        out.append(np.vstack([env.data.xpos[bodies, :2], env.data.site_xpos[env.site, :2]]))
    return np.asarray(out)


def check(P: np.ndarray, ee: np.ndarray, goal: np.ndarray, side: int) -> None:
    """Geometry checks: constant link length, drawn end effector = demo path, no bar contact, goal reached, side."""
    lengths = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    assert np.allclose(lengths, 1.0 / (P.shape[1] - 1), atol=1e-9), "link length not constant"
    # the recorded end effector (MuJoCo site_xpos after mj_step) trails qpos by one 5 ms physics substep
    assert np.linalg.norm(P[:, -1] - ee, axis=-1).max() < 0.004, "drawn end effector differs from the demonstration"
    assert not any(arm_eval.segment_hits_bar(a, b) for a, b in zip(ee[:-1], ee[1:])), "expert touches the bar"
    assert np.linalg.norm(ee[-1] - goal) < arm.GOAL_TOL, "expert misses the goal"
    assert arm.side_of(ee) == side, "expert passes on the other side"


def draw_bar(ax):
    ax.add_patch(Rectangle((arm.BAR_X - arm.BAR_THICK, -arm.BAR_HALF), 2 * arm.BAR_THICK, 2 * arm.BAR_HALF,
                           color=BAR_COLOR, lw=0, zorder=3))


def draw_arm(ax, pts, color=ARM_COLOR, alpha=1.0, lw=4.0, ms=7.0, zorder=5):
    ax.plot(pts[:, 0], pts[:, 1], color=color, alpha=alpha, lw=lw, solid_capstyle="round", zorder=zorder)
    ax.plot(pts[:-1, 0], pts[:-1, 1], "o", ms=ms, mfc="white", mec=color, mew=lw * 0.4, alpha=alpha, zorder=zorder + 0.1)
    ax.plot(*pts[-1], "o", ms=ms * 0.8, color=color, alpha=alpha, mew=0, zorder=zorder + 0.2)


def draw_base(ax, size=0.028):
    ax.add_patch(Rectangle((-size, -size), 2 * size, 2 * size, color=INK, lw=0, zorder=6))


# ---------------------------------------------------------------- static scene
def scene_png(q0: np.ndarray, goal: np.ndarray, margin: float, out: Path) -> None:
    env = arm.ArmEnv(K)
    paths = {}
    for side in (1, -1):
        _, _, Q, X = arm.run_demo(env, goal, side, margin, arm.posture_signs(K, 0), q0=q0)
        P = joint_positions(env, Q)
        check(P, X, goal, side)
        paths[side] = (P, X)

    xlim, ylim = (-0.09, 1.09), (-0.43, 0.31)
    fig = plt.figure(figsize=(7.4, 7.4 * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.axis("off")

    for side, (P, X) in paths.items():
        c = SIDE_COLOR[side]
        for t, a in ((17, 0.28), (27, 0.45)):
            draw_arm(ax, P[t], color=c, alpha=a, lw=2.6, ms=5.0, zorder=4)
        ax.plot(X[:, 0], X[:, 1], color=c, lw=2.4, ls=(0, (4, 1.6)), zorder=7)
        i = 33
        ax.annotate("", xy=X[i + 1], xytext=X[i], zorder=8,
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=0, mutation_scale=18))

    draw_bar(ax)
    draw_arm(ax, paths[1][0][T], color="#9A9A9A", alpha=0.6, lw=2.6, ms=5.0, zorder=3.5)  # at the goal (both sides end alike)
    assert np.abs(paths[1][0][T] - paths[-1][0][T]).max() < 0.01, "final poses of the two demonstrations differ"
    start_pose = paths[1][0][0]
    draw_arm(ax, start_pose, lw=5.0, ms=9.0, zorder=9)
    draw_base(ax)
    ax.plot(*goal, "*", ms=17, mfc="#FFD43B", mec=INK, mew=1.0, zorder=11)

    note = dict(fontsize=11, color=INK, zorder=12)
    leader = dict(arrowstyle="-", color="#777777", lw=0.8, shrinkA=2, shrinkB=5)
    ax.annotate("base", xy=(0, -0.03), xytext=(0.0, -0.14), ha="center", arrowprops=leader, **note)
    ax.annotate("start pose\n(4-link arm)", xy=0.5 * (start_pose[3] + start_pose[4]), xytext=(0.43, 0.13),
                ha="center", arrowprops=leader, **note)
    ax.annotate("goal", xy=goal, xytext=(1.02, 0.09), ha="center", arrowprops=leader, **note)
    ax.annotate("bar\n(obstacle)", xy=(arm.BAR_X + arm.BAR_THICK, -0.11), xytext=(1.0, -0.17), ha="center",
                arrowprops=leader, **note)
    top, bot = paths[1][1], paths[-1][1]
    ax.text(0.80, top[:, 1].max() + 0.045, "expert path: above the bar", ha="center", **{**note, "color": "#A86400"})
    ax.text(0.80, bot[:, 1].min() - 0.075, "expert path: below the bar", ha="center", **{**note, "color": BELOW})
    ax.text(xlim[0] + 0.02, ylim[0] + 0.022,
            "Faded: later poses (gray: at the goal). Only the arm tip must avoid the bar; links may cross it.",
            fontsize=9.5, color="#555555")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- animation
def demos_gif(groups, out: Path, sheet: Path | None) -> None:
    """groups: [(title, subtitle, P [N,T+1,k+1,2], X [N,T+1,2], goals [N,2], sides [N])] x 2."""
    W, H, dpi = 9.0, 5.0, 100
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    xlim, ylim = (-0.06, 0.98), (-0.41, 0.29)
    cw = 0.232
    ch = cw * W * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) / H
    axes = []
    for g, (title, sub, *_rest) in enumerate(groups):
        x0 = 0.012 + g * 0.512
        fig.text(x0 + cw + 0.002, 0.945, title, ha="center", va="center", fontsize=16, fontweight="bold", color=INK)
        fig.text(x0 + cw + 0.002, 0.885, sub, ha="center", va="center", fontsize=11, color="#444444")
        cells = []
        for i in range(N_ARMS):
            r, c = divmod(i, 2)
            ax = fig.add_axes([x0 + c * (cw + 0.004), 0.83 - (r + 1) * (ch + 0.02), cw, ch])
            ax.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[], aspect="auto")
            for s in ax.spines.values():
                s.set_color("#BBBBBB")
            ax.text(0.04, 0.93, f"arm {i + 1}", transform=ax.transAxes, va="top", fontsize=10, color="#444444")
            cells.append(ax)
        axes.append(cells)
    fig.add_artist(Line2D([0.5, 0.5], [0.15, 0.97], color="#999999", lw=1.0, transform=fig.transFigure))
    handles = [Line2D([], [], color=ABOVE, lw=3, label="passes above"),
               Line2D([], [], color=BELOW, lw=3, label="passes below"),
               Line2D([], [], color=BAR_COLOR, lw=5, label="bar"),
               Line2D([], [], color=INK, marker="*", ls="", ms=12, mfc="#FFD43B", label="goal")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.055))
    fig.text(0.5, 0.035, "Expert demonstrations. Arms do not interact: each box is a separate arm with its own bar and goal.",
             ha="center", va="center", fontsize=10.5, color="#555555")

    def frame(t: int) -> Image.Image:
        dyn = []
        for cells, (_, _, P, X, goals, sides) in zip(axes, groups):
            for i, ax in enumerate(cells):
                before = list(ax.get_children())
                draw_bar(ax)
                draw_base(ax, size=0.022)
                ax.plot(*X[i, 0], "o", ms=5, mfc="white", mec=INK, mew=1.2, zorder=8)
                ax.plot(*goals[i], "*", ms=12, mfc="#FFD43B", mec=INK, mew=0.8, zorder=4)
                ax.plot(X[i, :t + 1, 0], X[i, :t + 1, 1], color=SIDE_COLOR[int(sides[i])], lw=2.6,
                        solid_capstyle="round", zorder=7)
                draw_arm(ax, P[i, t], lw=3.0, ms=5.5)
                dyn += [a for a in ax.get_children() if a not in before]
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
        for a in dyn:
            a.remove()
        return Image.open(buf).convert("RGB")

    frames = [frame(t) for t in range(T + 1)]
    plt.close(fig)
    # one shared palette (from the last frame, which holds every colour), no dithering: small file, no flicker
    pal = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    rgb = np.array(pal.getpalette(), np.uint8).reshape(-1, 3)
    rgb[rgb.min(1) >= 248] = 255                                  # near-white entries -> white (pure background)
    pal = Image.new("P", (1, 1))
    pal.putpalette(rgb.ravel().tolist())
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durations = [600] + [80] * (T - 1) + [2000]                   # ms: hold the start, 12.5 fps, hold the end
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    if sheet is not None:
        picks = [0, 15, 25, 35, 45, T]
        w, h = frames[0].size
        im = Image.new("RGB", (2 * w, 3 * h), "white")
        for j, t in enumerate(picks):
            im.paste(q[t].convert("RGB"), ((j % 2) * w, (j // 2) * h))
        im.save(sheet)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    ap.add_argument("--sheet", type=Path, default=None)
    a = ap.parse_args()

    arm_eval.set_config(BAR_HALF, T)
    sigma = narm.sigma_for_rho(K, RHO)
    demos = {c: narm.generate_demos(N_ARMS, K, NUM, SEED, c, q0_sigma=sigma) for c in ("C0", "C1")}
    c0, c1 = demos["C0"], demos["C1"]
    assert np.array_equal(c0.goals, c1.goals) and np.array_equal(c0.q0, c1.q0)
    assert c0.ok.all() and c1.ok.all(), "expert failed an episode"
    assert (c1.side_obs == c1.side_obs[:, :1]).all(), "same-side demonstrations are not on one side"
    ep = int(np.flatnonzero(c0.sides.sum(1) == 0)[0])

    env = arm.ArmEnv(K)
    groups = []
    for d, title, sub in ((c0, "independent sides", "each arm's side is drawn on its own"),
                          (c1, "same side", "all arms take arm 1's side")):
        P = np.stack([joint_positions(env, d.q_traj[ep, i]) for i in range(N_ARMS)])
        for i in range(N_ARMS):
            check(P[i], d.ee_traj[ep, i], d.goals[ep, i], int(d.sides[ep, i]))
        groups.append((title, sub, P, d.ee_traj[ep], d.goals[ep], d.side_obs[ep]))
        print(f"{d.coupling}: episode {ep}, sides {d.side_obs[ep].tolist()}")

    margin = float(narm.sample_arm_tasks(NUM, SEED, N_ARMS, "C0")[2][ep, 0])
    a.out.mkdir(parents=True, exist_ok=True)
    scene_png(c0.q0[ep, 0], c0.goals[ep, 0], margin, a.out / "narm_scene.png")
    demos_gif(groups, a.out / "narm_demos.gif", a.sheet)
    for f in ("narm_scene.png", "narm_demos.gif"):
        print(f"{a.out / f}  {(a.out / f).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
