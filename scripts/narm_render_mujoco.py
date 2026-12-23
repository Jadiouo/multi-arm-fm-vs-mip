"""MuJoCo render of expert demonstrations only; no policy is trained, loaded or rolled out.

Writes docs/assets/narm_mujoco.png (the four arms of the same-side demonstrations as they pass their bars),
docs/assets/narm_mujoco.gif and docs/assets/narm_mujoco.mp4 (independent sides next to same side, real time).

Data: the same as scripts/narm_fig_scene.py (same seed, settings and episode), i.e. the scripted inverse-kinematics
expert. Each frame sets qpos and calls mj_forward; nothing is re-simulated. Between two control steps (0.05 s) the MP4
interpolates qpos linearly (60 fps); the GIF shows one frame per control step (20 fps). Both play in real time.

The scene below is for rendering only. Link lengths, joints, bar position and size, goals and the arm poses are those of
dpm/arm.py (checked at run time). Colours, link thickness, joint hubs, base posts, floor and lights are cosmetic. The
four arms are translated into a 2 x 2 grid: each has its own bar and goal, and arms do not interact.

  MUJOCO_GL=egl .venv/bin/python scripts/narm_render_mujoco.py [--sheet SHEET.png]    # needs ffmpeg with libx264

CPU only (Mesa llvmpipe, no GPU): add MUJOCO_EGL_DEVICE_ID=<index of the EGL software device> and
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json. EGLError messages at exit are harmless there.
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import narm_fig_scene as fig2d  # noqa: E402  (settings, colours, joint positions and geometry checks)
from dpm import arm, arm_eval, narm  # noqa: E402

N_ARMS, K = fig2d.N_ARMS, fig2d.K
OFFSETS = np.array([[0.0, 0.70], [1.10, 0.70], [0.0, 0.0], [1.10, 0.0]])   # arm 1 top left ... arm 4 bottom right
CELL_X, CELL_Y = (-0.06, 0.96), (-0.375, 0.245)                             # per-arm area that must stay in view
FOVY, FLOOR_Z, LINK_R = 30.0, -0.05, 0.015
SS = 2                                                                      # supersampling factor
INK, GREY = fig2d.INK, "#555555"
STEPS_PNG = 27                                                              # arm tips are just past the bar


# ---------------------------------------------------------------- render-only model
def rgb01(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def scene_xml(env: arm.ArmEnv, goals: np.ndarray, width: int, height: int) -> str:
    """Bar pose and size are copied from the simulation model; link length and joints follow arm.arm_mjcf."""
    bar = env.model.geom("bar")
    bar_pos, bar_size = bar.pos.copy(), bar.size.copy()
    L = 1.0 / K
    bar_rgb = " ".join(f"{c:.3f}" for c in rgb01(fig2d.BAR_COLOR))
    world = []
    for i, (ox, oy) in enumerate(OFFSETS):
        gx, gy = goals[i] + OFFSETS[i]
        world.append(
            f'<geom type="box" pos="{ox + bar_pos[0]} {oy + bar_pos[1]} {bar_pos[2]}" '
            f'size="{bar_size[0]} {bar_size[1]} {bar_size[2]}" rgba="{bar_rgb} 1"/>'
            f'<geom type="cylinder" pos="{gx} {gy} {FLOOR_Z + 0.002}" size="{arm.GOAL_TOL * 1.7} 0.002" material="goal"/>'
            f'<geom type="sphere" pos="{gx} {gy} 0" size="{arm.GOAL_TOL}" material="goal"/>'
            f'<geom type="cylinder" pos="{ox} {oy} {FLOOR_Z / 2 - 0.008}" size="0.046 {-FLOOR_Z / 2 - 0.006}" material="base"/>')
        chain = ""
        for j in range(K):
            pos = f"{ox} {oy} 0" if j == 0 else f"{L} 0 0"
            chain += (f'<body name="a{i}_l{j}" pos="{pos}"><joint name="a{i}_j{j}" type="hinge" axis="0 0 1" '
                      f'range="{-arm.JLIM} {arm.JLIM}" limited="true"/>'
                      f'<geom type="capsule" fromto="0 0 0 {L} 0 0" size="{LINK_R}" material="link"/>'
                      f'<geom type="cylinder" size="{LINK_R * 1.55} {LINK_R * 1.45}" material="hub"/>'
                      f'<geom type="sphere" pos="0 0 {LINK_R * 1.45}" size="{LINK_R * 0.6}" material="base"/>')
        chain += f'<site name="a{i}_ee" pos="{L} 0 0" size="0.001" rgba="0 0 0 0"/>'
        chain += f'<geom type="sphere" pos="{L} 0 0" size="{LINK_R * 1.25}" material="base"/>' + "</body>" * K
        world.append(chain)
    cx, cy = OFFSETS.mean(0) + (0.45, -0.06)
    return f"""<mujoco model="narm_render">
  <compiler angle="radian"/>
  <statistic center="{cx} {cy} 0" extent="1.5"/>
  <visual>
    <global offwidth="{width}" offheight="{height}" fovy="{FOVY}"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.22 0.22 0.22" specular="0.05 0.05 0.05"/>
    <map shadowclip="2.5" shadowscale="0.9"/>
    <rgba haze="0.86 0.89 0.93 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.72 0.80 0.90" rgb2="0.97 0.98 1.0" width="256" height="1536"/>
    <texture name="checker" type="2d" builtin="checker" rgb1="0.90 0.915 0.93" rgb2="0.815 0.84 0.87" width="512" height="512"/>
    <material name="floor" texture="checker" texuniform="true" texrepeat="3 3" reflectance="0.0" specular="0.05"/>
    <material name="link" rgba="0.27 0.31 0.38 1" specular="0.5" shininess="0.6"/>
    <material name="hub" rgba="0.80 0.82 0.85 1" specular="0.6" shininess="0.7"/>
    <material name="base" rgba="0.13 0.14 0.17 1" specular="0.3" shininess="0.5"/>
    <material name="goal" rgba="1.0 0.80 0.16 1" emission="0.25" specular="0.4"/>
  </asset>
  <worldbody>
    <light directional="true" pos="{cx - 0.8} {cy - 0.6} 2.5" dir="0.32 0.26 -0.91" diffuse="0.52 0.52 0.52"
           specular="0.25 0.25 0.25" castshadow="true"/>
    <geom type="plane" pos="{cx} {cy} {FLOOR_Z}" size="8 8 0.1" material="floor"/>
    {"".join(world)}
  </worldbody>
</mujoco>"""


class Camera:
    """Free camera plus the matching pinhole projection (for placing text on the rendered image)."""

    def __init__(self, width: int, height: int, azimuth: float, elevation: float, pad: tuple[float, float, float, float],
                 cell_y: tuple[float, float] = CELL_Y):
        """pad = (left, top, right, bottom) pixels of the image to keep free of the arm areas."""
        self.w, self.h = width, height
        az, el = np.radians(azimuth), np.radians(elevation)
        self.f = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.u = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
        self.r = np.cross(self.f, self.u)
        self.focal = 0.5 * height / np.tan(np.radians(FOVY) / 2)
        pts = np.array([(ox + x, oy + y, 0.0) for ox, oy in OFFSETS for x in CELL_X for y in cell_y])
        look = pts.mean(0)
        dist = 5.0
        left, top, right, bottom = pad
        for _ in range(60):                                      # fit the arm areas into the padded image
            self.pos = look - dist * self.f
            px = self.project(pts)
            lo, hi = px.min(0), px.max(0)
            scale = max((hi[0] - lo[0]) / (width - left - right), (hi[1] - lo[1]) / (height - top - bottom))
            shift = 0.5 * (lo + hi) - np.array([0.5 * (left + width - right), 0.5 * (top + height - bottom)])
            look = look + (shift[0] * self.r - shift[1] * self.u) * dist / self.focal
            dist *= scale ** 0.7
        self.pos = look - dist * self.f
        self.mj = mujoco.MjvCamera()
        self.mj.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.mj.lookat[:] = look
        self.mj.distance, self.mj.azimuth, self.mj.elevation = dist, azimuth, elevation

    def project(self, pts) -> np.ndarray:
        d = np.atleast_2d(pts) - self.pos
        z = d @ self.f
        return np.stack([0.5 * self.w + self.focal * (d @ self.r) / z, 0.5 * self.h - self.focal * (d @ self.u) / z], -1)


class Scene:
    alive: list = []   # keep every renderer until exit: freeing one mid-run corrupts later frames under Mesa software EGL

    def __init__(self, env: arm.ArmEnv, goals: np.ndarray, width: int, height: int, azimuth: float, elevation: float,
                 pad, cell_y=CELL_Y):
        self.model = mujoco.MjModel.from_xml_string(scene_xml(env, goals, width * SS, height * SS))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=height * SS, width=width * SS, max_geom=4000)
        Scene.alive.append(self.renderer)
        self.cam = Camera(width, height, azimuth, elevation, pad, cell_y)
        self.size = (width, height)

    def pose(self, q: np.ndarray) -> None:
        """q [N_ARMS, K]."""
        self.data.qpos[:] = q.ravel()
        mujoco.mj_forward(self.model, self.data)

    def joints(self) -> np.ndarray:
        """[N_ARMS, K+1, 2] in each arm's own frame."""
        return np.stack([np.vstack([[self.data.body(f"a{i}_l{j}").xpos[:2] for j in range(K)],
                                    self.data.site(f"a{i}_ee").xpos[:2]]) - OFFSETS[i] for i in range(N_ARMS)])

    def render(self, q: np.ndarray, trails: list[np.ndarray], sides: np.ndarray) -> Image.Image:
        """trails[i] [t, 2]: tip path of arm i up to now, drawn in the colour of its side."""
        self.pose(q)
        self.renderer.update_scene(self.data, camera=self.cam.mj)
        scn = self.renderer.scene
        for i, path in enumerate(trails):
            rgba = np.append(rgb01(fig2d.SIDE_COLOR[int(sides[i])]), 1.0).astype(np.float32)
            pts = np.column_stack([path + OFFSETS[i], np.zeros(len(path))])
            for a, b in zip(pts[:-1], pts[1:]):
                if np.linalg.norm(b - a) < 1e-4:
                    continue
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0085, a, b)
                g.emission = 0.35
                scn.ngeom += 1
        return Image.fromarray(self.renderer.render()).resize(self.size, Image.Resampling.LANCZOS)


# ---------------------------------------------------------------- text
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def arm_labels(draw: ImageDraw.ImageDraw, cam: Camera, size: int) -> None:
    for i, (ox, oy) in enumerate(OFFSETS):
        x, y = cam.project((ox - 0.03, oy + 0.205, 0.0))[0]
        draw.text((x, y), f"arm {i + 1}", font=font(size), fill=GREY, anchor="lm")


def legend(draw: ImageDraw.ImageDraw, cx: float, y: float, size: int) -> None:
    items = [("line", fig2d.ABOVE, "passes above"), ("line", fig2d.BELOW, "passes below"),
             ("bar", fig2d.BAR_COLOR, "bar"), ("dot", "#FFCC29", "goal")]
    f = font(size)
    mark, gap, sep = 1.8 * size, 0.5 * size, 2.2 * size
    x = cx - (sum(mark + gap + f.getlength(t) for *_, t in items) + sep * (len(items) - 1)) / 2
    for kind, color, text in items:
        if kind == "dot":
            r = 0.45 * size
            draw.ellipse([x + mark / 2 - r, y - r, x + mark / 2 + r, y + r], fill=color, outline=INK)
        else:
            draw.line([x, y, x + mark, y], fill=color, width=round(size * (0.45 if kind == "bar" else 0.3)))
        draw.text((x + mark + gap, y), text, font=f, fill=INK, anchor="lm")
        x += mark + gap + f.getlength(text) + sep


# ---------------------------------------------------------------- composition
TITLES = (("independent sides", "each arm's side is drawn on its own"), ("same side", "all arms take arm 1's side"))


class SideBySide:
    """Two panels (one render each) under titles, over a legend and a footnote."""

    def __init__(self, env, goals, trajs, sides, width: int = 1280):
        self.u = width / 1280
        u = self.u
        self.head, self.foot, self.gap = round(92 * u), round(100 * u), round(6 * u)
        self.pw, self.ph = (width - self.gap) // 2, round(350 * u)
        self.width, self.height = width, self.head + self.ph + self.foot
        self.height += self.height % 2
        self.scene = Scene(env, goals, self.pw, self.ph, azimuth=90.0, elevation=-48.0,
                           pad=(8 * u, 8 * u, 8 * u, 8 * u))
        self.q, self.paths, self.sides = trajs, [], sides
        for q in trajs:                                          # tip paths from this scene's own forward kinematics
            tips = []
            for qt in q:
                self.scene.pose(qt)
                tips.append(self.scene.joints()[:, -1].copy())
            self.paths.append(np.stack(tips, 1))                 # [N_ARMS, frames, 2]
        self.base = self._chrome()

    def _chrome(self) -> Image.Image:
        u, W = self.u, self.width
        im = Image.new("RGB", (W, self.height), "white")
        d = ImageDraw.Draw(im)
        for p, (title, sub) in enumerate(TITLES):
            cx = p * (self.pw + self.gap) + self.pw / 2
            d.text((cx, 33 * u), title, font=font(round(34 * u), True), fill=INK, anchor="mm")
            d.text((cx, 70 * u), sub, font=font(round(21 * u)), fill="#444444", anchor="mm")
        y = self.head + self.ph
        legend(d, W / 2, y + 27 * u, round(20 * u))
        for n, line in enumerate(("Rendered in MuJoCo, simulation only. Expert demonstrations, no trained policy.",
                                  "Each arm has its own bar and goal; arms do not interact. Only the arm tip must avoid the bar.")):
            d.text((W / 2, y + (58 + 25 * n) * u), line, font=font(round(18 * u)), fill=GREY, anchor="mm")
        return im

    def frame(self, t: int) -> Image.Image:
        im = self.base.copy()
        for p in range(2):
            panel = self.scene.render(self.q[p][t], [path[:t + 1] for path in self.paths[p]], self.sides[p])
            arm_labels(ImageDraw.Draw(panel), self.scene.cam, round(18 * self.u))
            im.paste(panel, (p * (self.pw + self.gap), self.head))
        return im


def still(env, goals, q, sides, out: Path) -> None:
    W, H = 1600, 900
    scene = Scene(env, goals, W, H, azimuth=76.0, elevation=-40.0, pad=(24, 122, 24, 70),
                  cell_y=(-0.31, 0.225))                               # same side only: nothing goes far below
    tips = []
    for qt in q[:STEPS_PNG + 1]:
        scene.pose(qt)
        tips.append(scene.joints()[:, -1].copy())
    im = scene.render(q[STEPS_PNG], list(np.stack(tips, 1)), sides)
    d = ImageDraw.Draw(im)
    arm_labels(d, scene.cam, 23)
    d.text((W / 2, 42), "same side: all four arms pass their bar on the same side", font=font(34, True), fill=INK,
           anchor="mm")
    d.text((W / 2, 86), "each arm has its own bar and goal; arms do not interact", font=font(23), fill="#444444",
           anchor="mm")
    d.text((W / 2, H - 30), "Rendered in MuJoCo, simulation only. Expert demonstration, no trained policy. "
           "Only the arm tip must avoid the bar.", font=font(21), fill="#3D4450", anchor="mm")
    im.save(out, optimize=True)


def write_gif(comp: SideBySide, out: Path, sheet: Path | None) -> None:
    steps = fig2d.T
    frames = [comp.frame(t) for t in range(steps + 1)]
    # one shared palette, no dithering: static pixels stay identical between frames (small file, no flicker).
    # The palette is taken from several frames plus swatches, so that the small coloured parts are not merged away.
    sample = Image.new("RGB", (comp.width, 3 * comp.height + 120), "white")
    for n, t in enumerate((0, 27, steps)):
        sample.paste(frames[t], (0, n * comp.height))
    d = ImageDraw.Draw(sample)
    for n, c in enumerate((fig2d.ABOVE, fig2d.BELOW, fig2d.BAR_COLOR, "#FFCC29")):
        d.rectangle([n * comp.width // 4, 3 * comp.height, (n + 1) * comp.width // 4 - 1, 3 * comp.height + 119], fill=c)
    pal = sample.quantize(colors=200, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    rgb = np.array(pal.getpalette(), np.uint8).reshape(-1, 3)
    rgb[rgb.min(1) >= 251] = 255
    pal = Image.new("P", (1, 1))
    pal.putpalette(rgb.ravel().tolist())
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durations = [500] + [50] * (steps - 1) + [1000]              # ms: hold the start, real time, hold the goal
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    if sheet is not None:
        picks = (0, 18, 27, 38, steps)
        w, h = comp.width // 2, comp.height // 2
        im = Image.new("RGB", (2 * w, 3 * h), "white")
        for n, t in enumerate(picks):
            im.paste(q[t].convert("RGB").resize((w, h), Image.Resampling.LANCZOS), ((n % 2) * w, (n // 2) * h))
        im.save(sheet)


def write_mp4(comp: SideBySide, out: Path, per_step: int, fps: int) -> None:
    last = len(comp.q[0]) - 1                                    # comp holds the interpolated trajectories
    hold_start, hold_end = fps // 2, fps
    order = [0] * hold_start + list(range(1, last)) + [last] * hold_end
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
           f"{comp.width}x{comp.height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cache = {}
    for t in order:
        if t not in cache:
            cache = {t: comp.frame(t).tobytes()}
        proc.stdin.write(cache[t])
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def interpolate(q: np.ndarray, per_step: int) -> np.ndarray:
    """q [T+1, ...] -> [T*per_step+1, ...], linear between control steps."""
    t = np.arange((len(q) - 1) * per_step + 1) / per_step
    i = np.minimum(t.astype(int), len(q) - 2)
    w = (t - i).reshape(-1, *([1] * (q.ndim - 1)))
    return (1 - w) * q[i] + w * q[i + 1]


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    ap.add_argument("--sheet", type=Path, default=None, help="also tile a few GIF frames for checking")
    a = ap.parse_args()

    arm_eval.set_config(fig2d.BAR_HALF, fig2d.T)
    sigma = narm.sigma_for_rho(K, fig2d.RHO)
    c0, c1 = (narm.generate_demos(N_ARMS, K, fig2d.NUM, fig2d.SEED, c, q0_sigma=sigma) for c in ("C0", "C1"))
    assert np.array_equal(c0.goals, c1.goals) and np.array_equal(c0.q0, c1.q0)
    ep = int(np.flatnonzero(c0.sides.sum(1) == 0)[0])            # the episode narm_fig_scene.py shows
    goals = c0.goals[ep]
    trajs = [np.swapaxes(d.q_traj[ep], 0, 1) for d in (c0, c1)]  # [T+1, N_ARMS, K]
    sides = [d.side_obs[ep] for d in (c0, c1)]
    assert len(set(sides[1].tolist())) == 1, "same-side demonstrations are not on one side"

    # the render scene must reproduce the simulation's link and joint positions, and the usual demonstration checks hold
    env = arm.ArmEnv(K)
    probe = Scene(env, goals, 64, 64, 90.0, -48.0, (0, 0, 0, 0))
    for d, q in zip((c0, c1), trajs):
        P = np.stack([fig2d.joint_positions(env, d.q_traj[ep, i]) for i in range(N_ARMS)])
        for i in range(N_ARMS):
            fig2d.check(P[i], d.ee_traj[ep, i], d.goals[ep, i], int(d.sides[ep, i]))
        for t in range(fig2d.T + 1):
            probe.pose(q[t])
            assert np.allclose(probe.joints(), P[:, t], atol=1e-9), "render model differs from the simulation model"
    print(f"episode {ep}, sides {[s.tolist() for s in sides]}; render geometry matches dpm/arm.py")

    a.out.mkdir(parents=True, exist_ok=True)
    still(env, goals, trajs[1], sides[1], a.out / "narm_mujoco.png")
    write_gif(SideBySide(env, goals, trajs, sides, width=1200), a.out / "narm_mujoco.gif", a.sheet)
    per_step, fps = 3, 60
    assert abs(per_step / fps - arm.DT) < 1e-12, "MP4 is not real time"
    write_mp4(SideBySide(env, goals, [interpolate(q, per_step) for q in trajs], sides, width=1600),
              a.out / "narm_mujoco.mp4", per_step, fps)
    for f in ("narm_mujoco.png", "narm_mujoco.gif", "narm_mujoco.mp4"):
        print(f"{a.out / f}  {(a.out / f).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
