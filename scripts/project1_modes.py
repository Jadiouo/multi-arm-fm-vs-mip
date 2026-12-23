"""Count above/below obstacle passes for every robot in data/project1/navigation_*.npz."""
import glob, json, sys
from pathlib import Path
import numpy as np
from dpm.nav import mode_of_trajectory

if not glob.glob("data/project1/navigation_*.npz"):
    sys.exit("data/project1/ is not in this repository; results/s0/project1_modes.md is kept as recorded")
rows, tot = [], {1: 0, -1: 0, 0: 0}
for f in sorted(glob.glob("data/project1/navigation_*.npz")):
    d = np.load(f, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    cx, cy, r = meta["obstacles"][0]
    st = d["states"]  # [T,N,2]
    ms = [mode_of_trajectory(st[:, i], cx, cy) for i in range(st.shape[1])]
    c = {k: ms.count(k) for k in (1, -1, 0)}
    for k in c: tot[k] += c[k]
    # y at crossing, for how close to the axis the robots start (is the choice forced by start side?)
    y0 = st[0, :, 1] - cy
    agree = int(sum((np.sign(y0[i]) == m) for i, m in enumerate(ms) if m != 0))
    rows.append((Path(f).name, meta["N"], meta["seed"], c[1], c[-1], c[0], agree, sum(c.values())))
L = ["# project 1 navigation demos: side of obstacle at x = obstacle cx", "",
     "Mode = sign of (y - cy) when a robot's path first crosses x = cx (above = 'left', +y; below = 'right', -y); "
     "0 = never crosses. Obstacle from meta: [5, 0, r=1]. `start-side agree` = how many robots pass on the same "
     "side as their starting y (if ~all, the mode is determined by the start state, i.e. not ambiguous).", "",
     "| file | N | seed | above(left) | below(right) | no cross | start-side agree | robots |", "|---|---|---|---|---|---|---|---|"]
L += [f"| {a} | {b} | {c} | {e} | {f_} | {g} | {h} | {i} |" for a, b, c, e, f_, g, h, i in rows]
n = sum(tot.values())
agree_all = sum(r[6] for r in rows)
L += ["", f"**Total robot-trajectories: {n}; above/left {tot[1]}, below/right {tot[-1]}, never crossing {tot[0]}.**",
      f"Start-side agreement overall: {agree_all}/{n - tot[0]}.",
      "Caveat: trajectories of the 5/10 robots within one episode are not independent samples, and there are only "
      "6 navigation episodes in total."]
Path("results/s0").mkdir(parents=True, exist_ok=True)
Path("results/s0/project1_modes.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
