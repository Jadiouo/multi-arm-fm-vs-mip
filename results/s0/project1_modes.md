# project 1 navigation demos: side of obstacle at x = obstacle cx

Mode = sign of (y - cy) when a robot's path first crosses x = cx (above = 'left', +y; below = 'right', -y); 0 = never crosses. Obstacle from meta: [5, 0, r=1]. `start-side agree` = how many robots pass on the same side as their starting y (if ~all, the mode is determined by the start state, i.e. not ambiguous).

| file | N | seed | above(left) | below(right) | no cross | start-side agree | robots |
|---|---|---|---|---|---|---|---|
| navigation_N10_seed0.npz | 10 | 0 | 4 | 6 | 0 | 9 | 10 |
| navigation_N10_seed1.npz | 10 | 1 | 6 | 4 | 0 | 9 | 10 |
| navigation_N10_seed2.npz | 10 | 2 | 4 | 6 | 0 | 9 | 10 |
| navigation_N5_seed0.npz | 5 | 0 | 2 | 3 | 0 | 5 | 5 |
| navigation_N5_seed1.npz | 5 | 1 | 3 | 2 | 0 | 4 | 5 |
| navigation_N5_seed2.npz | 5 | 2 | 2 | 3 | 0 | 5 | 5 |

**Total robot-trajectories: 45; above/left 21, below/right 24, never crossing 0.**
Start-side agreement overall: 41/45.
Caveat: trajectories of the 5/10 robots within one episode are not independent samples, and there are only 6 navigation episodes in total.
