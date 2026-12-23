# M2 bimodal navigation (D=2), 200 demos, 3 seeds, 100 eval episodes/seed

Seeds 100000..100002; mean ± std over seeds (std is population std, n=3).
Demo left fraction per seed: [0.505, 0.485, 0.44]; corr(start y, mode) per seed: [0.139, 0.099, 0.019]; demo jerk 9.7.

| method | params | success | collision | mode TV | left frac | mode defined | switch rate | jerk | probe left | probe middle | probe right |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BC-MLP | 239,776 | 0.987 ± 0.012 | 0.013 ± 0.012 | 0.075 ± 0.052 | 0.552 ± 0.069 | 0.987 ± 0.012 | 0.000 ± 0.000 | 3.6 ± 0.1 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 |
| MIP | 239,776 | 0.940 ± 0.014 | 0.060 ± 0.014 | 0.055 ± 0.045 | 0.429 ± 0.080 | 0.940 ± 0.014 | 0.000 ± 0.000 | 2.8 ± 0.1 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 |
| Diffusion | 239,776 | 0.413 ± 0.033 | 0.497 ± 0.005 | 0.127 ± 0.059 | 0.512 ± 0.157 | 0.543 ± 0.012 | 0.017 ± 0.005 | 12.2 ± 0.7 | 0.41 ± 0.05 | 0.06 ± 0.00 | 0.52 ± 0.05 |
| FlowMatching | 239,776 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.010 ± 0.007 | 0.477 ± 0.033 | 1.000 ± 0.000 | 0.000 ± 0.000 | 8.1 ± 0.2 | 0.46 ± 0.01 | 0.01 ± 0.00 | 0.53 ± 0.01 |

mode TV = |left_frac(rollouts) - left_frac(demos)|, over rollouts that cross x=3 (`mode defined`); colliding episodes that stop before x=3 are excluded from TV. switch = y-side flips inside |x-3|<1.6. probe = open-loop check at the exactly symmetric start obs: fraction of 300 sampled chunks whose net lateral displacement is >+0.3 (left), <-0.3 (right) or in between (middle = averaged, heads into the obstacle).
