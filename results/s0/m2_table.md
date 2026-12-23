# M2 bimodal navigation (D=2), 200 demos, 3 seeds, 100 eval episodes/seed

Seeds 100000..100002; mean ± std over seeds (std is population std, n=3).
Demo left fraction per seed: [0.505, 0.485, 0.44]; corr(start y, mode) per seed: [0.139, 0.099, 0.019]; demo jerk 9.7.

| method | params | success | collision | mode TV | left frac | mode defined | switch rate | jerk | probe left | probe middle | probe right |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BC-MLP | 239,776 | 0.967 ± 0.017 | 0.033 ± 0.017 | 0.107 ± 0.079 | 0.583 ± 0.105 | 0.967 ± 0.017 | 0.000 ± 0.000 | 4.6 ± 0.1 | 0.33 ± 0.47 | 0.33 ± 0.47 | 0.33 ± 0.47 |
| MIP | 239,776 | 0.997 ± 0.005 | 0.003 ± 0.005 | 0.078 ± 0.047 | 0.555 ± 0.060 | 0.997 ± 0.005 | 0.000 ± 0.000 | 3.2 ± 0.0 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 |
| Diffusion | 239,776 | 0.933 ± 0.040 | 0.067 ± 0.040 | 0.053 ± 0.036 | 0.501 ± 0.060 | 0.933 ± 0.040 | 0.007 ± 0.005 | 8.6 ± 0.4 | 0.48 ± 0.06 | 0.04 ± 0.02 | 0.48 ± 0.04 |
| FlowMatching | 239,776 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.020 ± 0.007 | 0.467 ± 0.045 | 1.000 ± 0.000 | 0.000 ± 0.000 | 7.1 ± 0.1 | 0.48 ± 0.03 | 0.00 ± 0.00 | 0.52 ± 0.03 |

mode TV = |left_frac(rollouts) - left_frac(demos)|, over rollouts that cross x=3 (`mode defined`); colliding episodes that stop before x=3 are excluded from TV. switch = y-side flips inside |x-3|<1.6. probe = open-loop check at the exactly symmetric start obs: fraction of 300 sampled chunks whose net lateral displacement is >+0.3 (left), <-0.3 (right) or in between (middle = averaged, heads into the obstacle).
