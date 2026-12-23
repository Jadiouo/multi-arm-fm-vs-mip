# diffusion-policy-multimodal

Generative control policies vs. action dimension D. See `docs/PLAN.md` (plan) and `PROGRESS.md` (decisions).
This repo currently holds the **S0 pipeline** (D=2 toys).

## Layout
- `dpm/policies.py` Policy interface (`fit(dataset)`, `sample(obs, n_samples) -> [B,H_p,D]`) with BC-MLP, MIP, DDPM(+DDIM), flow matching; one shared MLP backbone (`dpm/nets.py`)
- `dpm/normalize.py` action -> [-1,1], obs standardisation; `dpm/data.py` chunk dataset (H_p=16)
- `dpm/nav.py` bimodal navigation toy: demos, closed-loop receding-horizon rollout (H_a=8), mode/jerk metrics
- `scripts/` `run_s05.py` + `summarize_s05.py` (S0.5 feasibility runs -> `results/s0_5/`), `run_m1.py`, `run_m2.py`, `run_probe.py` (open-loop probe figure), `project1_modes.py`; `tests/`; outputs in `results/s0/`

## Rerun S0 (CPU only, 1 thread by default; `DPM_THREADS` up to 4)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python numpy matplotlib scipy pytest setuptools
uv pip install --python .venv/bin/python --no-build-isolation -e .
export CUDA_VISIBLE_DEVICES=""
.venv/bin/pytest -q
.venv/bin/python scripts/run_m1.py            # results/s0/m1_denoising.png
.venv/bin/python scripts/run_m2.py            # results/s0/m2_table.md, m2_trajectories.png (~40 min on 1 thread)
.venv/bin/python scripts/project1_modes.py    # results/s0/project1_modes.md
```
`run_m2.py` options: `--n_demos 200 --steps 24000 --eval_eps 100 --seeds 3`. Seeds start at 100000.
MIP follows the official repo (MIT): `mip/losses.py::mip_loss`, `mip/samplers.py::mip_sampler`.

## Reading the open-loop probe (important)
The probe (`scripts/run_probe.py`, `m2_probe.png`) samples action chunks at the exactly symmetric start. **BC-MLP's open-loop behaviour depends on the seed**: across the 3 S0 seeds it committed to the left, to the right, or to the middle. It must not be read as "BC always averages the modes"; MIP (deterministic, two-step regression) is the consistent mean-seeker (middle = 1.00), while DDPM/FM split into both sides. Closed-loop success does not reveal this (feedback breaks the symmetry), which is why the probe (not success or mode TV) is the primary H2 metric; see `docs/ANALYSIS_PLAN.md`.

## S1-a: planar n-link arm (`dpm/arm.py`, `docs/S1_design.md`)
`generate_demos(n, num, seed, sweep="A") -> ArmDemoSet` (`.episodes` are `dpm.data.Episode`, `.meta` quality stats, `.chunks(H_p)` -> `ChunkDataset`).
`scripts/gen_s1_demos.py` writes `results/s1/demos_n{n}.png` and `demo_quality.md`. Needs `mujoco` (in pyproject). Seeds start at 200000. Sweep B is a prototype only.
