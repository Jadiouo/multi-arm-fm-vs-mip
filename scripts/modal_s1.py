"""Run the S1 runner (scripts/run_s1.py) on Modal CPU containers, one cell per container call.

Same cell definition, seeds, training/eval/probe code and jsonl row format as run_s1.py (compute_group is imported,
not copied). The local side only dispatches `.map()` and appends finished rows to results/s1/<tag>.jsonl
(resumable: cells already in the file are skipped).

  M=~/Documents/center/.venv/bin/modal
  $M run scripts/modal_s1.py --tag pilot_r1 --bar_half 0.16 --train-base 107000 --eval-base 107500
  $M run scripts/modal_s1.py --tag x --links 3,8 --methods BC-MLP,FlowMatching --n-demos 25 --seeds 1 \
        --train-base 107000 --eval-base 107500 --dry-run          # list cells + cost estimate, no launch
Options mirror run_s1.py (--links --methods --n-demos --seeds --train-base --eval-base --steps --eval-eps --probe-n
--bar-half --t-len --out, and the default-off --mmd --const-goal --q0-jitter S --d2). Env: MODAL_S1_MAX (max containers, default 32), MODAL_S1_CPU (default 1.0).
The ephemeral app ends when the command exits; check with `$M app list` (should show no running app).
"""
import json, os, sys, time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
MAX_CONT = int(os.environ.get("MODAL_S1_MAX", "32"))
CPU = float(os.environ.get("MODAL_S1_CPU", "1.0"))
CELL_TIMEOUT = 3 * 3600          # per-call hard limit (one cell is ~6-15 min)
USD_PER_CORE_S = 0.0000131       # Modal CPU list price (approx.), memory billed separately (~0.00000222/GiB-s)
USD_PER_GIB_S = 0.00000222
MEM_MIB = 2048

# versions must match the project .venv (torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1, mujoco 3.17.0)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.1+cpu", index_url="https://download.pytorch.org/whl/cpu",
                 extra_index_url="https://pypi.org/simple")
    .pip_install("numpy==2.5.4", "scipy==1.18.1", "mujoco==3.17.0")
    .env({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "DPM_THREADS": "1"})
    .add_local_dir(str(ROOT / "dpm"), "/root/proj/dpm", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(ROOT / "scripts" / "run_s1.py"), "/root/proj/scripts/run_s1.py")
)
app = modal.App("dpm-s1", image=image)


@app.function(cpu=CPU, memory=MEM_MIB, timeout=CELL_TIMEOUT, max_containers=MAX_CONT,
              retries=modal.Retries(max_retries=1, initial_delay=5.0))
def run_cell(job):
    sys.path.insert(0, "/root/proj/scripts")
    import run_s1
    rows = [r for r, _ in run_s1.compute_group(job)]
    return rows


@app.local_entrypoint()
def main(tag: str, train_base: int, eval_base: int, links: str = "3,8", methods: str = "BC-MLP,MIP,Diffusion,FlowMatching",
         n_demos: str = "10,25,100,400", seeds: int = 3, steps: int = 24000, eval_eps: int = 100, probe_n: int = 1000,
         bar_half: float = 0.08, t_len: int = 60, out: str = "results/s1", dry_run: bool = False, est_secs: float = 400.0,
         mmd: bool = False, const_goal: bool = False, q0_jitter: float = 0.0, d2: bool = False):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_s1
    assert train_base >= 101000 and eval_base >= 101000
    tr = {train_base + s for s in range(seeds)}
    ev = {eval_base + s for s in range(seeds)}
    dm = {t + run_s1.DEMO_OFFSET for t in tr}
    assert not (tr & ev) and not (ev & dm) and not (tr & dm) and min(dm) >= 200000, "seed ranges overlap"
    odir = ROOT / out if not os.path.isabs(out) else Path(out)
    odir.mkdir(parents=True, exist_ok=True)
    f = odir / f"{tag}.jsonl"
    done = run_s1.load_done(f, dict(bar_half=bar_half, T=t_len))
    # "file" is unused in the container (rows come back to this process); device is always cpu on Modal
    opts = dict(tag=tag, steps=steps, eval_eps=eval_eps, probe_n=probe_n, bar_half=bar_half, T=t_len, device="cpu",
                train_base=train_base, eval_base=eval_base, file="",
                mmd=mmd, const_goal=const_goal, q0_jitter=q0_jitter, d2=d2,
                prov=run_s1.provenance.capture())   # git/argv captured locally (container has no repo); default-off switches (see run_s1.py)
    jobs = [(opts, nl, nd, s, [m]) for nl in map(int, links.split(",")) for nd in map(int, n_demos.split(","))
            for s in range(seeds) for m in methods.split(",") if (m, nl, nd, s) not in done]
    per_cell_usd = est_secs * (CPU * USD_PER_CORE_S + MEM_MIB / 1024 * USD_PER_GIB_S)
    print(f"{tag}: {len(jobs)} cells to run, {len(done)} already done, max_containers={MAX_CONT}, cpu={CPU}; "
          f"est. cost at {est_secs:.0f}s/cell = US${len(jobs) * per_cell_usd:.2f}", flush=True)
    if dry_run or not jobs:
        return
    t0, n_ok, n_err = time.time(), 0, 0
    secs = []
    for res in run_cell.map(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(res, BaseException):
            n_err += 1
            print(f"ERROR {type(res).__name__}: {str(res)[:300]}", flush=True)
            continue
        for r in res:
            run_s1.append_row(f, r)
            n_ok += 1
            secs.append(r["secs"])
            print(f"{r['method']:12s} L={r['n_links']:2d} nd={r['n_demos']:4d} s={r['seed_idx']} succ={r['success']:.2f} "
                  f"norm={r['norm_success']:.2f} probe_mid={r['probe_mid']:.2f} loss={r['final_loss']:.4f} "
                  f"({r['secs']:.0f}s)  [{n_ok}/{len(jobs)}]", flush=True)
    wall = time.time() - t0
    cs = sum(secs)
    print(f"{tag}: {n_ok} ok, {n_err} failed (rerun to resume); wall {wall:.0f}s; sum cell secs {cs:.0f}s "
          f"(mean {cs / max(1, len(secs)):.0f}s); compute cost ~US${cs * (CPU * USD_PER_CORE_S + MEM_MIB / 1024 * USD_PER_GIB_S):.2f}",
          flush=True)
