"""S0.5 feasibility runs on the D=2 toy. One cell = (method, ddpm_param, variant, n_demos, seed).
Appends one JSON line per finished cell to <out>/<tag>.jsonl (resumable: finished cells are skipped).
Closed loop (eval_eps episodes) + open-loop probe (probe_n samples at the symmetric start).
Seeds: train = train_base + s, eval episodes = eval_base + s, probe sampling = train seed + 7.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import dpm
dpm.setup_cpu()
import torch
from dpm import nav
from dpm.data import make_chunk_dataset
from dpm.policies import POLICIES

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--methods", default="BC-MLP,MIP,Diffusion,FlowMatching")
ap.add_argument("--ddpm_param", default="eps", help="comma list for Diffusion, e.g. eps,v,x0")
ap.add_argument("--variant", default="base")
ap.add_argument("--n_demos", default="200", help="comma list")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--train_base", type=int, required=True)
ap.add_argument("--eval_base", type=int, required=True)
ap.add_argument("--steps", type=int, default=24000)
ap.add_argument("--eval_eps", type=int, default=100)
ap.add_argument("--probe_n", type=int, default=1000)
ap.add_argument("--out", default="results/s0_5")
a = ap.parse_args()
assert a.train_base >= 101000 and a.eval_base >= 101000
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
f = out / f"{a.tag}.jsonl"
done = set()
if f.exists():
    for l in f.read_text().splitlines():
        r = json.loads(l); done.add((r["method"], r["param"], r["n_demos"], r["seed_idx"]))
cells = []
for n in [int(x) for x in a.n_demos.split(",")]:
    for s in range(a.seeds):
        for m in a.methods.split(","):
            for p in (a.ddpm_param.split(",") if m == "Diffusion" else ["-"]):
                cells.append((m, p, n, s))
print(f"{a.tag}: {len(cells)} cells, {len(done)} already done", flush=True)
cache = {}
for (m, p, n, s) in cells:
    if (m, p, n, s) in done:
        continue
    t0 = time.time()
    seed = a.train_base + s
    if (n, s) not in cache:
        cache.clear()
        demos = nav.make_demos(n, seed, variant=a.variant)
        cache[(n, s)] = (demos, make_chunk_dataset(demos, 16))
    demos, ds = cache[(n, s)]
    left = float(np.mean([e.mode == 1 for e in demos]))
    kw = dict(steps=a.steps, seed=seed)
    if m == "Diffusion":
        kw["param"] = p
    pol = POLICIES[m](**kw)
    fit = pol.fit(ds)
    eps = nav.rollout(pol, a.eval_eps, seed=a.eval_base + s, variant=a.variant)
    r = nav.summarize(eps, left)
    torch.manual_seed(seed + 7)
    lat = nav.probe_lateral(pol, a.probe_n)
    r.update(nav.probe_fracs(lat))
    mid = (np.abs(lat) <= nav.PROBE_THRESH).astype(float)
    r["probe_mid_ci"] = nav.bootstrap_ci(mid, seed=seed)
    r.update(method=m, param=p, variant=a.variant, n_demos=n, seed_idx=s, seed=seed, eval_seed=a.eval_base + s,
             steps=a.steps, eval_eps=a.eval_eps, n_chunks=len(ds), demo_left_frac=left,
             final_loss=fit["final_loss"], secs=time.time() - t0, probe_lat=[round(float(x), 4) for x in lat])
    r = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()}
    with open(f, "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(f"{m:12s} {p:3s} n={n:4d} s={s} succ={r['success']:.2f} coll={r['collision']:.2f} "
          f"probe L/M/R={r['probe_left']:.2f}/{r['probe_mid']:.2f}/{r['probe_right']:.2f} ({r['secs']:.0f}s)", flush=True)
