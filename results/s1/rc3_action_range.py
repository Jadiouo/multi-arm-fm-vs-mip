"""RC3: action normalizer range (min/max over chunked actions) for fixed / full-jitter / null-jitter training demos.
Same demo seeds and params as run_s1 (train_base 110000 + DEMO_OFFSET, n=800, sigma 0.02). CPU only."""
import sys, json
from pathlib import Path
sys.path.insert(0, "/home/lex/Documents/diffusion-policy-multimodal")
import numpy as np
import dpm; dpm.setup_cpu(1)
from dpm import arm, arm_eval
sys.path.insert(0, "/home/lex/Documents/diffusion-policy-multimodal/scripts")
import run_s1
arm_eval.set_config(0.16, 60)
out = {}
for d in (3, 8):
    for s in range(3):
        dseed = 110000 + s + run_s1.DEMO_OFFSET
        for name, sig, mode in (("fixed", 0.0, "full"), ("full", 0.02, "full"), ("null", 0.02, "null")):
            ds = arm.generate_demos(d, 800, dseed, sweep="A", q0_sigma=sig, q0_mode=mode).chunks(arm_eval.H_P)
            a = ds.act.reshape(-1, ds.act.shape[-1])
            lo, hi = a.min(0), a.max(0)
            out[f"{name}|{d}|{s}"] = dict(lo=lo.tolist(), hi=hi.tolist(), width=(hi - lo).tolist(), p99w=(np.quantile(a, .995, 0) - np.quantile(a, .005, 0)).tolist(), std=a.std(0).tolist())
        print(d, s, flush=True)
Path("/home/lex/Documents/diffusion-policy-multimodal/.scratch/rc3_action_range.json").write_text(json.dumps(out))
for d in (3, 8):
    for name in ("fixed", "full", "null"):
        w = np.mean([out[f"{name}|{d}|{s}"]["width"] for s in range(3)], 0)
        p = np.mean([out[f"{name}|{d}|{s}"]["p99w"] for s in range(3)], 0)
        sd = np.mean([out[f"{name}|{d}|{s}"]["std"] for s in range(3)], 0)
        print(d, name, "width", np.round(w, 3), "| p99 width", np.round(p, 3), "| std", np.round(sd, 4))
