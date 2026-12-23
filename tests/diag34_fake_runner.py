"""Stand-in for scripts/run_s1.py used by the diag34 job-script tests (tests/test_analyze_diag34.py).  It writes rows copied from the BASELINE rows with the requested
settings, sleeps per cell, and keeps a child process alive in the same process group (like a Pool worker), so orphan detection is meaningful.
Environment: SB (sandbox root), FAKE_DELAY (s per cell), FAKE_LOSS (final_loss multiplier on health tags), FAKE_HANG_AFTER (hang after this many rows of this call)."""
import argparse, json, os, subprocess, sys, time

sys.path.insert(0, os.environ["SB"] + "/scripts")
ap = argparse.ArgumentParser()
for a in "tag methods lr act_norm width steps sample_steps q0_jitter q0_jitter_mode train_base eval_base T bar_half device workers out links n_demos seeds seed_start".split():
    ap.add_argument("--" + a)
ap.add_argument("--q0_jitter_train", action="store_true")
ap.add_argument("--mmd", action="store_true")
ap.add_argument("runner")
a = ap.parse_args()
import diag34_arms as AR  # noqa: E402

sha = subprocess.check_output(["git", "-C", os.path.dirname(os.path.dirname(a.runner)), "rev-parse", "HEAD"], text=True).strip()
tab = AR.baseline_table()
os.makedirs(a.out, exist_ok=True)
f = f"{a.out}/{a.tag}.jsonl"
done = set()
if os.path.exists(f):
    for l in open(f):
        r = json.loads(l)
        done.add((r["n_links"], r["n_demos"], r["seed_idx"]))
child = subprocess.Popen([sys.executable, "-c", "import time\ntime.sleep(1e6)", os.environ["SB"]])      # pool-worker stand-in; argv carries the sandbox path
delay = float(os.environ.get("FAKE_DELAY", "0.02"))
lossmult = float(os.environ.get("FAKE_LOSS", "1"))
hang_after = int(os.environ.get("FAKE_HANG_AFTER", "-1"))
written = 0
try:
    for D in map(int, a.links.split(",")):
        for n in map(int, a.n_demos.split(",")):
            for s in range(int(a.seed_start), int(a.seed_start) + int(a.seeds)):
                if (D, n, s) in done:
                    continue
                if hang_after >= 0 and written >= hang_after:
                    time.sleep(1e6)
                time.sleep(delay)
                r = dict(tab[(a.methods, D, n, s)])
                for k in ("width", "act_norm", "lr", "sample_steps"):
                    r.pop(k, None)
                if int(a.width) != 256:
                    r["width"] = int(a.width)
                if a.act_norm != "minmax":
                    r["act_norm"] = a.act_norm
                if int(a.sample_steps) != 20:
                    r["sample_steps"] = int(a.sample_steps)
                r.update(q0_jitter=float(a.q0_jitter), steps=int(a.steps), git_sha=sha, git_dirty=False, argv=sys.argv, torch_version=AR.TORCH_VERSION)
                if "health" in a.tag:
                    r["final_loss"] = r["final_loss"] * lossmult
                with open(f, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                written += 1
finally:
    child.terminate()
