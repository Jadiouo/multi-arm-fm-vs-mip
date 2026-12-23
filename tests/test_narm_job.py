"""Sandbox tests of scripts/narm_job.sh (+ scripts/narm_job_check.py) with a FAKE runner: no GPU, no training, no real result.
Each test builds a throw-away git repo (copies of the job, the checker, run_s2.py and dpm/, committed and tagged narm-prerun), so the
preflight (tag, HEAD == tag, clean tree) passes for real. The fake runner parses its argv with run_s2's own parser, appends one row per
(config x n x seed x method) cell, skips finished cells (like the real runner), starts a grandchild process, and can misbehave
(FAKE_MODE = hang | die | dirty | badrho). Covered: --dry-run, normal run + re-submit skip, TERM leaves no process and the re-submit
adds no duplicate row, watchdog, memory exit 75, preflight failures, row-check failures, runner death, no result value printed."""
import json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
SECRET = "0.123457"                      # the fake rows' 'success'; it must never show up in the job's output or log

FAKE = r'''
import json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_s2, torch
from dpm import provenance, narm
a = run_s2.parse(); o = vars(a)
mode = os.environ.get("FAKE_MODE", "normal"); delay = float(os.environ.get("FAKE_DELAY", "0.3"))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); f = out / f"{a.tag}.jsonl"
keys = lambda r: (r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])
done = {keys(json.loads(l)) for l in f.read_text().splitlines() if l.strip()} if f.exists() else set()
methods = a.methods.split(","); mcfg = run_s2.method_cfgs(o, methods)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", "FAKE_GRANDCHILD", str(out)])
prov = provenance.capture(); written = 0
for N, k in run_s2.parse_configs(o):
    for nd in [int(x) for x in a.n_demos.split(",")]:
        for s in range(a.seed_start, a.seed_start + a.seeds):
            for m in methods:
                if (m, N, k, nd, s) in done:
                    continue
                time.sleep(delay)
                seed = a.train_base + s
                r = dict(method=m, n_arms=N, n_links=k, n_demos=nd, seed_idx=s, seed=seed, eval_seed=a.eval_base + s, demo_seed=seed + 100000,
                         rho_train=a.rho_train if mode != "badrho" else 0.5, rho_eval=a.rho_eval, opt_sigma_train=a.sigma_train, opt_sigma_eval=a.sigma_eval, sigma_train=(narm.sigma_for_rho(k, a.rho_train) if a.rho_train is not None else None) if mode != "badsigma" else 0.1, sigma_eval=narm.sigma_for_rho(k, a.rho_eval) if a.rho_eval is not None else None,
                         bar_half=a.bar_half, T=a.T, eval_eps=a.eval_eps, coupling=a.coupling, probe_n=a.probe_n, q0_jitter_mode=a.q0_jitter_mode,
                         train_seed_offset=a.train_seed_offset, arm_perm=a.arm_perm, success=0.123457, **mcfg[m])
                r.update(prov); r["torch_version"] = torch.__version__
                if mode == "dirty":
                    r["git_dirty"] = True
                run_s2.append_row(f, r); written += 1
                if mode == "hang" and written >= 1:
                    time.sleep(100000)
                if mode == "die" and written >= 1:
                    os._exit(3)
'''

CALLS = """# two calls
--tag callA --out {out} --configs 1x3 --methods MIP,FlowMatching --n_demos 4,8 --seeds 1 --train_base 170000 --eval_base 170500 --rho_train 0.017 --rho_eval 0.017 --bar_half 0.16
--tag callB --out {out} --configs 2x3 --methods MIP --n_demos 4 --seeds 2 --train_base 170000 --eval_base 170500 --rho_train 0.017 --rho_eval 0.017 --bar_half 0.16 --arm_perm reverse --train_seed_offset 5
"""
EXPECT = {"callA": 4, "callB": 2}


def _git(cwd, *a):
    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def sb(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    for n in ("narm_job.sh", "narm_job_check.py", "run_s2.py"):
        shutil.copy(ROOT / "scripts" / n, repo / "scripts" / n)
    shutil.copytree(ROOT / "dpm", repo / "dpm", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "scripts" / "fake_runner.py").write_text(FAKE)
    (repo / ".gitignore").write_text("__pycache__/\n*.pyc\n.scratch/\nresults/\n")
    out = repo / "results" / "narm" / "p1"
    calls = repo / "calls.txt"                                    # outside the pathspec dirs, so it never makes the tree dirty
    calls.write_text(CALLS.format(out=out))
    _git(repo, "init", "-q"); _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "pinned")
    for t in ("narm-prerun", "narm-prerun2", "narm-frozen", "narm-frozen2"):
        _git(repo, "tag", t)
    import torch
    env = dict(os.environ, PY=sys.executable, APY=sys.executable, RUNNER=str(repo / "scripts/fake_runner.py"), NARM_TORCH_VERSION=torch.__version__,
               NARM_POLL="1", NARM_MIN_AVAIL_GB="1", NARM_LOGDIR=str(tmp_path / "logs"), OMP_NUM_THREADS="1", PYTHONPATH="")
    return dict(repo=repo, out=out, calls=calls, env=env, logs=tmp_path / "logs", tag="narm-prerun", tmp=tmp_path)


def job(sb, *args, est="1", env=None, wait=True, tag=None):
    cmd = ["bash", str(sb["repo"] / "scripts/narm_job.sh"), str(sb["calls"]), est, "--git-tag", tag or sb["tag"], *args]
    e = dict(sb["env"], **(env or {}))
    if not wait:
        return subprocess.Popen(cmd, env=e, cwd=sb["repo"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    return subprocess.run(cmd, env=e, cwd=sb["repo"], capture_output=True, text=True, timeout=300)


def rows(sb, tag):
    f = sb["out"] / f"{tag}.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def procs(sb):
    r = subprocess.run(["pgrep", "-f", str(sb["tmp"])], capture_output=True, text=True)
    mine = {os.getpid(), os.getppid()}
    return [int(p) for p in r.stdout.split() if int(p) not in mine]


def no_leftovers(sb, wait=5):
    t = time.time()
    while procs(sb) and time.time() - t < wait:
        time.sleep(0.3)
    return procs(sb) == []


def logtext(sb):
    return "\n".join(p.read_text() for p in sb["logs"].glob("*.log"))


def test_dry_run_prints_commands_and_expected_rows_and_runs_nothing(sb):
    r = job(sb, "--dry-run", env={"NARM_MIN_AVAIL_GB": "99999"})          # memory is not enforced either in a dry run
    assert r.returncode == 0, r.stdout + r.stderr
    assert "expected_rows=4" in r.stdout and "expected_rows=2" in r.stdout
    assert "fake_runner.py --tag callA" in r.stdout and "--arm_perm reverse --train_seed_offset 5" in r.stdout
    assert "watchdog=600s" in r.stdout                                    # max(3 x 1, 600)
    assert not sb["out"].exists() and no_leftovers(sb)
    assert SECRET not in r.stdout
    # dirty tree: printed as FAIL, not enforced in a dry run
    (sb["repo"] / "scripts" / "x.py").write_text("x=1\n")
    r = job(sb, "--dry-run")
    assert r.returncode == 0 and "preflight FAIL: runner tree clean" in r.stdout


def test_full_run_checks_rows_logs_vram_and_rss_and_resubmit_skips(sb):
    r = job(sb)
    assert r.returncode == 0, r.stdout + r.stderr
    for tag, n in EXPECT.items():
        assert len(rows(sb, tag)) == n
    assert "check ok callA" in r.stdout and "check ok callB" in r.stdout
    assert "gpu_mem_peak=" in r.stdout and "gpu memory.used peak" in r.stdout
    import re
    assert re.search(r"max_rss_kB=\d+", r.stdout)                         # /usr/bin/time -v worked
    assert SECRET not in r.stdout + r.stderr + logtext(sb)               # no result value anywhere in what the job printed / logged
    assert rows(sb, "callB")[0]["arm_perm"] == "reverse" and rows(sb, "callB")[0]["train_seed_offset"] == 5
    before = {t: (sb["out"] / f"{t}.jsonl").read_text() for t in EXPECT}
    r2 = job(sb)                                                          # re-submit: both calls complete -> skipped (row check still runs)
    assert r2.returncode == 0 and r2.stdout.count("skip call") == 2 and "check ok callA" in r2.stdout
    assert {t: (sb["out"] / f"{t}.jsonl").read_text() for t in EXPECT} == before
    assert no_leftovers(sb)


def test_term_leaves_no_process_and_resubmit_adds_no_duplicate_rows(sb):
    p = job(sb, wait=False, env={"FAKE_DELAY": "1.5"})
    t = time.time()
    while len(rows(sb, "callA")) < 1 and time.time() - t < 120:
        time.sleep(0.3)
    assert len(rows(sb, "callA")) >= 1 and p.poll() is None
    assert procs(sb)                                                       # runner, time, grandchild are alive now
    os.kill(p.pid, signal.SIGTERM)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 143, out
    assert "TERM/INT" in out and no_leftovers(sb)                          # runner + its grandchild are gone
    part = len(rows(sb, "callA")) + len(rows(sb, "callB"))
    assert 1 <= part < sum(EXPECT.values())
    r = job(sb, env={"FAKE_DELAY": "0.2"})                                 # resume
    assert r.returncode == 0, r.stdout
    for tag, n in EXPECT.items():
        rs = rows(sb, tag)
        keys = [(x["method"], x["n_arms"], x["n_links"], x["n_demos"], x["seed_idx"]) for x in rs]
        assert len(rs) == n and len(set(keys)) == n                        # no duplicate row, nothing missing
    assert no_leftovers(sb)


def test_watchdog_stops_a_hung_runner_without_leaving_processes(sb):
    t = time.time()
    r = job(sb, env={"FAKE_MODE": "hang", "NARM_WD_MIN": "10", "NARM_WD_FACTOR": "1"})      # est 1 s -> watchdog 10 s
    assert r.returncode == 44, r.stdout
    assert "ABORT watchdog callA" in r.stdout and no_leftovers(sb)
    assert time.time() - t < 120 and len(rows(sb, "callA")) == 1


def test_memory_gate_exits_75_and_preflight_failures_exit_2(sb):
    assert job(sb, env={"NARM_MIN_AVAIL_GB": "99999", "NARM_MEM_WAIT_MIN": "0"}).returncode == 75
    assert not sb["out"].exists()
    assert job(sb, tag="no-such-tag").returncode == 2
    assert job(sb, env={"NARM_TORCH_VERSION": "0.0.0+none"}).returncode == 2
    (sb["repo"] / "scripts" / "new_uncommitted.py").write_text("x=1\n")    # untracked file in a code path = dirty tree
    r = job(sb)
    assert r.returncode == 2 and "runner tree clean" in r.stdout
    (sb["repo"] / "scripts" / "new_uncommitted.py").unlink()
    (sb["repo"] / "scripts" / "narm_job_check.py").write_text((sb["repo"] / "scripts" / "narm_job_check.py").read_text() + "\n# edit\n")
    assert job(sb).returncode == 2                                         # modified tracked file: also dirty
    _git(sb["repo"], "checkout", "scripts/narm_job_check.py")
    _git(sb["repo"], "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "moves HEAD past the tag")
    r = job(sb)
    assert r.returncode == 2 and "HEAD" in r.stdout and not sb["out"].exists()


@pytest.mark.parametrize("mode,rc", [("dirty", 41), ("badrho", 41), ("badsigma", 41), ("die", 77)])
def test_row_check_and_runner_death(sb, mode, rc):
    r = job(sb, env={"FAKE_MODE": mode})
    assert r.returncode == rc, r.stdout
    if mode == "dirty":
        assert "git_dirty is not False" in r.stdout
    if mode == "badrho":
        assert "rho_train" in r.stdout
    if mode == "badsigma":
        assert "sigma_train != s3.1 table" in r.stdout
    assert SECRET not in r.stdout and no_leftovers(sb)


def test_check_helper_rejects_wrong_row_count_duplicates_and_foreign_argv(sb):
    assert job(sb).returncode == 0
    f = sb["out"] / "callB.jsonl"
    good = f.read_text()
    f.write_text(good + good.splitlines()[0] + "\n")                        # one duplicated row -> too many rows + duplicate
    r = job(sb)
    assert r.returncode == 41 and "rows 3 != expected 2" in r.stdout and "duplicated" in r.stdout
    f.write_text(good.splitlines()[0] + "\n")                               # a missing row: the call is re-run (not skipped); fake runner completes it
    assert job(sb).returncode == 0 and len(rows(sb, "callB")) == 2
    ra = [json.loads(l) for l in (sb["out"] / "callA.jsonl").read_text().splitlines()]
    ra[0]["argv"] = ra[0]["argv"][:-1]                                      # argv in the row differs from the call list line
    (sb["out"] / "callA.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ra))
    r = job(sb)
    assert r.returncode == 41 and "argv" in r.stdout


def test_resources_json_written_and_read_by_gates_k5(sb):
    assert job(sb).returncode == 0
    f = sb["logs"] / "resources_calls.json"
    d = json.loads(f.read_text())
    assert set(d) == {"rss_gb", "vram_gb"}
    assert isinstance(d["rss_gb"], float) and d["rss_gb"] > 0                # /usr/bin/time -v worked
    assert d["vram_gb"] is None or isinstance(d["vram_gb"], float)
    sys.path.insert(0, str(ROOT / "scripts"))
    import narm_gates
    rows_c0 = [dict(secs=1.0, secs_demo=0.0, n_arms=n) for n in (1, 2, 4, 8)]
    res = narm_gates.k5(rows_c0, d)
    assert "未量測" not in res["num"].split("RSS")[1].split("VRAM")[0]       # RSS was read from the json
    if d["vram_gb"] is None:
        assert "VRAM 未量測" in res["num"]
    f.write_text(json.dumps({"rss_gb": 99.0, "vram_gb": None}))               # a resumed job keeps the earlier larger peak
    assert job(sb).returncode == 0
    assert json.loads(f.read_text())["rss_gb"] == 99.0


def _set_out(sb, sub):
    sb["calls"].write_text(CALLS.format(out=sb["repo"] / "results" / "narm" / sub))


@pytest.mark.parametrize("sub,tag,rc", [("p1", "narm-frozen", 2), ("tune_a", "narm-frozen", 2), ("main", "narm-prerun", 2), ("c1_x", "narm-prerun", 2), ("s2", "narm-prerun", 2),
                                        ("other", "narm-prerun", 2), ("other", "narm-frozen", 2), ("p1", "narm-prerun", 0), ("main", "narm-frozen", 0), ("s1", "narm-frozen", 0),
                                        ("p1", "narm-prerun2", 0), ("tune_a", "narm-prerun2", 0), ("main", "narm-frozen2", 0), ("c1_x", "narm-frozen2", 0),
                                        ("p1", "narm-frozen2", 2), ("main", "narm-prerun2", 2), ("s2", "narm-prerun2", 2)])
def test_tag_must_match_out_dir(sb, sub, tag, rc):
    _set_out(sb, sub)
    r = job(sb, tag=tag)
    assert r.returncode == rc, r.stdout
    if rc:
        assert "needs --git-tag" in r.stdout or "other out is refused" in r.stdout
        assert not (sb["repo"] / "results").exists()
