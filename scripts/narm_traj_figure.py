"""narm post hoc description 2, item X3: schematic end-effector trajectories of one FM and one MIP (docs/narm/posthoc_addendum_2.md).

ILLUSTRATION ONLY.  One cell fixed in advance, not chosen from any result: independent demos (C0), N = 4 arms, k = 4 links (D = 16), n = 800 demos,
seed_idx 0, main-sweep settings (FM: zscore, width 1024, 48,000 steps; MIP: minmax, width 512, 24,000 steps; rho0 = 0.017; E = 300 evaluation episodes).
One seed, no statistics.  The first K = 4 episodes of the evaluation task set are drawn (no selection).

How the cell is reproduced (nothing is re-implemented): the call line of the main sweep that contains the cell (docs/narm/calls/main_*.txt, the one with
coupling C0, config 4x4 and seed_idx 0 in its range) is parsed with the runner's own parser; the pinned worktree .claude/worktrees/narm-run (tag
narm-frozen, 5b1642d, never modified) is put first on sys.path, so `dpm` and `scripts/run_s2.py` are the runner's; `run_s2.compute_group` trains and
evaluates exactly as in the sweep (seeds train_base + s, eval_base + s, demo seed + 100000), only with --extra_eval and --mmd removed (they come after the
main evaluation and cannot change it) and with `narm.rollout_narm` wrapped so that it is called with record_traj=True (the recording only writes an array).
Same-cell check, written to the json: the settings and the integer / hash fields (seed, eval_seed, demo_seed, act_norm, width, steps, lr, sigma, n_chunks,
n_params, demo_sha, expert_success ...) must equal the main-sweep row of the same cell and method, and the recomputed norm_success must equal the main-sweep
value (|diff| <= 1e-12); s_arm and final_loss differences are recorded as information.  If the check fails the arrays and the json are still saved but no
figure is drawn (unless --force-fig) and the exit code is 3.

  python scripts/narm_traj_figure.py --dry-run          prints the configuration, the check targets, the time / memory estimate; trains nothing, needs no GPU
  gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 .venv-gpu/bin/python scripts/narm_traj_figure.py --min-avail-gb 7
  python scripts/narm_traj_figure.py --from-npz results/narm/posthoc2/traj/traj_data.npz     redraws the figure from saved arrays (no runner)

Outputs: <out-dir>/traj_data.npz (arrays of all 300 episodes, both methods; *.npz is git-ignored), <out-dir>/traj_record.json (settings, check, timing,
provenance of this script and of the runner), the PDF (default paper/narm_workshop/figs/narm_trajectories.pdf).
Exit codes: 0 ok | 2 preflight / usage | 3 same-cell check failed | 75 memory wait expired.
"""
import argparse, hashlib, importlib.util, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKTREE = ROOT / ".claude" / "worktrees" / "narm-run"
RUNNER_SHA = "5b1642d"
TORCH_REQ = "2.14.1+cu130"
CELL = dict(n_arms=4, n_links=4, n_demos=800, seed_idx=0, coupling="C0")
METHODS3 = ("FlowMatching", "MIP")
SHORT = {"FlowMatching": "FM", "MIP": "MIP"}
K_EPISODES = 4
CALLS_GLOB = "docs/narm/calls/main_*.txt"
OUT_DIR = ROOT / "results" / "narm" / "posthoc2" / "traj"
PDF_DEFAULT = ROOT / "paper" / "narm_workshop" / "figs" / "narm_trajectories.pdf"
TAG = "traj_N4_k4_n800_s0"
BAR_X, BAR_THICK, BAR_HALF = 0.80, 0.01, 0.16                  # dpm/arm.py BAR_X, BAR_THICK; bar_half 0.16 from the main-sweep call line (arm_eval.set_config)
# fields compared with the main-sweep row.  SETTING: inputs / hashes (must be equal); OUTCOME: results (norm_success must be equal, the others are information)
SETTING_FIELDS = ("method", "n_arms", "n_links", "n_demos", "seed_idx", "coupling", "seed", "eval_seed", "demo_seed", "act_norm", "width", "steps", "lr",
                  "sample_steps", "sigma_train", "sigma_eval", "rho_train", "rho_eval", "bar_half", "T", "eval_eps", "probe_n", "device", "train_seed_offset",
                  "arm_perm", "git_sha", "torch_version")
DERIVED_FIELDS = SETTING_FIELDS[:-2]                            # what a dry run can derive from the call line alone (no git sha / torch version of the row)
HASH_FIELDS = ("n_chunks", "n_params", "demo_sha", "expert_success")
OUTCOME_FIELDS = ("norm_success", "s_arm", "final_loss")
TIME_FIELDS = ("secs_demo", "secs_train", "secs_eval", "secs_probe", "secs_probe16", "secs")
NORM_TOL = 1e-12
MEM_EST_GB = 3.5                 # one process; see estimate() for the basis
MIN_AVAIL_GB = math.ceil(MEM_EST_GB + 3)                        # rule: start when available >= measured use + 3 GB
VRAM_EST_GB = 2.0
OVERHEAD_SECS = 60               # imports, CUDA init, eval-task generation with the expert (not in the row's secs_* fields), process start


# ---------------------------------------------------------------- the call line of the main sweep
def find_call_line(root=ROOT):
    """(file, tokens, kv) of the single main-sweep call line that contains CELL."""
    hits = []
    for f in sorted(Path(root).glob(CALLS_GLOB)):
        for ln in f.read_text().splitlines():
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            tok = ln.split()
            kv = {tok[i]: tok[i + 1] for i in range(len(tok) - 1) if tok[i].startswith("--")}
            cfgs = {tuple(int(x) for x in s.split("x")) for s in kv.get("--configs", "").split(",") if s}
            s0 = int(kv.get("--seed_start", 0))
            ok = (kv.get("--coupling") == CELL["coupling"] and (CELL["n_arms"], CELL["n_links"]) in cfgs
                  and s0 <= CELL["seed_idx"] < s0 + int(kv.get("--seeds", 0)) and str(CELL["n_demos"]) in kv.get("--n_demos", "").split(","))
            if ok:
                hits.append((f, tok, kv))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one main-sweep call line holding the cell, found {len(hits)}")
    return hits[0]


# ---------------------------------------------------------------- the runner (pinned worktree)
def load_runner(worktree=WORKTREE):
    """put the pinned worktree first on sys.path and import its `dpm` and scripts/run_s2.py.  Refuses any other `dpm`."""
    wt = str(Path(worktree).resolve())
    if not Path(wt).is_dir():
        raise SystemExit(f"pinned worktree missing: {worktree}")
    sys.dont_write_bytecode = True                              # not a single file is written into the pinned worktree
    sys.path.insert(0, wt)
    import dpm
    if not str(Path(dpm.__file__).resolve()).startswith(wt):
        raise SystemExit(f"`dpm` was imported from {dpm.__file__}, not from the pinned worktree")
    spec = importlib.util.spec_from_file_location("run_s2", Path(wt) / "scripts" / "run_s2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_opts(rs, tokens, out_dir=OUT_DIR):
    """the runner's own options of the call line, with only the cell and the outputs changed."""
    o = vars(rs.parse(list(tokens)))
    o.update(configs=f"{CELL['n_arms']}x{CELL['n_links']}", n_demos=str(CELL["n_demos"]), seeds=1, seed_start=CELL["seed_idx"], extra_eval="", mmd=False,
             workers=1, out=str(out_dir), tag=TAG)
    return o


def derived_settings(rs, o, method):
    """what the runner will record for this cell and method (the DERIVED_FIELDS of the row), derived from the options alone."""
    N, nl, s = CELL["n_arms"], CELL["n_links"], CELL["seed_idx"]
    seed, eseed = o["train_base"] + s, o["eval_base"] + s
    cfg = rs.method_cfgs(o, o["methods"].split(","))[method]
    sig_tr, sig_ev = rs.sigmas(o, nl)
    return dict(method=method, n_arms=N, n_links=nl, n_demos=CELL["n_demos"], seed_idx=s, coupling=o["coupling"], seed=seed, eval_seed=eseed,
                demo_seed=seed + rs.DEMO_OFFSET, act_norm=cfg["act_norm"], width=cfg["width"], steps=cfg["steps"], lr=cfg["lr"], sample_steps=cfg["sample_steps"],
                sigma_train=sig_tr, sigma_eval=sig_ev, rho_train=o["rho_train"], rho_eval=o["rho_eval"], bar_half=o["bar_half"], T=o["T"],
                eval_eps=o["eval_eps"], probe_n=o["probe_n"], device=o["device"], train_seed_offset=int(o.get("train_seed_offset", 0)),
                arm_perm=o.get("arm_perm", "none"))


def main_rows(root, tag, fields):
    """{method: {field: value}} of the main-sweep rows of CELL, restricted to `fields` (the caller says which; a dry run never asks for outcome fields)."""
    f = Path(root) / "results" / "narm" / "main" / f"{tag}.jsonl"
    out = {}
    if not f.is_file():
        return out
    for ln in f.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if all(r.get(k) == v for k, v in CELL.items() if k != "coupling") and r.get("coupling") == CELL["coupling"]:
            out[r["method"]] = {k: r.get(k) for k in fields}
    return out


def close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(float(a) - float(b)) <= 1e-12
    return a == b


def compare_settings(mine, main_row, fields):
    """{field: bool} for the given fields (mine = derived settings or the recomputed row, main_row = the main-sweep row)."""
    return {k: bool(close(mine.get(k), main_row.get(k))) for k in fields}


# ---------------------------------------------------------------- estimate / memory
def estimate(rows):
    """seconds and memory for one run, from the timing fields of the main-sweep rows of the same cell (no outcome field is read)."""
    per = {m: {k: float(r[k]) for k in TIME_FIELDS if r.get(k) is not None} for m, r in rows.items()}
    secs = sum(per[m].get("secs_train", 0) + per[m].get("secs_eval", 0) + per[m].get("secs_probe", 0) + per[m].get("secs_probe16", 0) for m in per)
    demo = max((per[m].get("secs_demo", 0) for m in per), default=0.0)
    total = secs + demo + OVERHEAD_SECS
    return dict(per_method=per, secs_expected=total, secs_upper=2 * total, overhead_secs=OVERHEAD_SECS, ram_gb=MEM_EST_GB, min_avail_gb=MIN_AVAIL_GB,
                vram_gb=VRAM_EST_GB,
                basis=("RAM: the 2-worker capmatch jobs c1_D16 / c1_D32 (width 1024, n up to 3200) peaked at 4,990 / 6,439 MiB anonymous memory "
                       "(.scratch/capmatch_chain/chain.log, #504 / #505); one process with one cell is estimated at half plus the CUDA context = 3.5 GB; "
                       "the threshold is that + 3 GB = 7 GB; replace it by the measured peak after the first run (systemd scope MemoryPeak). "
                       "VRAM: the main-sweep jobs stayed <= 4 GB for two workers; one process <= 2 GB."))


def mem_available_gb():
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / 1024 / 1024
    return 0.0


def wait_for_memory(min_gb, wait_min=30, poll=10, reader=mem_available_gb, sleep=time.sleep):
    """True once available RAM >= min_gb; False when wait_min minutes passed."""
    t0 = time.time()
    while reader() < min_gb:
        if time.time() - t0 > wait_min * 60:
            return False
        sleep(poll)
    return True


# ---------------------------------------------------------------- provenance of this script (the main tree)
def git(*args, cwd=ROOT):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())
    return r.stdout


def prov(cwd=ROOT):
    sha = git("rev-parse", "HEAD", cwd=cwd).strip()
    dirty = bool(git("status", "--porcelain", "--untracked-files=normal", "--", "dpm", "scripts", "tests", "data", "pyproject.toml", cwd=cwd).strip())
    return dict(git_sha=sha, git_dirty=dirty, argv=list(sys.argv))


# ---------------------------------------------------------------- figure
ARM_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")


def episode_paths(a, e):
    """per arm i: (xy path up to and including the event step or to the end, event code 0/1/2) for episode e of an arrays dict."""
    out = []
    for i in range(a["traj"].shape[1]):
        ev, te = int(a["event"][e, i]), int(a["t_event"][e, i])
        end = te + 2 if ev > 0 else a["traj"].shape[2]
        out.append((a["traj"][e, i, :end], ev))
    return out


def plot_trajectories(arrays, pdf, K=K_EPISODES, title=None, timeout_label="neither by T"):
    """arrays {'FM': dict, 'MIP': dict} (traj [E,N,T+1,2], event, t_event, start_xy, goal) -> PDF with 2 rows (method) x K columns (episodes 0..K-1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 7})
    names = [n for n in ("FM", "MIP") if n in arrays]
    allxy = np.concatenate([xy for n in names for e in range(K) for xy, _ in episode_paths(arrays[n], e)] +
                           [arrays[n]["goal"][:K].reshape(-1, 2) for n in names])
    x0, x1 = min(0.60, allxy[:, 0].min() - 0.02), max(1.0, allxy[:, 0].max() + 0.02)
    y0, y1 = min(-0.40, allxy[:, 1].min() - 0.02), max(0.40, allxy[:, 1].max() + 0.02)
    fig, axes = plt.subplots(len(names), K, figsize=(1.55 * K + 0.4, 2.9 * len(names) / 1.6 + 0.5), squeeze=False)
    for r, name in enumerate(names):
        a = arrays[name]
        for e in range(K):
            ax = axes[r][e]
            ax.add_patch(Rectangle((BAR_X - BAR_THICK, -BAR_HALF), 2 * BAR_THICK, 2 * BAR_HALF, color="#B22222", alpha=0.85, lw=0, zorder=2))
            nsucc = 0
            for i, (xy, ev) in enumerate(episode_paths(a, e)):
                col = ARM_COLORS[i % len(ARM_COLORS)]
                ax.plot(xy[:, 0], xy[:, 1], color=col, lw=0.9, zorder=3)
                ax.plot(*a["start_xy"][e, i], marker="o", ms=2.5, mfc="white", mec=col, mew=0.7, zorder=4)
                ax.plot(*a["goal"][e, i], marker="*", ms=5, color=col, mec="k", mew=0.3, zorder=4)
                if ev == 1:
                    nsucc += 1
                    ax.plot(*xy[-1], marker="o", ms=3, color=col, zorder=5)
                elif ev == 2:
                    ax.plot(*xy[-1], marker="x", ms=4, color="k", mew=1.0, zorder=5)
                else:
                    ax.plot(*xy[-1], marker="s", ms=3, mfc="none", mec=col, mew=0.8, zorder=5)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_title(f"episode {e}: {nsucc}/{a['traj'].shape[1]} arms reach the goal", fontsize=6)
            ax.tick_params(labelsize=5)
            if e == 0:
                ax.set_ylabel(f"{name}\ny")
            if r == len(names) - 1:
                ax.set_xlabel("x")
    handles = [Line2D([], [], color=ARM_COLORS[i], lw=1.0, label=f"arm {i + 1}") for i in range(arrays[names[0]]["traj"].shape[1])]
    handles += [Line2D([], [], marker="o", ls="", mfc="white", mec="k", ms=3, label="start"), Line2D([], [], marker="*", ls="", color="0.6", mec="k", ms=5, label="goal"),
                Line2D([], [], marker="o", ls="", color="0.4", ms=3, label="reached goal"), Line2D([], [], marker="x", ls="", color="k", ms=4, label="touched bar"),
                Line2D([], [], marker="s", ls="", mfc="none", mec="0.4", ms=3, label=timeout_label), Line2D([], [], marker="s", ls="", color="#B22222", ms=4, label="bar")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6, frameon=False)
    if title:
        fig.suptitle(title, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97 if title else 1))
    Path(pdf).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf)
    plt.close(fig)


def arrays_from_npz(path):
    z = np.load(path)
    out = {}
    for name in ("FM", "MIP"):
        if f"{name}_traj" in z.files:
            out[name] = {k: z[f"{name}_{k}"] for k in ("traj", "event", "t_event", "side", "cross_y", "start_xy", "goal")}
    return out


# ---------------------------------------------------------------- dry run
def dry_run(root=ROOT, out=print):
    f, tokens, kv = find_call_line(root)
    rs = load_runner(Path(root) / ".claude" / "worktrees" / "narm-run")
    o = make_opts(rs, tokens)
    tag = kv["--tag"]
    rows = main_rows(root, tag, DERIVED_FIELDS + TIME_FIELDS)
    out("DRY RUN: nothing is trained, no GPU is touched, no result field of the main sweep is read")
    out(f"cell: independent demos (C0), N={CELL['n_arms']} arms, k={CELL['n_links']} links (D={CELL['n_arms'] * CELL['n_links']}), n={CELL['n_demos']}, seed_idx={CELL['seed_idx']}; "
        f"first K={K_EPISODES} evaluation episodes drawn (no selection)")
    out(f"source call line: {Path(f).relative_to(root)} (tag {tag}, results/narm/main/{tag}.jsonl); runner: pinned worktree .claude/worktrees/narm-run (compute_group of scripts/run_s2.py)")
    out("changes against the call line: configs 4x4, n_demos 800, seeds 1, seed_start 0, extra_eval '', mmd off, workers 1, out/tag; everything else as parsed from the line")
    ok_all = True
    for m in METHODS3:
        d = derived_settings(rs, o, m)
        out(f"[{m}] derived: " + ", ".join(f"{k}={d[k]}" for k in ("seed", "eval_seed", "demo_seed", "act_norm", "width", "steps", "lr", "sample_steps", "sigma_train", "sigma_eval", "bar_half", "T", "eval_eps", "probe_n", "device")))
        if m in rows:
            cmp = compare_settings(d, rows[m], DERIVED_FIELDS)
            bad = [k for k, v in cmp.items() if not v]
            ok_all &= not bad
            out(f"[{m}] same cell / same settings as the main-sweep row: {'all %d fields equal' % len(cmp) if not bad else 'DIFFERENT: ' + ', '.join(bad)}")
        else:
            ok_all = False
            out(f"[{m}] no main-sweep row found in results/narm/main/{tag}.jsonl")
    out("run-time check against the main-sweep row (norm_success of the same cell and method must be equal, |diff| <= 1e-12; demo_sha, expert_success, n_chunks, n_params equal; "
        "s_arm and final_loss recorded as information)")
    est = estimate(rows)
    for m in METHODS3:
        t = est["per_method"].get(m, {})
        out(f"[{m}] main-sweep timing (s): " + ", ".join(f"{k}={t[k]:.1f}" for k in TIME_FIELDS if k in t))
    out(f"estimate: GPU time about {est['secs_expected'] / 60:.1f} min (upper {est['secs_upper'] / 60:.1f} min), VRAM <= {est['vram_gb']:.0f} GB, "
        f"RAM about {est['ram_gb']:.1f} GB; start threshold MemAvailable >= {est['min_avail_gb']} GB (= use + 3 GB). basis: {est['basis']}")
    out("command: gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 .venv-gpu/bin/python scripts/narm_traj_figure.py --min-avail-gb 7")
    return 0 if ok_all else 2


# ---------------------------------------------------------------- real run
def preflight(worktree=WORKTREE, allow_dirty=False):
    P = []
    try:
        sha = git("rev-parse", "HEAD", cwd=worktree).strip()
        if not sha.startswith(RUNNER_SHA):
            P.append(f"the pinned worktree is at {sha[:7]}, not {RUNNER_SHA}")
        if git("status", "--porcelain", "--", "dpm", "scripts", "tests", "data", "pyproject.toml", cwd=worktree).strip():
            P.append("the pinned worktree has uncommitted changes in code paths")
    except Exception as e:                                      # noqa: BLE001
        P.append(f"cannot read the pinned worktree: {e}")
    try:
        mine = prov()
        if mine["git_dirty"] and not allow_dirty:
            P.append("this tree has uncommitted changes in code paths (commit the script first, or pass --allow-dirty; recorded in the json)")
    except Exception as e:                                      # noqa: BLE001
        P.append(f"cannot read this tree's git state: {e}")
    return P


def run(args):
    f, tokens, kv = find_call_line(ROOT)
    tag = kv["--tag"]
    out_dir = Path(args.out_dir)
    P = preflight(allow_dirty=args.allow_dirty)
    if P:
        print("preflight failed: " + "; ".join(P))
        return 2
    if args.min_avail_gb and not wait_for_memory(args.min_avail_gb, args.mem_wait_min):
        print(f"memory: MemAvailable stayed below {args.min_avail_gb} GB for {args.mem_wait_min} min")
        return 75
    rs = load_runner(WORKTREE)
    rs.init_worker("cuda")                                      # as the sweep's worker processes do: 1 thread, CUDA made visible
    import torch
    from dpm import arm, narm, provenance as runner_prov
    if torch.__version__ != TORCH_REQ or not torch.cuda.is_available():
        print(f"torch {torch.__version__} / cuda {torch.cuda.is_available()}: need {TORCH_REQ} with CUDA")
        return 2
    o = make_opts(rs, tokens, out_dir)
    o["prov"] = runner_prov.capture()
    ref = main_rows(ROOT, tag, SETTING_FIELDS + HASH_FIELDS + OUTCOME_FIELDS)
    if set(ref) != set(METHODS3):
        print(f"the main-sweep rows of the cell are missing for {set(METHODS3) - set(ref)}")
        return 2
    calls = []
    orig = narm.rollout_narm

    def wrapped(policy, n_arms, k, goals, T=None, q0s=None, record_traj=False):
        res = orig(policy, n_arms, k, goals, T=T, q0s=q0s, record_traj=True)      # recording only writes an array
        calls.append(res)
        return res

    narm.rollout_narm = wrapped
    arrays, record_rows, t0 = {}, {}, time.time()
    try:
        for i, (row, line) in enumerate(rs.compute_group((o, CELL["n_arms"], CELL["n_links"], CELL["n_demos"], CELL["seed_idx"], list(METHODS3)))):
            m = row["method"]
            res = calls[i]                                       # extra_eval is empty, so exactly one evaluation per method, in order
            a = res["arms"]
            arrays[SHORT[m]] = dict(traj=res["traj"], event=a["event"], t_event=a["t_event"], side=a["side"], cross_y=a["cross_y"], start_xy=a["start_xy"], goal=a["goal"])
            record_rows[m] = {k: row.get(k) for k in SETTING_FIELDS + HASH_FIELDS + OUTCOME_FIELDS + TIME_FIELDS}
            print(f"{m}: trained and evaluated in {row['secs']:.0f} s", flush=True)
    finally:
        narm.rollout_narm = orig
    if len(calls) != len(METHODS3):
        print(f"expected one evaluation per method, saw {len(calls)}")
        return 2
    consts_ok = bool(arm.BAR_X == BAR_X and arm.BAR_THICK == BAR_THICK and arm.BAR_HALF == BAR_HALF)
    checks, passed = {}, consts_ok
    for m in METHODS3:
        s_ok = compare_settings(record_rows[m], ref[m], SETTING_FIELDS + ("n_chunks", "n_params", "demo_sha", "expert_success"))
        d_norm = abs(float(record_rows[m]["norm_success"]) - float(ref[m]["norm_success"]))
        checks[m] = dict(settings_equal=s_ok, settings_all_equal=all(s_ok.values()), norm_success_mine=record_rows[m]["norm_success"], norm_success_main=ref[m]["norm_success"],
                         norm_success_abs_diff=d_norm, norm_success_equal=bool(d_norm <= NORM_TOL),
                         info=dict(s_arm_abs_diff=abs(float(record_rows[m]["s_arm"]) - float(ref[m]["s_arm"])),
                                   final_loss_abs_diff=abs(float(record_rows[m]["final_loss"]) - float(ref[m]["final_loss"]))))
        passed &= checks[m]["settings_all_equal"] and checks[m]["norm_success_equal"]
    out_dir.mkdir(parents=True, exist_ok=True)
    npz, js = out_dir / "traj_data.npz", out_dir / "traj_record.json"
    np.savez_compressed(npz, **{f"{n}_{k}": v for n, a in arrays.items() for k, v in a.items()})
    rec = dict(status="post hoc illustration; one seed; no statistics", cell=CELL, k_episodes=args.k_episodes, methods=list(METHODS3), call_file=str(Path(f).relative_to(ROOT)),
               call_tag=tag, runner=dict(worktree=".claude/worktrees/narm-run", sha=o["prov"]["git_sha"], dirty=o["prov"]["git_dirty"]), same_cell_check_passed=bool(passed),
               bar_constants_equal_runner=consts_ok, checks=checks, rows={m: {k: v for k, v in r.items() if k in TIME_FIELDS} for m, r in record_rows.items()},
               wall_secs=time.time() - t0, device=torch.cuda.get_device_name(0), torch_version=torch.__version__, provenance=prov(), npz=str(npz),
               npz_sha256=hashlib.sha256(npz.read_bytes()).hexdigest(),
               main_rows_file=dict(path=f"results/narm/main/{tag}.jsonl", sha256=hashlib.sha256((ROOT / "results" / "narm" / "main" / f"{tag}.jsonl").read_bytes()).hexdigest()))
    js.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(f"wrote {npz} and {js}; same-cell check {'PASSED' if passed else 'FAILED'}")
    if passed or args.force_fig:
        plot_trajectories(arrays, args.pdf, args.k_episodes)
        print(f"wrote {args.pdf}")
    return 0 if passed else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-npz", default=None, help="redraw the figure from saved arrays; trains nothing")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--pdf", default=str(PDF_DEFAULT))
    ap.add_argument("--k-episodes", type=int, default=K_EPISODES)
    ap.add_argument("--min-avail-gb", type=float, default=0.0, help="wait (<= --mem-wait-min) until MemAvailable >= this before starting")
    ap.add_argument("--mem-wait-min", type=float, default=30.0)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--timeout-label", default="neither by T", help="legend text for arms that neither reach the goal nor touch the bar (redraw only)")
    ap.add_argument("--force-fig", action="store_true", help="draw the figure even when the same-cell check failed")
    a = ap.parse_args(argv)
    if a.dry_run:
        return dry_run()
    if a.from_npz:
        plot_trajectories(arrays_from_npz(a.from_npz), a.pdf, a.k_episodes, timeout_label=a.timeout_label)
        print(f"wrote {a.pdf}")
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
