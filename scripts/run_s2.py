"""Second-testbed runner (N planar arms; spec .scratch/PLAN_narm_v2.md). Adapted from scripts/run_s1.py (not modified).
One cell = (method, n_arms, n_links, n_demos, seed_idx). A GROUP = (n_arms, n_links, n_demos, seed_idx): one demo set is
generated and ALL methods of the call are trained / evaluated on it (S4 option a); each method has its own act_norm / width /
steps / lr / sample_steps (--method_cfg), the globals are only the defaults.

Pipeline per cell: demos (seed = train seed + 100000, arm i >= 1 uses +1,000,000 i) -> train -> closed-loop eval with latched
termination (E episodes, eval seed = eval_base + s) -> open-loop probe -> optional MMD / extra evals.
Row = the run_s1 row keys (so N = 1 rows can be compared to run_s1 rows key by key) + n_arms / coupling / sigma / metrics.
Appends one JSON line per finished cell to <out>/<tag>.jsonl; finished cells are skipped (resumable).
"""
import argparse, fcntl, json, multiprocessing as mp, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import memtrim, provenance

DEMO_OFFSET = 100000
METHOD_KEYS = ("act_norm", "width", "steps", "lr", "sample_steps")
_expert_cache = {}
_probe16_cache = {}


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/narm")
    ap.add_argument("--configs", default=None,
                    help="explicit (N,k) pairs 'NxK,NxK' e.g. 1x8,2x4,4x2 (preferred for the grid); exclusive with --n_arms/--links")
    ap.add_argument("--n_arms", default="1", help="comma list of N (cartesian product with --links)")
    ap.add_argument("--links", default="8", help="comma list of k (links per arm)")
    ap.add_argument("--coupling", default="C0", choices=["C0", "C1"], help="C0 independent sides, C1 all arms the same side")
    ap.add_argument("--methods", default="MIP,FlowMatching")
    ap.add_argument("--n_demos", default="50,200,800,3200", help="comma list")
    ap.add_argument("--seeds", type=int, default=3, help="number of seeds (seed_idx = seed_start .. seed_start+seeds-1)")
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--train_base", type=int, required=True)
    ap.add_argument("--eval_base", type=int, required=True)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--eval_eps", type=int, default=300)
    ap.add_argument("--probe_n", type=int, default=1000)
    ap.add_argument("--bar_half", type=float, default=0.16)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    # start spread: per-joint sigma (rad) OR end-effector RMS rho0 (converted per k with narm.sigma_for_rho); train and eval are independent knobs
    ap.add_argument("--sigma_train", type=float, default=None, help="per-joint sigma (rad) of the training demos' q0 jitter")
    ap.add_argument("--sigma_eval", type=float, default=None, help="per-joint sigma (rad) of eval / expert q0 jitter")
    ap.add_argument("--rho_train", type=float, default=None, help="same as --sigma_train but as end-effector RMS displacement (rho0)")
    ap.add_argument("--rho_eval", type=float, default=None, help="same as --sigma_eval but as end-effector RMS displacement (rho0)")
    ap.add_argument("--q0_jitter_mode", default="full", choices=["full", "null"])
    ap.add_argument("--mmd", action="store_true", help="add chunk MMD (Y line)")
    ap.add_argument("--episode_log", action="store_true",
                    help="write per-arm episode file <out>/<tag>_eplog/<method>_N<n>_L<k>_nd<n>_s<seed>.npz (rows unchanged)")
    ap.add_argument("--extra_eval", default="",
                    help="comma list of extra evaluations on the trained policy, each 'sigma=<per-joint rad>' or 'rho=<ee rms>' "
                         "(eval start spread) or 'steps=<euler/ddim steps>' (FlowMatching / Diffusion only), E = --extra_eval_eps")
    ap.add_argument("--extra_eval_eps", type=int, default=100)
    # method defaults; per-method overrides with --method_cfg 'FlowMatching:act_norm=zscore,width=512' (repeatable)
    ap.add_argument("--act_norm", default="minmax", choices=["minmax", "zscore"])
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sample_steps", type=int, default=20)
    ap.add_argument("--method_cfg", action="append", default=[],
                    help=f"METHOD:key=val,key=val with keys {METHOD_KEYS}; overrides the global default for that method only")
    ap.add_argument("--workers", type=int, default=1, help="K worker processes, <= 4")
    # S2 controls (plan 8.3). Defaults reproduce the main-sweep behaviour bit for bit.
    ap.add_argument("--train_seed_offset", type=int, default=0,
                    help="NC1: added to the policy seed only (network init + minibatch order); demos, eval tasks, eval/probe noise "
                         "and jitter seeds are unchanged. 0 = the main sweep")
    ap.add_argument("--arm_perm", default="none",
                    help="NC2: arm order the policy sees: none | reverse | comma list (e.g. 1,0); obs and action blocks are permuted "
                         "for training and permuted back for evaluation (equivalent problem). N = 1 is always the identity")
    return ap.parse_args(argv)


def parse_configs(o):
    """list of (N, k)."""
    if o.get("configs"):
        if o.get("n_arms", "1") != "1" or o.get("links", "8") != "8":
            raise SystemExit("--configs is exclusive with --n_arms / --links")
        out = []
        for c in o["configs"].split(","):
            n, k = c.lower().split("x")
            out.append((int(n), int(k)))
        return out
    return [(int(n), int(k)) for n in o["n_arms"].split(",") for k in o["links"].split(",")]


def method_cfgs(o, methods):
    """{method: dict(act_norm, width, steps, lr, sample_steps)}: global defaults overridden per method."""
    cfg = {m: dict(act_norm=o.get("act_norm", "minmax"), width=o.get("width", 256), steps=o["steps"],
                   lr=o.get("lr", 1e-3), sample_steps=o.get("sample_steps", 20)) for m in methods}
    types = dict(act_norm=str, width=int, steps=int, lr=float, sample_steps=int)
    for spec in o.get("method_cfg") or []:
        m, _, kv = spec.partition(":")
        if m not in cfg:
            raise SystemExit(f"--method_cfg for {m!r}, which is not in --methods")
        for item in kv.split(","):
            key, _, val = item.partition("=")
            if key not in METHOD_KEYS:
                raise SystemExit(f"--method_cfg key {key!r} not in {METHOD_KEYS}")
            cfg[m][key] = types[key](val)
    for m, c in cfg.items():
        if c["act_norm"] not in ("minmax", "zscore"):
            raise SystemExit(f"bad act_norm for {m}")
    return cfg


def sigmas(o, k):
    """(sigma_train, sigma_eval) in rad for k links; rho options converted by the 7.2 calibration."""
    from dpm import narm
    out = []
    for nm in ("train", "eval"):
        s, r = o.get(f"sigma_{nm}"), o.get(f"rho_{nm}")
        if s is not None and r is not None:
            raise SystemExit(f"--sigma_{nm} and --rho_{nm} are exclusive")
        out.append(float(s) if s is not None else (narm.sigma_for_rho(k, float(r)) if r is not None else 0.0))
    return tuple(out)


def check_opts(o):
    """Reject undefined combinations (called by main and compute_group)."""
    from dpm import narm
    if not 1 <= o.get("workers", 1) <= 4:
        raise SystemExit("K must be in 1..4")
    cfgs = parse_configs(o)
    for n, k in cfgs:
        if not 1 <= n <= narm.MAX_ARMS or k < 2:
            raise SystemExit(f"bad (N, k) = ({n}, {k})")
    sidx = range(o["seed_start"], o["seed_start"] + o["seeds"])
    try:
        narm.check_seed_ranges(o["train_base"], o["eval_base"], sidx, max(n for n, _ in cfgs))
    except ValueError as e:
        raise SystemExit(f"seed range check failed: {e}")
    method_cfgs(o, o["methods"].split(","))
    if o.get("train_seed_offset", 0) < 0:
        raise SystemExit("--train_seed_offset must be >= 0")
    try:
        narm.check_arm_perm(o.get("arm_perm", "none"), sorted({n for n, _ in cfgs}))
    except ValueError as e:
        raise SystemExit(str(e))
    for nm in ("train", "eval"):
        if o.get(f"sigma_{nm}") is not None and o.get(f"rho_{nm}") is not None:
            raise SystemExit(f"--sigma_{nm} and --rho_{nm} are exclusive")
    for tok in [t for t in o.get("extra_eval", "").split(",") if t]:
        if tok.split("=")[0] not in ("sigma", "rho", "steps"):
            raise SystemExit(f"bad --extra_eval item {tok!r}")


def key_of(r):
    return (r["method"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])


CFG_DEFAULTS = dict(train_seed_offset=0, arm_perm="none")      # rows written before these columns existed are the defaults


def load_done(f, cfg):
    done = set()
    if f.exists():
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            got = {c: r.get(c, CFG_DEFAULTS.get(c)) for c in cfg}
            if got != cfg:
                raise SystemExit(f"{f} holds rows with a different config {got} (this call: {cfg}); use another --tag")
            done.add(key_of(r))
    return done


def _allow_cuda(device):
    if device == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        del os.environ["CUDA_VISIBLE_DEVICES"]


def init_worker(device="cpu"):
    os.environ["DPM_THREADS"] = "1"
    import dpm
    dpm.setup_cpu(1)
    _allow_cuda(device)


def _eval_block(N, k, E, eseed, coupling, sig, jmode, bar_half, T, want_held=False):
    """Eval tasks + expert for (N, k, E, eseed): cached. Returns (goals [E,N,2], q0s, expert metrics dict, held chunk dataset)."""
    from dpm import arm_eval, narm
    ek = (N, k, coupling, eseed, E, bar_half, T, sig, jmode)
    if ek not in _expert_cache:
        ed = narm.generate_demos(N, k, E, eseed, coupling, q0_sigma=sig, q0_mode=jmode)     # expert on the eval tasks
        em = narm.arm_metrics(ed.ok, ed.side_obs, coupling)
        _expert_cache[ek] = (ed, em)
    ed, em = _expert_cache[ek]
    held = ed.chunks(arm_eval.H_P) if want_held else None
    return ed.goals, ed.q0, em, held


def _probe16_expert(k, bar_half, T, n):
    """Pre-check of the 16-step probe (plan 5.5): expert first chunks through the same probe. Arms are identical and do not
    interact, so it is computed for one arm per (k, bar_half, T, n) and cached per process."""
    from dpm import narm
    key = (k, bar_half, T, n)
    if key not in _probe16_cache:
        _probe16_cache[key] = narm.probe16_expert(k, n)
    return _probe16_cache[key]


def _cell_fields(res, em, coupling):
    """Row fields from one rollout result and the expert metrics."""
    from dpm import narm
    a = res["arms"]
    m = narm.arm_metrics(a["success"], a["side"], coupling)
    nm = narm.normalise(m, em)
    return m, nm


def compute_group(job):
    """job = (opts dict, n_arms, n_links, n_demos, seed_idx, [methods todo]). Generator of (row dict, summary line);
    pure compute (no file I/O), the same shape as scripts/run_s1.compute_group."""
    o, N, nl, nd, s, methods = job
    check_opts(o)
    import hashlib
    import numpy as np, torch
    import dpm
    dpm.setup_cpu(1)
    _allow_cuda(o["device"])
    from dpm import arm, arm_eval, narm
    from dpm.policies import POLICIES
    arm_eval.set_config(o["bar_half"], o["T"])
    coupling = o.get("coupling", "C0")
    seed, eseed = o["train_base"] + s, o["eval_base"] + s
    dseed = seed + DEMO_OFFSET
    jmode = o.get("q0_jitter_mode", "full")
    sig_tr, sig_ev = sigmas(o, nl)
    cfgs = method_cfgs(o, o["methods"].split(","))
    t0 = time.time()
    ds_demo = narm.generate_demos(N, nl, nd, dseed, coupling, q0_sigma=sig_tr, q0_mode=jmode)
    ds = ds_demo.chunks(arm_eval.H_P)
    t_demo = time.time() - t0
    demo_sha = hashlib.sha256(ds.obs.tobytes() + ds.act.tobytes()).hexdigest()[:16]     # of the demos in the ORIGINAL arm order
    pseed = seed + int(o.get("train_seed_offset", 0))          # NC1: policy init / minibatch order only (eval / probe seeds stay seed-based)
    perm_spec = o.get("arm_perm", "none")
    perm = narm.parse_arm_perm(perm_spec, N)                   # NC2: the policy is trained and queried in this arm order
    ds_fit = ds if perm == list(range(N)) else narm.permute_chunk_dataset(ds, perm, nl)
    eplog, mmd = o.get("episode_log", False), o.get("mmd", False)
    goals, q0s, em, held = _eval_block(N, nl, o["eval_eps"], eseed, coupling, sig_ev, jmode, o["bar_half"], o["T"], mmd)
    memtrim.trim("group setup")      # memtrim.trim (here and below) only returns freed heap to the OS: no value, seed or order changes
    for m in methods:
        t1 = time.time()
        c = cfgs[m]
        kw = dict(steps=c["steps"], seed=pseed, device=o["device"])
        if m == "Diffusion":
            kw["param"] = "v"                                   # frozen (ANALYSIS_PLAN s1)
        kw.update(hidden=c["width"], act_norm=c["act_norm"], lr=c["lr"])
        if m == "Diffusion":
            kw["ddim_steps"] = c["sample_steps"]
        if m == "FlowMatching":
            kw["euler_steps"] = c["sample_steps"]
        pol = POLICIES[m](**kw)
        fit = pol.fit(ds_fit)
        t_train = time.time() - t1
        memtrim.trim(f"{m} trained")
        ppol = pol if ds_fit is ds else narm.PermutedPolicy(pol, perm, nl)      # what the environment talks to (original arm order)
        t2 = time.time()
        torch.manual_seed(eseed)
        res = narm.rollout_narm(ppol, N, nl, goals, q0s=q0s)
        t_eval = time.time() - t2
        memtrim.trim(f"{m} main eval")
        t3 = time.time()
        torch.manual_seed(seed + 7)
        ptim = {}
        ys = narm.probe_narm(ppol, N, nl, o["probe_n"], ptim)       # [N, n]
        y = ys.reshape(-1)                                         # arm-major pooled (= the run_s1 probe_y for N = 1)
        r = {k_: v for k_, v in res.items() if k_ not in ("arms", "traj")}
        r.update(arm_eval.classify_y(y))
        mid = (~np.isnan(y) & (np.abs(y) < arm.BAR_HALF)).astype(float)
        rng = np.random.default_rng(seed)
        b = [mid[rng.integers(0, len(mid), len(mid))].mean() for _ in range(2000)]
        r["probe_mid_ci"] = [float(np.quantile(b, .025)), float(np.quantile(b, .975))]
        r["probe_all_same_side"] = narm.probe_all_same_side(ys)
        r["probe_mid_arm"] = [float(((~np.isnan(yy)) & (np.abs(yy) < arm.BAR_HALF)).mean()) for yy in ys]
        t_probe = time.time() - t3
        memtrim.trim(f"{m} probe")
        r.update(ptim)
        t4 = time.time()                                           # 16-step probe (plan 5.5): extra columns, nothing above changes
        torch.manual_seed(seed + 7)                                # same seed as the probe above -> the same sampled chunks
        p16tim = {}
        y16 = narm.probe16_narm(ppol, N, nl, o["probe_n"], p16tim)  # [N, n]
        r.update(narm.probe16_fields(y16, _probe16_expert(nl, o["bar_half"], o["T"], o["probe_n"])))
        r.update(p16tim)
        t_probe16 = time.time() - t4
        memtrim.trim(f"{m} probe16")
        if mmd:
            torch.manual_seed(seed + 13)
            r["mmd"] = arm_eval.chunk_mmd(ppol, held, seed=seed)
            memtrim.trim(f"{m} mmd")
        cm, nm = _cell_fields(res, em, coupling)
        a = res["arms"]
        extra = []
        for tok in [t for t in o.get("extra_eval", "").split(",") if t]:
            kind, _, val = tok.partition("=")
            sg, steps_ev = sig_ev, None
            if kind == "sigma":
                sg = float(val)
            elif kind == "rho":
                sg = narm.sigma_for_rho(nl, float(val))
            elif kind == "steps":
                steps_ev = int(val)
            g2, q2, em2, _ = _eval_block(N, nl, o["extra_eval_eps"], eseed, coupling, sg, jmode, o["bar_half"], o["T"])
            attr = {"FlowMatching": "euler_steps", "Diffusion": "ddim_steps"}.get(m)
            old = getattr(pol, attr) if (attr and steps_ev is not None) else None
            if steps_ev is not None:
                if attr is None:
                    continue                                        # BC-MLP / MIP have no sampling steps
                setattr(pol, attr, steps_ev)
            torch.manual_seed(eseed + 101)
            r2 = narm.rollout_narm(ppol, N, nl, g2, q0s=q2)
            if steps_ev is not None:
                setattr(pol, attr, old)
            m2, n2 = _cell_fields(r2, em2, coupling)
            extra.append(dict(spec=tok, sigma_eval=sg, eval_eps=o["extra_eval_eps"], expert_s_arm=em2["s_arm"],
                              success=m2["s_arm"], norm_s_arm=n2["norm_s_arm"], s_pair=m2["s_pair"],
                              norm_s_pair=n2["norm_s_pair"], s_joint=m2["s_joint"], kappa=m2["kappa"], n_elig=m2["n_elig"]))
            memtrim.trim(f"{m} extra_eval {tok}")
        r.update(const_goal=False, q0_jitter=sig_ev, q0_jitter_mode=jmode, q0_jitter_train=bool(sig_tr > 0))
        r.update(o.get("prov") or provenance.capture())          # git_sha / git_dirty / argv / torch_version
        r.update(device=o["device"], method=m, n_arms=N, coupling=coupling, n_links=nl, n_demos=nd, seed_idx=s, seed=seed,
                 eval_seed=eseed, demo_seed=dseed, demo_seeds=[narm.arm_seed(dseed, i) for i in range(N)],
                 eval_seeds=[narm.arm_seed(eseed, i) for i in range(N)], D=N * nl,
                 sigma_train=sig_tr, sigma_eval=sig_ev, rho_train=o.get("rho_train"), rho_eval=o.get("rho_eval"),
                 opt_sigma_train=o.get("sigma_train"), opt_sigma_eval=o.get("sigma_eval"),
                 bar_half=o["bar_half"], T=o["T"], eval_eps=o["eval_eps"], probe_n=o["probe_n"],
                 train_seed_offset=int(o.get("train_seed_offset", 0)), policy_seed=pseed, arm_perm=perm_spec, arm_perm_idx=perm,
                 act_norm=c["act_norm"], width=c["width"], lr=c["lr"], sample_steps=c["sample_steps"], steps=c["steps"],
                 expert_success=em["s_arm"], norm_success=nm["norm_s_arm"],
                 demo_success=float(ds_demo.meta["success_rate"]), demo_sha=demo_sha, n_chunks=len(ds), n_params=pol.n_params(),
                 final_loss=fit["final_loss"], loss_curve=[round(x, 5) for x in fit["loss_curve"]],
                 s_arm=cm["s_arm"], s_joint=cm["s_joint"], s_pair=cm["s_pair"], kappa=cm["kappa"], n_elig=cm["n_elig"], R=cm["R"],
                 p_arm=cm["p_arm"], Q=nm["Q"], norm_s_pair=nm["norm_s_pair"], norm_s_joint=nm["norm_s_joint"],
                 expert_s_pair=em["s_pair"], expert_s_joint=em["s_joint"], expert_kappa=em["kappa"], expert_p_arm=em["p_arm"],
                 drift_max=float(a["post_event_drift"].max()), drift_mean=float(a["post_event_drift"].mean()),
                 n_latched_mean=float(a["n_latched"].mean()), extra_evals=extra,
                 secs=time.time() - t1, secs_train=t_train, secs_eval=t_eval, secs_probe=t_probe, secs_probe16=t_probe16, secs_demo=t_demo,
                 probe_y=[None if np.isnan(v) else round(float(v), 4) for v in y])
        memtrim.trim(f"{m} cell end")
        if eplog:
            r["_eplog"] = {k_: v for k_, v in a.items()}
        sp = "" if cm["s_pair"] is None else f" pair={cm['s_pair']:.2f}"
        yield r, (f"{m:12s} N={N} L={nl:2d} {coupling} nd={nd:4d} s={s} succ={r['success']:.2f} norm={r['norm_success']:.2f}{sp} "
                  f"coll={r['collision']:.2f} ({r['secs']:.0f}s)")
    memtrim.trim("group end")


def append_row(path, r):
    with open(path, "a") as fh:                                 # O_APPEND + flock: safe across workers
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(r) + "\n")
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)


def eplog_path(jsonl_file, r):
    f = Path(jsonl_file)
    return f.parent / f"{f.stem}_eplog" / f"{r['method']}_N{r['n_arms']}_L{r['n_links']}_nd{r['n_demos']}_s{r['seed_idx']}.npz"


def write_eplog(jsonl_file, r, ep):
    import numpy as np
    p = eplog_path(jsonl_file, r)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **ep)


def run_group(job):
    """Compute one group and append each finished cell to o["file"]. Returns list of printed summary lines."""
    lines = []
    for r, line in compute_group(job):
        ep = r.pop("_eplog", None)
        if ep is not None:
            write_eplog(job[0]["file"], r, ep)
        append_row(job[0]["file"], r)
        lines.append(line)
    memtrim.trim("run_group end")      # the spawn Pool worker lives on over many groups
    return lines


def main(a):
    o0 = vars(a)
    check_opts(o0)
    out = ROOT / a.out if not os.path.isabs(a.out) else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.tag}.jsonl"
    cfg = dict(bar_half=a.bar_half, T=a.T, coupling=a.coupling, eval_eps=a.eval_eps, q0_jitter_mode=a.q0_jitter_mode,
               probe_n=a.probe_n, rho_train=a.rho_train, rho_eval=a.rho_eval, opt_sigma_train=a.sigma_train,
               opt_sigma_eval=a.sigma_eval, train_seed_offset=a.train_seed_offset, arm_perm=a.arm_perm)
    done = load_done(f, cfg)
    opts = dict(o0, file=str(f), prov=provenance.capture())
    jobs = []
    sidx = range(a.seed_start, a.seed_start + a.seeds)
    for N, nl in parse_configs(o0):
        for nd in [int(x) for x in a.n_demos.split(",")]:
            for s in sidx:
                todo = [m for m in a.methods.split(",") if (m, N, nl, nd, s) not in done]
                if todo:
                    jobs.append((opts, N, nl, nd, s, todo))
    ncell = sum(len(j[5]) for j in jobs)
    print(f"{a.tag}: {ncell} cells to run in {len(jobs)} groups, {len(done)} already done, K={a.workers}", flush=True)
    t0 = time.time()
    if a.workers == 1:
        for j in jobs:
            for l in run_group(j):
                print(l, flush=True)
    else:
        with mp.get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(a.device,)) as pool:
            for lines in pool.imap_unordered(run_group, jobs):
                for l in lines:
                    print(l, flush=True)
    print(f"{a.tag}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(parse())
