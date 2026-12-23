"""S1-a runner (planar n-link arm, sweep A). One cell = (method, n_links, n_demos, seed_idx):
generate demos (seed = train seed + 100000, >= 200000) -> train (frozen budget, ANALYSIS_PLAN s2) ->
closed-loop eval (100 episodes, eval seed = eval_base + s) -> open-loop probe (1000 samples).
Appends one JSON line per finished cell to <out>/<tag>.jsonl; finished cells are skipped (resumable).
Cells sharing (n_links, n_demos, seed) form a group (one demo set, methods run in sequence);
groups are distributed over K <= 4 worker processes (spawn), each with 1 torch thread.
"""
import argparse, fcntl, json, multiprocessing as mp, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import provenance

DEMO_OFFSET = 100000
_expert_cache = {}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/s1")
    ap.add_argument("--links", default="3,8", help="comma list of n_links")
    ap.add_argument("--methods", default="BC-MLP,MIP,Diffusion,FlowMatching")
    ap.add_argument("--n_demos", default="10,25,100,400", help="comma list")
    ap.add_argument("--seeds", type=int, default=3, help="number of seeds (seed_idx = seed_start .. seed_start+seeds-1)")
    ap.add_argument("--seed_start", type=int, default=0,
                    help="first seed_idx (default 0 = unchanged). seed = train_base + seed_idx, eval seed = eval_base + seed_idx, "
                         "demo seed = seed + 100000, so --seed_start 5 --seeds 3 runs exactly seed_idx 5,6,7 of a 0..7 grid")
    ap.add_argument("--train_base", type=int, required=True)
    ap.add_argument("--eval_base", type=int, required=True)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--eval_eps", type=int, default=100)
    ap.add_argument("--probe_n", type=int, default=1000)
    ap.add_argument("--bar_half", type=float, default=0.08)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    # default-off switches (ANALYSIS_PLAN 6 MMD and 12 diagnostics); with all off the rows are bit-identical to the frozen runner
    ap.add_argument("--mmd", action="store_true", help="add chunk MMD (Y line)")
    ap.add_argument("--const_goal", action="store_true", help="D1: goal in obs := (0.9, 0) for training and evaluation")
    ap.add_argument("--q0_jitter", type=float, default=0.0, help="D3: sigma (rad) of initial joint-angle jitter, demos and eval")
    ap.add_argument("--q0_jitter_mode", default="full", choices=["full", "null"],
                    help="RC3: 'full' = isotropic q0 jitter (default); 'null' = jitter projected on the ee-position null space, "
                         "start ee stays at (0.7,0). Used for demos, expert pre-check and eval start. Needs --q0_jitter > 0")
    ap.add_argument("--q0_jitter_train", action="store_true",
                    help="RC: ALSO jitter the training demos' q0 (same sigma/mode). Without it --q0_jitter only affects the "
                         "expert pre-check and the eval start, which is what the existing jit_a run did")
    ap.add_argument("--episode_log", action="store_true",
                    help="RC1: write per-episode side file <out>/<tag>_eplog/<method>_L<n>_nd<n>_s<seed>.npz (rows unchanged)")
    ap.add_argument("--d2", action="store_true", help="D2: per-goal open-loop probe on the eval goals + 100 common goals")
    # M-section mechanism switches (all default off / current value; a result row gets the field only when the switch is on)
    ap.add_argument("--fixed_noise", action="store_true",
                    help="V1: one initial-noise vector per eval episode (drawn from the eval seed), reused by every chunk of the episode. "
                         "FM / Diffusion only; BC-MLP / MIP have no sampling noise, so it has no effect on them (row: fixed_noise_applied=False). "
                         "The open-loop probe is unchanged (it draws n independent samples; that is its purpose)")
    ap.add_argument("--exec_h", type=int, default=8, help="V2: steps executed between re-plans (1..16); default 8 = H_A, 16 = whole chunk")
    ap.add_argument("--temporal_ens", type=float, default=None,
                    help="V3: ACT temporal ensembling with weights exp(-k i), i=0 oldest; re-plans every step. Exclusive with --exec_h != 8. e.g. 0.01")
    ap.add_argument("--side_oracle", action="store_true",
                    help="V4: obs gets the demo side (+-1) as an extra last column. Training: the side of the demo; eval: balanced random "
                         "+-1 per episode from the eval seed (success unchanged); probe: half the samples get +1, half -1 "
                         "(adds probe_side_follow). Incompatible with --const_goal / --mmd / --d2")
    ap.add_argument("--act_norm", default="minmax", choices=["minmax", "zscore"], help="N1: action normalisation (zscore = (a-mu)/sigma clipped to +-3)")
    ap.add_argument("--width", type=int, default=256, help="N2: hidden width of the shared backbone (current value 256)")
    ap.add_argument("--lr", type=float, default=1e-3, help="v3 tuning: AdamW learning rate (default 1e-3 = class default; the row gets an lr field only when != 1e-3)")
    ap.add_argument("--sample_steps", type=int, default=20, help="N3: FM Euler steps and DDIM steps (current value 20)")
    ap.add_argument("--workers", type=int, default=1, help="K worker processes, <= 4")
    return ap.parse_args()


def check_opts(o):
    """Reject switch combinations that are not defined (called by main and compute_group)."""
    if o.get("temporal_ens") is not None and o.get("exec_h", 8) != 8:
        raise SystemExit("--temporal_ens re-plans every step; do not combine with --exec_h")
    if not 1 <= o.get("exec_h", 8) <= 16:
        raise SystemExit("--exec_h must be in 1..16")
    if o.get("side_oracle") and (o.get("const_goal") or o.get("mmd") or o.get("d2")):
        raise SystemExit("--side_oracle is not defined together with --const_goal / --mmd / --d2")


def key_of(r):
    return (r["method"], r["n_links"], r["n_demos"], r["seed_idx"])


def load_done(f, cfg):
    done = set()
    if f.exists():
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if (r["bar_half"], r["T"]) != (cfg["bar_half"], cfg["T"]):
                raise SystemExit(f"{f} holds rows with a different config {(r['bar_half'], r['T'])}; use another --tag")
            done.add(key_of(r))
    return done


def _allow_cuda(device):
    # dpm.setup_cpu() does os.environ.setdefault("CUDA_VISIBLE_DEVICES", "") which would hide the GPU
    if device == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        del os.environ["CUDA_VISIBLE_DEVICES"]


def init_worker(device="cpu"):
    os.environ["DPM_THREADS"] = "1"
    import dpm
    dpm.setup_cpu(1)
    _allow_cuda(device)


def compute_group(job):
    """job = (opts dict, n_links, n_demos, seed_idx, [methods todo]). Generator of (row dict, summary line);
    pure compute (no file I/O), shared by the local runner and scripts/modal_s1.py."""
    o, nl, nd, s, methods = job
    check_opts(o)
    import numpy as np, torch
    import dpm
    dpm.setup_cpu(1)
    _allow_cuda(o["device"])        # must come after setup_cpu (which hides the GPU by default)
    from dpm import arm, arm_eval
    from dpm.policies import POLICIES
    arm_eval.set_config(o["bar_half"], o["T"])
    seed, eseed = o["train_base"] + s, o["eval_base"] + s
    dseed = seed + DEMO_OFFSET
    t0 = time.time()
    jmode = o.get("q0_jitter_mode", "full")
    jit_tr = o.get("q0_jitter", 0.0) if o.get("q0_jitter_train", False) else 0.0   # default off: training demos start at the nominal posture (as in jit_a)
    ds_demo = arm.generate_demos(nl, nd, dseed, sweep="A", q0_sigma=jit_tr, q0_mode=jmode)
    ds = ds_demo.chunks(arm_eval.H_P)
    side_oracle = o.get("side_oracle", False)
    if side_oracle:                                             # V4: demo side (+-1) as the last obs column
        from dpm.data import episode_sides
        ds.obs = np.concatenate([ds.obs, episode_sides(ds_demo.episodes)[:, None]], 1).astype(np.float32)
    t_demo = time.time() - t0
    eplog = o.get("episode_log", False)
    const_goal, jit, mmd, d2 = o.get("const_goal", False), o.get("q0_jitter", 0.0), o.get("mmd", False), o.get("d2", False)
    if const_goal:
        ds.obs = ds.obs.copy()
        ds.obs[:, -2:] = np.asarray(arm_eval.PROBE_GOAL, np.float32)
    ek = (nl, eseed, o["eval_eps"], o["bar_half"], o["T"], jit, jmode)
    if ek not in _expert_cache:
        ed = arm.generate_demos(nl, o["eval_eps"], eseed, sweep="A", q0_sigma=jit, q0_mode=jmode)      # expert on the eval tasks
        _expert_cache[ek] = (float(ed.meta["success_rate"]), ed.goals, ed.chunks(arm_eval.H_P) if mmd else None)
    expert, goals, held = _expert_cache[ek]
    q0s = arm.jitter_q0(nl, len(goals), eseed, jit, jmode) if jit > 0 else None
    for m in methods:
        t1 = time.time()
        kw = dict(steps=o["steps"], seed=seed, device=o["device"])
        if m == "Diffusion":
            kw["param"] = "v"                                   # frozen (ANALYSIS_PLAN s1)
        sw, ss, an = o.get("width", 256), o.get("sample_steps", 20), o.get("act_norm", "minmax")
        lr = o.get("lr", 1e-3)
        kw.update(hidden=sw, act_norm=an, lr=lr)                       # defaults equal the class defaults (256, minmax)
        if m == "Diffusion":
            kw["ddim_steps"] = ss
        if m == "FlowMatching":
            kw["euler_steps"] = ss
        pol = POLICIES[m](**kw)
        fit = pol.fit(ds)
        t_train = time.time() - t1
        t2 = time.time()
        torch.manual_seed(eseed)
        epol = arm_eval.ConstGoal(pol) if const_goal else pol
        fn = o.get("fixed_noise", False)
        fn_applied = fn and m in ("Diffusion", "FlowMatching")
        eh, te = o.get("exec_h", 8), o.get("temporal_ens")
        if side_oracle:
            epol = arm_eval.SideOracle(pol, arm_eval.balanced_sides(len(goals), eseed + 31))
        r = arm_eval.rollout(epol, nl, goals, q0s=q0s, detail=d2, episode_log=eplog, exec_h=None if eh == 8 else eh,
                             temporal_ens=te, fixed_noise_seed=eseed if fn_applied else None)
        eplog_data = r.pop("ep_log", None)
        t_eval = time.time() - t2
        t3 = time.time()
        torch.manual_seed(seed + 7)
        ptim = {}
        if side_oracle:
            y, psd = arm_eval.probe_side(pol, nl, o["probe_n"], ptim)
            r["probe_side_follow"] = arm_eval.side_follow(y, psd)
        else:
            y = arm_eval.probe(epol, nl, o["probe_n"], ptim)
        r.update(arm_eval.classify_y(y))
        mid = (~np.isnan(y) & (np.abs(y) < arm.BAR_HALF)).astype(float)
        rng = np.random.default_rng(seed)
        b = [mid[rng.integers(0, len(mid), len(mid))].mean() for _ in range(2000)]
        r["probe_mid_ci"] = [float(np.quantile(b, .025)), float(np.quantile(b, .975))]
        t_probe = time.time() - t3
        r.update(ptim)
        if mmd:                                                 # after everything else, own torch seed: other fields unaffected
            torch.manual_seed(seed + 13)
            r["mmd"] = arm_eval.chunk_mmd(epol, held, seed=seed)
        if d2:
            torch.manual_seed(seed + 17)
            ns = 1 if m in ("BC-MLP", "MIP") else 100
            cg = arm.sample_tasks(100, 108900)[0]               # common goal set, identical for every seed / n_links
            for nm, gg in (("own", goals), ("common", cg)):
                yy = arm_eval.probe_goals(epol, nl, gg, ns)
                r[f"d2_{nm}_goals"] = [[round(float(a), 5), round(float(b), 5)] for a, b in gg]
                r[f"d2_{nm}_y"] = [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in yy]
        r.update(const_goal=const_goal, q0_jitter=jit)
        if jmode != "full" or jit_tr > 0:                         # only when a new switch is on: default rows keep their exact keys
            r.update(q0_jitter_mode=jmode, q0_jitter_train=bool(jit_tr > 0))
        mech = {}                                                 # M-section switches: field only when the switch is on
        if fn:
            mech.update(fixed_noise=True, fixed_noise_applied=bool(fn_applied))
        if eh != 8:
            mech["exec_h"] = eh
        if te is not None:
            mech["temporal_ens"] = te
        if side_oracle:
            mech["side_oracle"] = True
        if an != "minmax":
            mech["act_norm"] = an
        if sw != 256:
            mech["width"] = sw
        if ss != 20:
            mech["sample_steps"] = ss
        if lr != 1e-3:
            mech["lr"] = lr
        r.update(mech)
        r.update(o.get("prov") or provenance.capture())             # git_sha / git_dirty / argv / torch_version (captured once at start)
        r.update(device=o["device"], method=m, n_links=nl, n_demos=nd, seed_idx=s, seed=seed, eval_seed=eseed, demo_seed=dseed,
                 bar_half=o["bar_half"], T=o["T"], steps=o["steps"], eval_eps=o["eval_eps"], probe_n=o["probe_n"],
                 expert_success=expert, norm_success=r["success"] / expert if expert > 0 else float("nan"),
                 demo_success=float(ds_demo.meta["success_rate"]), n_chunks=len(ds), n_params=pol.n_params(),
                 final_loss=fit["final_loss"], loss_curve=[round(x, 5) for x in fit["loss_curve"]],
                 secs=time.time() - t1, secs_train=t_train, secs_eval=t_eval, secs_probe=t_probe, secs_demo=t_demo,
                 probe_y=[None if np.isnan(v) else round(float(v), 4) for v in y])
        if eplog_data is not None:
            r["_eplog"] = eplog_data                            # popped and written by run_group (compute_group does no file I/O)
        yield r, (f"{m:12s} L={nl:2d} nd={nd:4d} s={s} succ={r['success']:.2f} norm={r['norm_success']:.2f} "
                     f"coll={r['collision']:.2f} probe T/M/B/N={r['probe_top']:.2f}/{r['probe_mid']:.2f}/"
                     f"{r['probe_bottom']:.2f}/{r['probe_never']:.2f} ({r['secs']:.0f}s)")


def append_row(path, r):
    with open(path, "a") as fh:                                 # O_APPEND + flock: safe across workers
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(r) + "\n")
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)


def eplog_path(jsonl_file, r):
    """RC1 side file: <dir of jsonl>/<tag>_eplog/<method>_L<n_links>_nd<n_demos>_s<seed_idx>.npz"""
    f = Path(jsonl_file)
    return f.parent / f"{f.stem}_eplog" / f"{r['method']}_L{r['n_links']}_nd{r['n_demos']}_s{r['seed_idx']}.npz"


def write_eplog(jsonl_file, r, ep):
    p = eplog_path(jsonl_file, r)
    p.parent.mkdir(parents=True, exist_ok=True)
    np_savez(p, **ep)


def np_savez(p, **kw):
    import numpy as np
    np.savez_compressed(p, **kw)


def run_group(job):
    """Compute one group and append each finished cell to o["file"]. Returns list of printed summary lines."""
    lines = []
    for r, line in compute_group(job):
        ep = r.pop("_eplog", None)
        if ep is not None:
            write_eplog(job[0]["file"], r, ep)
        append_row(job[0]["file"], r)
        lines.append(line)
    return lines


def main(a):
    assert 1 <= a.workers <= 4, "K must be in 1..4"
    check_opts(vars(a))
    assert a.train_base >= 101000 and a.eval_base >= 101000
    assert a.seed_start >= 0 and a.seeds >= 1, "--seed_start must be >= 0 and --seeds >= 1"
    sidx = range(a.seed_start, a.seed_start + a.seeds)
    tr = {a.train_base + s for s in sidx}
    ev = {a.eval_base + s for s in sidx}
    dm = {t + DEMO_OFFSET for t in tr}
    assert not (tr & ev) and not (ev & dm) and not (tr & dm) and min(dm) >= 200000, "seed ranges overlap"
    out = ROOT / a.out if not os.path.isabs(a.out) else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.tag}.jsonl"
    cfg = dict(bar_half=a.bar_half, T=a.T)
    done = load_done(f, cfg)
    opts = dict(vars(a), file=str(f), prov=provenance.capture())
    jobs = []
    for nl in [int(x) for x in a.links.split(",")]:
        for nd in [int(x) for x in a.n_demos.split(",")]:
            for s in sidx:
                todo = [m for m in a.methods.split(",") if (m, nl, nd, s) not in done]
                if todo:
                    jobs.append((opts, nl, nd, s, todo))
    ncell = sum(len(j[4]) for j in jobs)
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
