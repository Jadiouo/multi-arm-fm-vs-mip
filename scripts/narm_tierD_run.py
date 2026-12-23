"""narm tier D, D1-D3 (docs/narm/tierD_addendum_7.md): three diagnostics of the same-side result.  One process, one trained model per row.

Nothing in dpm/ is changed.  `dpm` and scripts/run_s2.py come from the pinned worktree .claude/worktrees/narm-run (tag narm-frozen, 5b1642d), the training options
from the call line that produced the published row of the same cell (docs/narm/calls/{main,c1,tierC_e2}_*.txt).

  --exp d1  Per-arm MIP: the network sees ONE arm's observation block [k+4] and outputs that arm's chunk [16, k]; one network shared by all arms, trained on the pooled
            per-arm samples of the same N-arm demos as the published centralized MIP (demo_sha checked), on independent (C0) and same-side (C1) demos.
            (2,8) (4,4) (2,16) (4,8), n in {200, 800}, seeds 0-5, both couplings.
  --exp d2  FM at (8,4), n in {800, 3200}, retrained with the runner's compute_group (reproduction of the published row checked) and evaluated with the closed-loop
            path recorded: C1 seeds 0-5, C0 seeds 0-2.  Per episode: failed or not, arms on opposite sides at a replanning step or not, where timed-out arms end up.
  --exp d3  Centralized MIP on C0 and C1 at (2,8) (2,16) (4,4) (4,8) (8,2) (8,4), n in {200, 800}, seeds 0-3, retrained with compute_group (reproduction checked):
            both passes a1 = f(0,o,0) and a2 = f(a1,o,t*) on the 300 evaluation starts, each arm's y after the 16 actions of the chunk (open loop, the arm's own start).
            d1 rows carry the same two-pass quantities for the per-arm models.

  python scripts/narm_tierD_run.py --exp d1 --dry-run
  gpujob systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 bash docs/narm/narm_tierd_job.sh docs/narm/calls/tierD_d1.txt
  python scripts/narm_tierD_run.py --exp d1 --smoke --limit 1 --out-dir <scratch>     CPU, width 64, 60 steps, 6 episodes; plumbing only

Resumable (finished cells are skipped).  One JSON line per cell in <out-dir>/<exp>.jsonl; per-episode arrays in <out-dir>/<exp>_eplog/*.npz and the trained EMA
weights with their normalisers in <out-dir>/<exp>_ckpt/*.pt (both git-ignored, sha256 in the row).  stdout never carries a result value (counts and flags only).
Exit codes: 0 done | 2 preflight / usage | 3 verification or self check failed (MAX_VERIFY_FAIL rows) | 75 memory wait expired | 76 wall cap (resubmit to resume).
"""
import argparse, hashlib, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import narm_traj_figure as tf                                   # noqa: E402  pinned-worktree loader, provenance, memory wait, comparison helpers
import narm_crossarm_eval as ce                                 # noqa: E402  StreamRecorder, verify_row, read_jsonl, arm_counts

WORKTREE, RUNNER_SHA, TORCH_REQ = tf.WORKTREE, tf.RUNNER_SHA, tf.TORCH_REQ
CALLS_DIR = ROOT / "docs" / "narm" / "calls"
CALL_GLOBS = ("main_*.txt", "c1_*.txt", "tierC_e2_*.txt")
PUB_FILES = ("main/*.jsonl", "c1/*.jsonl", "tierC/e2_s0.jsonl", "tierC/e2_s6.jsonl")
OUT_ROOT = ROOT / "results" / "narm" / "tierD"
RECIPE = {"MIP": dict(width=512, steps=24000), "FlowMatching": dict(width=1024, steps=48000)}

D1_CONFIGS = [(2, 8), (4, 4), (2, 16), (4, 8)]
D1_NS, D1_SEEDS = (200, 800), tuple(range(6))
D2_CONFIG, D2_NS = (8, 4), (800, 3200)
D2_SEEDS = {"C1": tuple(range(6)), "C0": tuple(range(3))}
D3_CONFIGS = [(2, 8), (2, 16), (4, 4), (4, 8), (8, 2), (8, 4)]
D3_NS, D3_SEEDS = (200, 800), tuple(range(4))

SIDE_H = 0.065                              # = dpm.narm.PROBE16_MID_HALF: |y| < 0.065 is "no side"; the expert's smallest |y| after 16 steps is 0.130
REPLAN_STEPS = (8, 16, 24, 32, 40, 48, 56)  # steps at which the policy receives a new observation (executes 8 of 16, T = 60)
APPROACH_STEPS = (16, 24)                   # replanning steps at which the expert already shows its side and has not reached the bar plane (step 25)
STOP_X = 0.78                               # a timed-out arm with final x < STOP_X has not got past the bar (bar at x = 0.80, half thickness 0.01)
STALL_PATH = 0.005                          # end-effector path length over the last 8 steps below this = "not moving"
BAR_HALF = 0.16
SELFCHECK_TOL = 1e-9
MAX_VERIFY_FAIL = 2
OVERHEAD_SECS = 90


# ====================================================================== pure logic (numpy; the unit tests use these)
def pool_arm_dataset(obs, act, n_arms, k):
    """joint chunk arrays obs [M, N(k+4)], act [M, H, Nk] -> per-arm arrays obs [N M, k+4], act [N M, H, k] (arm 0's samples first, then arm 1's, ...)."""
    obs, act = np.asarray(obs), np.asarray(act)
    D = k + 4
    if obs.shape[1] != n_arms * D or act.shape[2] != n_arms * k:
        raise ValueError("obs / act shapes do not match (n_arms, k)")
    return (np.ascontiguousarray(np.concatenate([obs[:, i * D:(i + 1) * D] for i in range(n_arms)])),
            np.ascontiguousarray(np.concatenate([act[..., i * k:(i + 1) * k] for i in range(n_arms)])))


def split_obs(obs, n_arms, k):
    """[E, N(k+4)] -> [E N, k+4], row e*N + i = arm i of episode e."""
    obs = np.asarray(obs)
    return obs.reshape(len(obs) * n_arms, k + 4)


def join_chunks(ch, n_arms):
    """[E N, H, k] -> [E, H, N k] (the inverse arm order of split_obs)."""
    ch = np.asarray(ch)
    EN, H, k = ch.shape
    return ch.reshape(EN // n_arms, n_arms, H, k).transpose(0, 2, 1, 3).reshape(EN // n_arms, H, n_arms * k)


class DecentralizedPolicy:
    """a per-arm policy (obs [B, k+4] -> [B, H, k]) seen as an N-arm policy: arm i's chunk depends on arm i's observation block only."""

    def __init__(self, policy, n_arms, k):
        self.policy, self.N, self.k = policy, int(n_arms), int(k)

    def sample(self, obs, n_samples=1, **kw):
        if n_samples != 1:
            raise ValueError("n_samples must be 1")
        return join_chunks(self.policy.sample(split_obs(obs, self.N, self.k), 1, **kw), self.N)


def two_pass(policy, obs):
    """both passes of a fitted dpm MIP, decoded to raw action chunks [B, H, D]: a1 = f(0, o, 0) and a2 = f(a1, o, t*).  a2 is what policy.sample returns
    (same operations as MIP._sample_norm + _TorchPolicy.sample; tested bitwise); a1 is decoded the same way (clamp, then de-normalise) only to be looked at."""
    import torch
    with torch.no_grad():
        o = torch.tensor(policy.on.encode(np.asarray(obs, np.float32)), dtype=torch.float32, device=policy.device)
        B = len(o)
        z = torch.zeros(B, policy.x_dim, device=o.device)
        a1 = policy.ema(z, o, torch.full((B,), 0.0, device=o.device))
        a2 = policy.ema(a1, o, torch.full((B,), float(policy.t_star), device=o.device))

        def dec(x):
            return policy.an.decode(x.clamp(-policy.zmax, policy.zmax).cpu().numpy().reshape(B, policy.H_p, policy.D))
        return dec(a1), dec(a2)


def open_loop_y(env, chunk, goals, q0s, k, steps=(8, 16)):
    """each arm from its own start runs its slice of the chunk open loop (no observation read back).  chunk [E, H, N k], goals [E, N, 2], q0s [E, N, k] or None.
    Returns {t: y [E, N]} = end-effector y after t actions."""
    goals = np.asarray(goals)
    E, N = goals.shape[:2]
    out = {t: np.zeros((E, N)) for t in steps}
    for e in range(E):
        for i in range(N):
            env.reset(goals[e, i], None if q0s is None else q0s[e, i])
            for t in range(max(steps)):
                env.step(chunk[e, t, i * k:(i + 1) * k])
                if t + 1 in out:
                    out[t + 1][e, i] = env.ee()[1]
    return out


def side_of_y(y, h=SIDE_H):
    """+1 (y >= h), -1 (y <= -h), 0 (no side)."""
    y = np.asarray(y, float)
    return np.where(y >= h, 1, np.where(y <= -h, -1, 0)).astype(np.int8)


def all_same_side(y, h=SIDE_H):
    """y [E, N] -> [E] bool: every arm has a side and it is the same one."""
    s = side_of_y(y, h)
    return (s == 1).all(1) | (s == -1).all(1)


def t0_summary(y1, y2, h=SIDE_H):
    """two-pass quantities of one model.  y1 / y2 [E, N] = y after 16 actions of a1 / a2 from each evaluation start.
    all_same_{1,2}: share of episodes with all arms on one side; committed_{1,2}: share of arm-episodes with a side; abs_shift: mean |y2 - y1|;
    signed_push: mean (y2 - y1) toward the side of the episode's mean y2; alignment: mean over episodes of |mean_i(y2 - y1)| / mean_i|y2 - y1| (1 = same direction)."""
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    d = y2 - y1
    toward = np.where(y2.mean(1, keepdims=True) >= 0, 1.0, -1.0)
    den = np.abs(d).mean(1)
    ok = den > 0
    return dict(n_episodes=int(len(y1)), all_same_1=float(all_same_side(y1, h).mean()), all_same_2=float(all_same_side(y2, h).mean()),
                committed_1=float((side_of_y(y1, h) != 0).mean()), committed_2=float((side_of_y(y2, h) != 0).mean()),
                abs_shift=float(np.abs(d).mean()), signed_push=float((d * toward).mean()),
                alignment=float((np.abs(d.mean(1))[ok] / den[ok]).mean()) if ok.any() else None)


def mixed_state(traj, steps, h=SIDE_H):
    """traj [E, N, T+1, 2] -> [E] bool: at one of the given steps some arm is at y >= h while another is at y <= -h (all arms, whatever their event: the policy sees all)."""
    y = np.asarray(traj, float)[:, :, list(steps), 1]
    return ((y >= h).any(1) & (y <= -h).any(1)).any(-1)


def early_side(traj, h=SIDE_H):
    """[E, N]: the arm's side at step 24, or at step 16 when it has none at step 24; 0 if neither."""
    y = np.asarray(traj, float)[..., 1]
    s24, s16 = side_of_y(y[:, :, 24], h), side_of_y(y[:, :, 16], h)
    return np.where(s24 != 0, s24, s16)


def minority_arms(sides):
    """[E, N] bool: the arm's side is held by strictly fewer arms of the episode than the other side (nobody in a tie; arms without a side are not counted)."""
    s = np.asarray(sides, int)
    plus, minus = (s == 1).sum(1, keepdims=True), (s == -1).sum(1, keepdims=True)
    return ((s == 1) & (plus < minus)) | ((s == -1) & (minus < plus))


def split_summary(event, traj, h=SIDE_H):
    """D2 counts of one model.  event [E, N] (0 none = timeout, 1 success, 2 collision), traj [E, N, T+1, 2]."""
    event, traj = np.asarray(event), np.asarray(traj, float)
    failed = (event != 1).any(1)
    ap, al = mixed_state(traj, APPROACH_STEPS, h), mixed_state(traj, REPLAN_STEPS, h)
    es = early_side(traj, h)
    to = event == 0
    xy = traj[:, :, -1]
    path8 = np.linalg.norm(np.diff(traj[:, :, -9:], axis=2), axis=-1).sum(-1)
    before = to & (xy[..., 0] < STOP_X)
    out = dict(n_episodes=int(len(event)), n_failed=int(failed.sum()), n_success=int((~failed).sum()),
               n_failed_split=int((failed & ap).sum()), n_success_split=int((~failed & ap).sum()),
               n_failed_split_any=int((failed & al).sum()), n_success_split_any=int((~failed & al).sum()),
               n_arms_total=int(event.size), n_timeout=int(to.sum()), n_collision=int((event == 2).sum()),
               n_timeout_with_side=int((to & (es != 0)).sum()), n_timeout_minority=int((to & minority_arms(es)).sum()),
               n_success_arm_minority=int(((event == 1) & minority_arms(es)).sum()),
               n_timeout_before_bar_mid=int((before & (np.abs(xy[..., 1]) < BAR_HALF)).sum()),
               n_timeout_before_bar_side=int((before & (np.abs(xy[..., 1]) >= BAR_HALF)).sum()),
               n_timeout_past_bar=int((to & (xy[..., 0] >= STOP_X)).sum()),
               n_timeout_not_moving=int((to & (path8 < STALL_PATH)).sum()))
    first = np.full(len(event), -1)
    for t in reversed(REPLAN_STEPS):
        first[mixed_state(traj, (t,), h)] = t
    out["first_split_step_hist"] = [int((first == t).sum()) for t in REPLAN_STEPS]
    return out


# ====================================================================== published rows / settings
def load_published(root=ROOT):
    """{(coupling, method, N, k, n, seed_idx): row} of the published MIP (512, 24k) and FM (1024, 48k) rows."""
    out = {}
    base = Path(root) / "results" / "narm"
    for g in PUB_FILES:
        for p in sorted(base.glob(g)):
            for r in ce.read_jsonl(p):
                m = r.get("method")
                if m in RECIPE and r.get("width") == RECIPE[m]["width"] and r.get("steps") == RECIPE[m]["steps"]:
                    key = (r["coupling"], m, r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])
                    if key in out:
                        raise SystemExit(f"two published rows for {key}")
                    out[key] = r
    return out


def method_of(cell):
    return "FlowMatching" if cell[1] == "FM" else "MIP"


def pub_key(cell):
    coupling, _, N, k, n, s = cell
    return (coupling, method_of(cell), N, k, n, s)


def find_call(coupling, method, N, k, n, s, calls_dir=CALLS_DIR):
    """(file, tokens) of the single call line of the published runs that produced this cell."""
    hits = []
    for g in CALL_GLOBS:
        for f in sorted(Path(calls_dir).glob(g)):
            for ln in f.read_text().splitlines():
                if not ln.strip() or ln.lstrip().startswith("#"):
                    continue
                tok = ln.split()
                kv = {tok[i]: tok[i + 1] for i in range(len(tok) - 1) if tok[i].startswith("--")}
                cfgs = {tuple(int(x) for x in c.split("x")) for c in kv.get("--configs", "").split(",") if c}
                s0, ns = int(kv.get("--seed_start", 0)), int(kv.get("--seeds", 0))
                if (kv.get("--coupling") == coupling and (N, k) in cfgs and s0 <= s < s0 + ns and str(n) in kv.get("--n_demos", "").split(",")
                        and method in kv.get("--methods", "").split(",")):
                    hits.append((f, tok))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one call line for {(coupling, method, N, k, n, s)}, found {len(hits)}")
    return hits[0]


def make_opts(rs, tokens, method, out_dir, tag, smoke=False):
    """the runner's options of the call line; only the method list, extras, workers and outputs changed."""
    o = vars(rs.parse(list(tokens)))
    act = rs.method_cfgs(o, o["methods"].split(","))[method]["act_norm"]
    o["methods"] = method
    o["method_cfg"] = [c for c in o["method_cfg"] if c.startswith(method + ":")]
    o.update(extra_eval="", mmd=False, workers=1, out=str(out_dir), tag=tag, episode_log=False)
    if smoke:
        o.update(method_cfg=[f"{method}:act_norm={act},width=64,steps=60"], eval_eps=6, probe_n=20, device="cpu")
    return o


# ====================================================================== plan
def plan(exp):
    """ordered list of cells (coupling, model, N, k, n, seed_idx)."""
    cells = []
    if exp == "d1":
        for N, k in D1_CONFIGS:
            for s in D1_SEEDS:
                for coupling in ("C0", "C1"):
                    cells += [(coupling, "D1", N, k, n, s) for n in D1_NS]
    elif exp == "d2":
        N, k = D2_CONFIG
        for coupling in ("C1", "C0"):
            for s in D2_SEEDS[coupling]:
                cells += [(coupling, "FM", N, k, n, s) for n in D2_NS]
    elif exp == "d3":
        for N, k in D3_CONFIGS:
            for s in D3_SEEDS:
                for coupling in ("C1", "C0"):
                    cells += [(coupling, "MIP", N, k, n, s) for n in D3_NS]
    else:
        raise SystemExit(f"unknown --exp {exp!r}")
    return cells


def cell_key(r):
    return (r["coupling"], r["model"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])


def estimate(cells, pub, exp):
    """seconds, from the timing fields of the published rows of the same cell only (2-worker sweep; a single process is taken as 0.8 x for training)."""
    tot = 0.0
    for c in cells:
        r = pub.get(pub_key(c))
        if r is None:
            continue
        if exp == "d1":
            tot += r["secs_demo"] + 0.9 * r["secs_train"] + 2.0 * r["secs_eval"] + 4.0
        else:
            tot += r["secs_demo"] + 0.9 * (r["secs_train"] + r["secs_eval"] + r["secs_probe"] + r["secs_probe16"]) + (15.0 if exp == "d2" else 8.0)
    return tot + OVERHEAD_SECS


def dry_run(exp, out=print):
    cells = plan(exp)
    pub = load_published(ROOT)
    rs = tf.load_runner(WORKTREE)
    out(f"DRY RUN {exp}: nothing is trained, no GPU is touched, no outcome field of any published row is read (only settings, timing and existence)")
    miss, bad = [], []
    for c in cells:
        coupling, _, N, k, n, s = c
        p = pub.get(pub_key(c))
        if p is None:
            miss.append(c)
            continue
        method = method_of(c)
        f, tok = find_call(coupling, method, N, k, n, s)
        o = make_opts(rs, tok, method, "x", "x")
        seed, eseed = o["train_base"] + s, o["eval_base"] + s
        cfg = rs.method_cfgs(o, [method])[method]
        sig_tr, sig_ev = rs.sigmas(o, k)
        d = dict(method=method, n_arms=N, n_links=k, n_demos=n, seed_idx=s, coupling=coupling, seed=seed, eval_seed=eseed, demo_seed=seed + rs.DEMO_OFFSET,
                 act_norm=cfg["act_norm"], width=cfg["width"], steps=cfg["steps"], lr=cfg["lr"], sample_steps=cfg["sample_steps"], sigma_train=sig_tr,
                 sigma_eval=sig_ev, rho_train=o["rho_train"], rho_eval=o["rho_eval"], bar_half=o["bar_half"], T=o["T"], eval_eps=o["eval_eps"],
                 probe_n=o["probe_n"], device=o["device"], train_seed_offset=int(o.get("train_seed_offset", 0)), arm_perm=o.get("arm_perm", "none"))
        diff = [k_ for k_, v in tf.compare_settings(d, p, tf.DERIVED_FIELDS).items() if not v]
        if diff:
            bad.append((c, diff))
    out(f"cells planned: {len(cells)}; with a published row and a unique call line: {len(cells) - len(miss)}; missing published row: {len(miss)}; "
        f"derived settings differing from the published row: {len(bad)}")
    for c in miss[:5]:
        out(f"  missing: {c}")
    for c, d in bad[:5]:
        out(f"  differs: {c} {d}")
    by = {}
    for c in cells:
        by[(c[0], c[1], c[4])] = by.get((c[0], c[1], c[4]), 0) + 1
    for k_, v in sorted(by.items()):
        out(f"  {k_[0]} {k_[1]} n={k_[2]}: {v} cells")
    secs = estimate(cells, pub, exp)
    out(f"estimate: one process, {secs / 3600:.2f} h (upper {1.5 * secs / 3600:.2f} h); VRAM <= 4 GB; RAM <= 5 GB; systemd MemoryMax 8G, start when MemAvailable >= 8 GB")
    return 0 if not miss and not bad else 2


# ====================================================================== the run
def save_ckpt(path, pol, meta):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(ema={k: v.detach().cpu() for k, v in pol.ema.state_dict().items()},
                    act_mid=pol.an.mid, act_scale=pol.an.scale, act_kind=pol.an.kind, zmax=pol.zmax, obs_mean=pol.on.mean, obs_std=pol.on.std,
                    H_p=pol.H_p, D=pol.D, meta=meta), path)


def file_entry(path, base):
    return dict(path=str(path.relative_to(base)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def two_pass_record(policy, obs0, goals, q0s, traj, k, n_arms, decentral):
    """y after 16 actions of both passes on the evaluation starts, and the self check: the open-loop y after 8 actions of a2 equals the closed-loop path's."""
    from dpm import arm
    if decentral:
        a1, a2 = (join_chunks(x, n_arms) for x in two_pass(policy, split_obs(obs0, n_arms, k)))
    else:
        a1, a2 = two_pass(policy, obs0)
    env = arm.ArmEnv(k)
    y1 = open_loop_y(env, a1, goals, q0s, k)
    y2 = open_loop_y(env, a2, goals, q0s, k)
    diff = float(np.abs(y2[8] - np.asarray(traj)[:, :, 8, 1]).max())
    return y1[16], y2[16], diff


def cell_d1(rs, o, cell, ctx):
    """train and evaluate one per-arm MIP (same demos, eval tasks, seeds, recipe and rollout as the published centralized cell)."""
    import torch
    from dpm import arm_eval, narm
    from dpm.data import ChunkDataset
    from dpm.policies import POLICIES
    coupling, _, N, k, n, s = cell
    if ctx["smoke"]:
        n = 20
    arm_eval.set_config(o["bar_half"], o["T"])
    seed, eseed = o["train_base"] + s, o["eval_base"] + s
    cfg = rs.method_cfgs(o, ["MIP"])["MIP"]
    sig_tr, sig_ev = rs.sigmas(o, k)
    jmode = o.get("q0_jitter_mode", "full")
    demos = narm.generate_demos(N, k, n, seed + rs.DEMO_OFFSET, coupling, q0_sigma=sig_tr, q0_mode=jmode)
    ds = demos.chunks(arm_eval.H_P)
    demo_sha = hashlib.sha256(ds.obs.tobytes() + ds.act.tobytes()).hexdigest()[:16]
    pooled = ChunkDataset(*pool_arm_dataset(ds.obs, ds.act, N, k))
    pol = POLICIES["MIP"](steps=cfg["steps"], seed=seed, device=o["device"], hidden=cfg["width"], act_norm=cfg["act_norm"], lr=cfg["lr"])
    t0 = time.time()
    fit = pol.fit(pooled)
    secs_train = time.time() - t0
    goals, q0s, em, _ = rs._eval_block(N, k, o["eval_eps"], eseed, coupling, sig_ev, jmode, o["bar_half"], o["T"])
    srec = ce.StreamRecorder(DecentralizedPolicy(pol, N, k))
    torch.manual_seed(eseed)
    res = narm.rollout_narm(srec, N, k, goals, q0s=q0s, record_traj=True)
    a, traj = res["arms"], res["traj"]
    m = narm.arm_metrics(a["success"], a["side"], coupling)
    nm = narm.normalise(m, em)
    y1, y2, diff = two_pass_record(pol, srec.stream[0], goals, q0s, traj, k, N, True)
    row = dict(s_arm=m["s_arm"], norm_success=nm["norm_s_arm"], collision=res["collision"], timeout=res["timeout"], s_joint=m["s_joint"], kappa=m["kappa"],
               n_elig=m["n_elig"], expert_success=em["s_arm"], demo_sha=demo_sha, final_loss=fit["final_loss"], loss_curve=[round(x, 5) for x in fit["loss_curve"]],
               n_params=pol.n_params(), n_pooled_samples=int(len(pooled)), per_arm=ce.arm_counts(a), secs_train=secs_train,
               seed=seed, eval_seed=eseed, demo_seed=seed + rs.DEMO_OFFSET, width=cfg["width"], steps=cfg["steps"], lr=cfg["lr"], eval_eps=o["eval_eps"],
               bar_half=o["bar_half"], T=o["T"], device=o["device"], runner_git_sha=ctx["runner"]["sha"], runner_git_dirty=ctx["runner"]["dirty"],
               runner_torch=torch.__version__, t0=t0_summary(y1, y2), selfcheck_y8_maxdiff=diff, split=split_summary(a["event"], traj))
    if not ctx["smoke"]:
        p = ctx["pub"].get(pub_key(cell))
        row["pair"] = dict(published_found=p is not None,
                           ok=bool(p is not None and all(row[f] == p[f] for f in ("demo_sha", "eval_seed", "seed", "demo_seed", "expert_success", "eval_eps"))))
    arrays = dict(event=np.asarray(a["event"]).astype(np.int8), t_event=np.asarray(a["t_event"]).astype(np.int16), traj=traj.astype(np.float32),
                  y16_pass1=y1.astype(np.float32), y16_pass2=y2.astype(np.float32))
    return row, arrays, pol


def cell_runner(rs, o, cell, ctx):
    """D2 / D3: the runner's compute_group trains and evaluates; its evaluation rollout is intercepted to keep the policy, the first observations and the path."""
    from dpm import narm
    coupling, model, N, k, n, s = cell
    method = method_of(cell)
    if ctx["smoke"]:
        n = 20
    orig, stash = narm.rollout_narm, {}

    def wrapped(policy, n_arms, kk, goals, T=None, q0s=None, record_traj=False):
        if stash:
            return orig(policy, n_arms, kk, goals, T=T, q0s=q0s, record_traj=record_traj)
        srec = ce.StreamRecorder(policy)
        res = orig(srec, n_arms, kk, goals, T=T, q0s=q0s, record_traj=True)
        stash.update(res=res, policy=policy, obs0=srec.stream[0], goals=np.array(goals, float), q0s=None if q0s is None else np.array(q0s, float))
        return res

    narm.rollout_narm = wrapped
    row = None
    try:
        for row, _ in rs.compute_group((o, N, k, n, s, [method])):
            pass
    finally:
        narm.rollout_narm = orig
    if row is None or not stash:
        raise SystemExit(f"no row / no intercepted evaluation for {cell}")
    res, a, traj = stash["res"], stash["res"]["arms"], stash["res"]["traj"]
    keep = ("s_arm", "norm_success", "collision", "timeout", "s_joint", "kappa", "n_elig", "expert_success", "demo_sha", "final_loss", "secs_train", "seed",
            "eval_seed", "demo_seed", "width", "steps", "lr", "eval_eps", "bar_half", "T", "device")
    out = {f: row[f] for f in keep}
    out.update(runner_git_sha=row["git_sha"], runner_git_dirty=row["git_dirty"], runner_torch=row["torch_version"], per_arm=ce.arm_counts(a),
               split=split_summary(a["event"], traj),
               intercept_s_arm_equals_row=bool(abs(float((np.asarray(a["event"]) == 1).mean()) - float(row["s_arm"])) < 1e-12))
    out["verify"] = None if ctx["smoke"] else ce.verify_row(row, ctx["pub"].get(pub_key(cell)))
    if out["verify"] is not None and not out["intercept_s_arm_equals_row"]:
        out["verify"]["ok"] = False
    arrays = dict(event=np.asarray(a["event"]).astype(np.int8), t_event=np.asarray(a["t_event"]).astype(np.int16), traj=traj.astype(np.float32))
    if method == "MIP":
        y1, y2, diff = two_pass_record(stash["policy"], stash["obs0"], stash["goals"], stash["q0s"], traj, k, N, False)
        out.update(t0=t0_summary(y1, y2), selfcheck_y8_maxdiff=diff)
        arrays.update(y16_pass1=y1.astype(np.float32), y16_pass2=y2.astype(np.float32))
    else:
        ed = [v[0] for key, v in rs._expert_cache.items() if key[:5] == (N, k, coupling, row["eval_seed"], row["eval_eps"])]
        if len(ed) != 1:
            raise SystemExit("the expert episodes of the evaluation tasks are not in the runner's cache")
        x = split_summary(np.ones((len(ed[0]), N), np.int8), ed[0].ee_traj)
        out["expert_split"] = dict(n_episodes=x["n_episodes"], n_split=x["n_success_split"], n_split_any=x["n_success_split_any"])
    return out, arrays, stash["policy"]


def run(a):
    cells = plan(a.exp)
    if a.limit:
        cells = cells[:a.limit]
    out_dir = Path(a.out_dir) if a.out_dir else OUT_ROOT
    if a.smoke and str(out_dir.resolve()).startswith(str((ROOT / "results").resolve())):
        print("smoke rows must not be written under results/")
        return 2
    P = tf.preflight(allow_dirty=a.allow_dirty or a.smoke)
    if P:
        print("preflight failed: " + "; ".join(P))
        return 2
    if a.min_avail_gb and not tf.wait_for_memory(a.min_avail_gb, a.mem_wait_min):
        print(f"memory: MemAvailable stayed below {a.min_avail_gb} GB for {a.mem_wait_min} min")
        return 75
    rs = tf.load_runner(WORKTREE)
    rs.init_worker("cpu" if a.smoke else "cuda")
    import torch
    from dpm import provenance as runner_prov
    if not a.smoke and (torch.__version__ != TORCH_REQ or not torch.cuda.is_available()):
        print(f"torch {torch.__version__} / cuda {torch.cuda.is_available()}: need {TORCH_REQ} with CUDA")
        return 2
    mine = tf.prov()
    runner = dict(sha=tf.git("rev-parse", "HEAD", cwd=WORKTREE).strip(),
                  dirty=bool(tf.git("status", "--porcelain", "--", "dpm", "scripts", "tests", "data", "pyproject.toml", cwd=WORKTREE).strip()))
    ctx = dict(smoke=bool(a.smoke), pub={} if a.smoke else load_published(ROOT), runner=runner)
    timing = load_published(ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    fjson = out_dir / f"{a.exp}.jsonl"
    done = {cell_key(r) for r in ce.read_jsonl(fjson)} if fjson.exists() else set()
    t_start, n_new, last_group = time.time(), 0, None
    n_bad = 0
    if fjson.exists():                                              # a failed row stays failed: a resumed job counts it again
        n_bad = sum(1 for r in ce.read_jsonl(fjson) if not row_ok(r))
    if n_bad >= MAX_VERIFY_FAIL:
        print(f"{n_bad} rows in the file already failed their check; ask before going on")
        return 3
    for c in cells:
        coupling, model, N, k, n, s = c
        if c in done:
            continue
        if time.time() - t_start + 0.5 * estimate([c], timing, a.exp) > a.wall_cap:
            print(f"wall cap {a.wall_cap:.0f} s reached after {n_new} new rows; resubmit to resume")
            return 76
        if (coupling, N, k, s) != last_group:
            rs._expert_cache.clear()                                # eval blocks are cached per (N, k, coupling, eval seed)
            last_group = (coupling, N, k, s)
        method = method_of(c)
        f, tok = find_call(coupling, method, N, k, n, s)
        o = make_opts(rs, tok, method, out_dir, a.exp, a.smoke)
        o["prov"] = runner_prov.capture()
        t0 = time.time()
        body, arrays, pol = (cell_d1 if a.exp == "d1" else cell_runner)(rs, o, c, ctx)
        name = f"{model}_{coupling}_N{N}_L{k}_nd{n}_s{s}"
        rec = dict(exp=a.exp, model=model, coupling=coupling, n_arms=N, n_links=k, n_demos=n, seed_idx=s, smoke=bool(a.smoke),
                   call_file=str(f.relative_to(ROOT)), script=dict(git_sha=mine["git_sha"], git_dirty=mine["git_dirty"], argv=mine["argv"]), **body)
        ep = out_dir / f"{a.exp}_eplog" / f"{name}.npz"
        ep.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ep, **arrays)
        rec["eplog"] = file_entry(ep, out_dir)
        ck = out_dir / f"{a.exp}_ckpt" / f"{name}.pt"
        save_ckpt(ck, pol, dict(cell=list(c), smoke=bool(a.smoke), demo_sha=rec["demo_sha"], script_git_sha=mine["git_sha"], runner_git_sha=rec["runner_git_sha"]))
        rec["ckpt"] = file_entry(ck, out_dir)
        rec["secs"] = time.time() - t0
        rs.append_row(str(fjson), rec)
        n_new += 1
        ok = row_ok(rec)
        n_bad += 0 if ok else 1
        print(f"{a.exp} {coupling} {model} N={N} k={k} n={n} s={s}: written ({rec['secs']:.0f} s) check={'smoke' if a.smoke and ok else ('ok' if ok else 'FAILED')}", flush=True)
        if n_bad >= MAX_VERIFY_FAIL:
            print(f"{n_bad} rows failed their check; stopping")
            return 3
    print(f"{a.exp}: finished, {n_new} new rows, {n_bad} failing the check")
    return 0 if n_bad == 0 else 3


def row_ok(r):
    """a row is usable: reproduces / pairs with its published row (not in smoke) and, for MIP and D1, the two-pass self check holds."""
    if "selfcheck_y8_maxdiff" in r and not r["selfcheck_y8_maxdiff"] <= SELFCHECK_TOL:
        return False
    if r.get("smoke"):
        return True
    check = r.get("pair") if r.get("model") == "D1" else r.get("verify")
    return bool(isinstance(check, dict) and check.get("ok") is True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", required=True, choices=["d1", "d2", "d3"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default=None, help="default results/narm/tierD")
    ap.add_argument("--min-avail-gb", type=float, default=0.0)
    ap.add_argument("--mem-wait-min", type=float, default=30.0)
    ap.add_argument("--wall-cap", type=float, default=19800.0, help="seconds; no new cell starts when elapsed + half a cell would pass this (5.5 h)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="CPU, width 64, 60 steps, 20 demos, 6 episodes; no verification; not under results/")
    ap.add_argument("--limit", type=int, default=0, help="only the first LIMIT planned cells (tests)")
    a = ap.parse_args(argv)
    if a.dry_run:
        return dry_run(a.exp)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
