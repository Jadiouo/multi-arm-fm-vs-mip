"""narm tier C, E1 and E4 (docs/narm/tierC_addendum_6.md): evaluation variants and closed-loop bar-crossing records of RETRAINED main-sweep models.

Nothing here is a new training recipe.  Every model is retrained with the runner's own `compute_group` (pinned worktree .claude/worktrees/narm-run,
tag narm-frozen, 5b1642d) under the options parsed from the call line that produced the published row of the same cell (docs/narm/calls/*.txt), and the
ordinary evaluation of the retrained model is compared with that published row (settings and hashes equal, norm_success / s_arm / collision / timeout equal to
1e-12; final_loss recorded).  A row whose check fails is written with verify.ok = false and the analysis refuses to use it.

  --exp e1  Do the other arms' observations carry what a same-side (C1) MIP uses?  MIP (minmax, width 512, 24,000 steps) on C1 (2,8) (4,4) (2,16) (4,8),
            n in {200, 800}, 12 seeds; the same cells on independent demos (C0), 6 seeds, as the control for the procedure.  One trained model, evaluated
            under three input conditions, target arm by target arm:
              normal   the policy sees what it sees in the ordinary evaluation (checked against the full N-arm rollout);
              shuffle  the other arms' observation blocks are those of another episode at the SAME replanning step (a fixed derangement of the E episodes,
                       Sattolo cycle seeded with the eval seed), taken from the recorded observation stream of the normal rollout;
              frozen   the other arms' observation blocks are held at the episode's own initial observation.
            Only the target arm's action is executed and scored (the arms never interact; the single-arm rollout is `narm.rollout_narm` with n_arms = 1, so
            the latched events are the runner's).  The policy's input is always the full N-arm observation, so the network is queried exactly as in training.
  --exp e4  Where does a closed-loop MIP arm go through the bar?  C0, all 11 configs, MIP n in {800, 3200} and MIP-L (width 1024, 48,000 steps) n = 3200,
            3 seeds.  The runner's `--episode_log` field cross_y is NOT usable for this: rollout_narm records it only while the arm has no latched event, and a
            colliding arm is latched at the first contact, usually at x < 0.80 (front face of the bar), so cross_y of a colliding arm is NaN
            (in the stored (4,4) n = 800 cell: 4 finite values among 361 colliding arms).  Here the rollout is recorded (record_traj, which only writes an array)
            and the contact point is rebuilt from the recorded end-effector path with the runner's own 8-point segment test.

  python scripts/narm_crossarm_eval.py --exp e1 --dry-run
  gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 .venv-gpu/bin/python scripts/narm_crossarm_eval.py --exp e1 --min-avail-gb 9
  python scripts/narm_crossarm_eval.py --exp e1 --smoke --out-dir <scratch>     CPU, 60 steps, a few episodes; checks the plumbing only (no verification)

Resumable (finished cells are skipped).  One JSON line per (coupling, model, N, k, n, seed_idx); episode-level arrays go to <out-dir>/<tag>_eplog/*.npz (git-ignored).
Each row carries the git sha / dirty flag / argv of this script and of the runner.  stdout never carries a result value (counts and flags only).
Exit codes: 0 done | 2 preflight / usage | 3 verification failed (too many rows) | 75 memory wait expired | 76 wall cap reached (resubmit to resume).
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import narm_traj_figure as tf                                     # reuse: pinned-worktree loader, provenance, memory wait, comparison helpers

WORKTREE, RUNNER_SHA, TORCH_REQ = tf.WORKTREE, tf.RUNNER_SHA, tf.TORCH_REQ
CALLS_DIR = ROOT / "docs" / "narm" / "calls"
PUB_DIRS = {"main": ROOT / "results" / "narm" / "main", "c1": ROOT / "results" / "narm" / "c1", "capmatch": ROOT / "results" / "narm" / "capmatch"}
OUT_ROOT = ROOT / "results" / "narm" / "tierC"
C0_CONFIGS = [(1, 8), (2, 4), (4, 2), (1, 16), (2, 8), (4, 4), (8, 2), (1, 32), (2, 16), (4, 8), (8, 4)]
C1_CONFIGS = [(2, 8), (4, 4), (2, 16), (4, 8)]
MODELS = {"MIP": dict(globs=("main_*.txt", "c1_*.txt"), width=512, steps=24000),
          "MIP-L": dict(globs=("capmatch_*.txt",), width=1024, steps=48000)}
BAR_X, BAR_R = 0.80, 0.01
U_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.0625, 1.25, 1.5, 2.0, float("inf"))     # |y| / bar_half; 1.0625 = (0.16 + 0.01) / 0.16, the farthest contact
VARIANTS = ("shuffle", "frozen")
VERIFY_TOL = 1e-12
OUTCOME_VERIFY = ("norm_success", "s_arm", "collision", "timeout")
MAX_VERIFY_FAIL = 2
OVERHEAD_SECS = 90


# ====================================================================== pure logic (numpy only; the unit tests use these)
def derangement(E, seed):
    """Sattolo's algorithm: a uniformly random cyclic permutation of range(E) (one cycle), hence no fixed point.  perm[e] = donor episode of episode e."""
    if E < 2:
        raise ValueError("a derangement needs at least 2 episodes")
    rng = np.random.default_rng(int(seed))
    p = np.arange(E)
    for i in range(E - 1, 0, -1):
        j = int(rng.integers(0, i))                                # 0 <= j < i  (j == i would allow a fixed point)
        p[i], p[j] = p[j], p[i]
    return p


class StreamRecorder:
    """Delegates to the policy and keeps a copy of every observation batch it was asked about (the replanning stream)."""

    def __init__(self, policy):
        self.policy, self.stream = policy, []

    def sample(self, obs, n_samples=1, **kw):
        self.stream.append(np.array(obs, np.float32, copy=True))
        return self.policy.sample(obs, n_samples, **kw)

    def __getattr__(self, name):
        return getattr(self.policy, name)


class MixPolicy:
    """A single-arm view of a trained N-arm policy.  `sample(obs_i)` takes the target arm's CURRENT observation block [E, k+4] (what rollout_narm with
    n_arms = 1 hands over), builds the full N-arm input and returns only the target arm's slice of the chunk, [E, H_p, k].
      normal   other blocks = the recorded stream at this replanning step (identical to the ordinary rollout);
      shuffle  other blocks = the recorded stream of the donor episode perm[e] at this replanning step;
      frozen   other blocks = the episode's own recorded initial observation (replanning step 0).
    The call index is the replanning step; a call beyond the recorded stream raises."""

    def __init__(self, policy, stream, perm, target, n_arms, k, mode):
        if mode not in ("normal", "shuffle", "frozen"):
            raise ValueError(mode)
        self.policy, self.stream, self.perm = policy, stream, np.asarray(perm)
        self.i, self.N, self.k, self.mode, self.j = int(target), int(n_arms), int(k), mode, 0
        self.D = self.k + 4

    def sample(self, obs, n_samples=1, **kw):
        if self.j >= len(self.stream):
            raise RuntimeError("replanning step beyond the recorded observation stream")
        base = self.stream[self.j]
        src = {"normal": base, "shuffle": base[self.perm], "frozen": self.stream[0]}[self.mode]
        full = np.array(src, np.float32, copy=True)
        full[:, self.i * self.D:(self.i + 1) * self.D] = np.asarray(obs, np.float32)
        self.j += 1
        chunk = self.policy.sample(full, n_samples, **kw)
        return chunk[..., self.i * self.k:(self.i + 1) * self.k]


def other_blocks_changed(full_new, full_ref, target, k):
    """(target block identical, some other block different) for two [E, N*(k+4)] input arrays - used by the tests and by the run-time self check."""
    D = k + 4
    t = slice(target * D, (target + 1) * D)
    same_target = bool(np.array_equal(full_new[:, t], full_ref[:, t]))
    mask = np.ones(full_new.shape[1], bool)
    mask[t] = False
    return same_target, bool((full_new[:, mask] != full_ref[:, mask]).any())


def donor_side_match(sides, perm, target):
    """[E] share of the donor episode's OTHER arms whose commanded side equals the target arm's own commanded side in this episode.
    C1: 0 or 1 (all arms share the side).  C0: a fraction (reported, not used in a rule)."""
    sides = np.asarray(sides)
    E, N = sides.shape
    others = [j for j in range(N) if j != target]
    if not others:
        return np.full(E, np.nan)
    return np.mean([sides[np.asarray(perm), j] == sides[:, target] for j in others], axis=0)


def bar_dist_np(p, bar_half):
    """distance of points [...,2] to the bar segment minus its half thickness (the same formula as dpm.arm.bar_dist, with the bar half length explicit)."""
    p = np.asarray(p, float)
    cy = np.clip(p[..., 1], -bar_half, bar_half)
    return np.hypot(p[..., 0] - BAR_X, p[..., 1] - cy) - BAR_R


def first_contact(p0, p1, bar_half, k=8):
    """first of the k interpolation points of the segment p0 -> p1 (arm_eval.segment_hits_bar uses the same points) that is inside the bar; None if none is."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0, 1, k + 1)[1:, None]
    pts = p0[None] + t * (p1 - p0)[None]
    hit = np.flatnonzero(bar_dist_np(pts, bar_half) < 0)
    return None if hit.size == 0 else pts[hit[0]]


def plane_crossing(traj, bar_half=None):
    """y where the recorded path first reaches x >= BAR_X (linear interpolation inside that step, the runner's own rule), NaN if it never does.
    traj [E, N, T+1, 2].  The path is the policy's closed-loop path whether or not the arm has already touched the bar (the bar acts on nothing)."""
    traj = np.asarray(traj, float)
    E, N, T1, _ = traj.shape
    out = np.full((E, N), np.nan)
    x1 = traj[:, :, 1:, 0]
    reached = x1 >= BAR_X
    first = np.where(reached.any(-1), reached.argmax(-1), -1)
    for e in range(E):
        for i in range(N):
            j = first[e, i]
            if j >= 0:
                p0, p1 = traj[e, i, j], traj[e, i, j + 1]
                w = (BAR_X - p0[0]) / max(p1[0] - p0[0], 1e-12)
                out[e, i] = p0[1] + w * (p1[1] - p0[1])
    return out


def contact_points(traj, event, t_event, bar_half):
    """per colliding arm (event == 2): (x, y) of the first contact point rebuilt from the recorded path; NaN rows where nothing was found (should not occur).
    Returns xy [E, N, 2] (NaN for non-colliding arms)."""
    traj, event, t_event = np.asarray(traj, float), np.asarray(event), np.asarray(t_event)
    E, N = event.shape
    out = np.full((E, N, 2), np.nan)
    for e in range(E):
        for i in range(N):
            if event[e, i] == 2:
                te = int(t_event[e, i])
                c = first_contact(traj[e, i, te], traj[e, i, te + 1], bar_half)
                if c is not None:
                    out[e, i] = c
    return out


def u_hist(u):
    """counts of u = |y| / bar_half in U_EDGES (right-open bins, the last one open to +inf); NaN not counted."""
    u = np.asarray(u, float)
    u = u[np.isfinite(u)]
    idx = np.clip(np.searchsorted(np.asarray(U_EDGES[:-1]), u, side="right") - 1, 0, len(U_EDGES) - 2)
    return np.bincount(idx, minlength=len(U_EDGES) - 1).astype(int).tolist()


def arm_counts(arms):
    """per-arm shares and side counts from the `arms` dict of rollout_narm (arrays [E, N])."""
    ev = np.asarray(arms["event"])
    sd = np.asarray(arms["side"])
    return dict(success=[float((ev[:, i] == 1).mean()) for i in range(ev.shape[1])],
                collision=[float((ev[:, i] == 2).mean()) for i in range(ev.shape[1])],
                timeout=[float((ev[:, i] == 0).mean()) for i in range(ev.shape[1])],
                n_side_plus=[int((sd[:, i] == 1).sum()) for i in range(ev.shape[1])],
                n_side_minus=[int((sd[:, i] == -1).sum()) for i in range(ev.shape[1])],
                n_side_none=[int((sd[:, i] == 0).sum()) for i in range(ev.shape[1])])


def eval_variants(rollout, policy, stream, perm, goals, q0s, k, variants=VARIANTS, T=None):
    """per variant, per target arm: the `arms` dict of the single-arm rollout.  `rollout` is the ORIGINAL narm.rollout_narm."""
    N = goals.shape[1]
    out = {}
    for v in variants:
        per_arm = []
        for i in range(N):
            mp = MixPolicy(policy, stream, perm, i, N, k, v)
            res = rollout(mp, 1, k, goals[:, i:i + 1], T=T, q0s=None if q0s is None else q0s[:, i:i + 1])
            per_arm.append(res["arms"])
        out[v] = per_arm
    return out


def agree_counts(arms_per_arm, match, normal_events):
    """C1 stratification of the shuffle variant, per target arm: episodes whose donor episode has the same commanded side (agree) or the other side (conflict;
    C1 sides are shared by all arms of an episode, so match is 0 or 1) and the successes of the SAME episodes under the shuffle and under the normal evaluation.
    normal_events [E, N] = the full rollout's events (1 = success)."""
    out = []
    ne = np.asarray(normal_events)
    for i, a in enumerate(arms_per_arm):
        sh = np.asarray(a["event"])[:, 0] == 1
        nm = ne[:, i] == 1
        m = np.asarray(match[i])
        ag, cf = m == 1.0, m == 0.0
        out.append(dict(n_agree=int(ag.sum()), succ_agree=int(sh[ag].sum()), succ_agree_normal=int(nm[ag].sum()),
                        n_conflict=int(cf.sum()), succ_conflict=int(sh[cf].sum()), succ_conflict_normal=int(nm[cf].sum()),
                        n_mixed=int((~ag & ~cf).sum())))
    return out


# ====================================================================== published rows / settings
def read_jsonl(p):
    with open(p) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def model_label(r):
    if r.get("method") != "MIP":
        return r.get("method")
    for lab, m in MODELS.items():
        if r.get("width") == m["width"] and r.get("steps") == m["steps"]:
            return lab
    return "MIP?"


def load_published(root=ROOT):
    """{(coupling, label, N, k, n, seed_idx): row} for MIP (main, c1) and MIP-L (capmatch)."""
    out = {}
    for fam in ("main", "c1", "capmatch"):
        d = Path(root) / "results" / "narm" / fam
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.jsonl")):
            for r in read_jsonl(p):
                lab = model_label(r)
                if lab in MODELS:
                    out[(r["coupling"], lab, r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])] = r
    return out


def find_call(label, coupling, N, k, n, s, calls_dir=CALLS_DIR):
    """(file, tokens) of the single call line of the published sweep that produced this cell and model."""
    hits = []
    for g in MODELS[label]["globs"]:
        for f in sorted(Path(calls_dir).glob(g)):
            for ln in f.read_text().splitlines():
                if not ln.strip() or ln.lstrip().startswith("#"):
                    continue
                tok = ln.split()
                kv = {tok[i]: tok[i + 1] for i in range(len(tok) - 1) if tok[i].startswith("--")}
                cfgs = {tuple(int(x) for x in c.split("x")) for c in kv.get("--configs", "").split(",") if c}
                s0, ns = int(kv.get("--seed_start", 0)), int(kv.get("--seeds", 0))
                if (kv.get("--coupling") == coupling and (N, k) in cfgs and s0 <= s < s0 + ns and str(n) in kv.get("--n_demos", "").split(",")
                        and "MIP" in kv.get("--methods", "").split(",")):
                    if label == "MIP-L" and f"MIP:act_norm=minmax,width={MODELS[label]['width']},steps={MODELS[label]['steps']}" not in " ".join(tok):
                        continue
                    hits.append((f, tok))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one call line for {(label, coupling, N, k, n, s)}, found {len(hits)}")
    return hits[0]


def make_opts(rs, tokens, out_dir, tag, smoke=False):
    """the runner's options of the call line, only the model list, extras, workers and outputs changed (the cell comes with compute_group's job tuple)."""
    o = vars(rs.parse(list(tokens)))
    o["methods"] = "MIP"
    o["method_cfg"] = [c for c in o["method_cfg"] if c.startswith("MIP:")]
    o.update(extra_eval="", mmd=False, workers=1, out=str(out_dir), tag=tag, episode_log=False)
    if smoke:
        o.update(method_cfg=["MIP:act_norm=minmax,width=64,steps=60"], eval_eps=6, probe_n=20, device="cpu")
    return o


def verify_row(new, pub):
    """compare the retrained row with the published row of the same cell (no value is printed)."""
    if pub is None:
        return dict(ok=False, published_found=False)
    s_ok = tf.compare_settings(new, pub, tf.SETTING_FIELDS + ("n_chunks", "n_params", "demo_sha", "expert_success"))
    d = {k: abs(float(new[k]) - float(pub[k])) for k in OUTCOME_VERIFY}
    ok = all(s_ok.values()) and all(v <= VERIFY_TOL for v in d.values())
    return dict(ok=bool(ok), published_found=True, settings_equal=s_ok, settings_all_equal=bool(all(s_ok.values())), abs_diff=d,
                final_loss_abs_diff=abs(float(new["final_loss"]) - float(pub["final_loss"])), tol=VERIFY_TOL)


# ====================================================================== plan
def plan(exp):
    """ordered list of cells (coupling, label, N, k, n, seed_idx).  Order: the cells that share one expert evaluation block (N, k, seed) are adjacent."""
    cells = []
    if exp == "e1":
        for coupling, S in (("C1", 12), ("C0", 6)):
            for (N, k) in C1_CONFIGS:
                for s in range(S):
                    for n in (200, 800):
                        cells.append((coupling, "MIP", N, k, n, s))
    elif exp == "e4":
        for (N, k) in C0_CONFIGS:
            for s in range(3):
                for lab, n in (("MIP", 800), ("MIP", 3200), ("MIP-L", 3200)):
                    cells.append(("C0", lab, N, k, n, s))
    else:
        raise SystemExit(f"unknown --exp {exp!r}")
    return cells


def cell_key(r):
    return (r["coupling"], r["model"], r["n_arms"], r["n_links"], r["n_demos"], r["seed_idx"])


def estimate(cells, pub, exp):
    """seconds from the timing fields of the published rows (no outcome field): train + eval + probes x 0.8 (a single process alone is faster than the
    2-worker sweep: 44 vs 53-62 s for MIP in the traj figure run) + the variant rollouts (E1: about 2 x the published full-rollout time) + demo generation."""
    tot = 0.0
    for c in cells:
        r = pub.get(c)
        if r is None:
            continue
        base = 0.8 * (r["secs_train"] + r["secs_eval"] + r["secs_probe"] + r["secs_probe16"]) + r["secs_demo"]
        extra = 2.0 * r["secs_eval"] if exp == "e1" else 0.0
        tot += base + extra
    return tot + OVERHEAD_SECS


# ====================================================================== the run
def dry_run(exp, out=print):
    cells = plan(exp)
    pub = load_published(ROOT)
    rs = tf.load_runner(WORKTREE)
    out(f"DRY RUN {exp}: nothing is trained, no GPU is touched, no outcome field of any published row is read (only timing fields and existence)")
    miss, bad = [], []
    for c in cells:
        coupling, lab, N, k, n, s = c
        if c not in pub:
            miss.append(c)
            continue
        f, tok = find_call(lab, coupling, N, k, n, s)
        o = make_opts(rs, tok, "x", "x")
        seed, eseed = o["train_base"] + s, o["eval_base"] + s
        cfg = rs.method_cfgs(o, ["MIP"])["MIP"]
        sig_tr, sig_ev = rs.sigmas(o, k)
        d = dict(method="MIP", n_arms=N, n_links=k, n_demos=n, seed_idx=s, coupling=coupling, seed=seed, eval_seed=eseed, demo_seed=seed + rs.DEMO_OFFSET,
                 act_norm=cfg["act_norm"], width=cfg["width"], steps=cfg["steps"], lr=cfg["lr"], sample_steps=cfg["sample_steps"], sigma_train=sig_tr,
                 sigma_eval=sig_ev, rho_train=o["rho_train"], rho_eval=o["rho_eval"], bar_half=o["bar_half"], T=o["T"], eval_eps=o["eval_eps"],
                 probe_n=o["probe_n"], device=o["device"], train_seed_offset=int(o.get("train_seed_offset", 0)), arm_perm=o.get("arm_perm", "none"))
        diff = [k_ for k_, v in tf.compare_settings(d, pub[c], tf.DERIVED_FIELDS).items() if not v]
        if diff:
            bad.append((c, diff))
    out(f"cells planned: {len(cells)}; with a published row and a unique call line: {len(cells) - len(miss)}; missing published row: {len(miss)}; "
        f"derived settings differing from the published row: {len(bad)}")
    for c in miss[:5]:
        out(f"  missing: {c}")
    for c, d in bad[:5]:
        out(f"  differs: {c} {d}")
    by_model = {}
    for c in cells:
        by_model[(c[0], c[1], c[4])] = by_model.get((c[0], c[1], c[4]), 0) + 1
    for k_, v in sorted(by_model.items()):
        out(f"  {k_[0]} {k_[1]} n={k_[2]}: {v} cells")
    secs = estimate(cells, pub, exp)
    out(f"estimate: one process, {secs / 3600:.2f} h (upper {2 * secs / 3600:.2f} h); VRAM <= 2 GB; RAM about 4.5 GB; start threshold MemAvailable >= 9 GB (= use + 3 GB)")
    return 0 if not miss and not bad else 2


def run(a):
    cells = plan(a.exp)
    if a.limit:
        cells = cells[:a.limit]
    tag = a.tag or a.exp
    out_dir = Path(a.out_dir) if a.out_dir else OUT_ROOT / a.exp
    if a.smoke and str(Path(out_dir).resolve()).startswith(str(OUT_ROOT.resolve())):
        print("smoke rows must not be written under results/narm/tierC")
        return 2
    P = tf.preflight(allow_dirty=a.allow_dirty or a.smoke)
    if P:
        print("preflight failed: " + "; ".join(P))
        return 2
    if a.min_avail_gb and not tf.wait_for_memory(a.min_avail_gb, a.mem_wait_min):
        print(f"memory: MemAvailable stayed below {a.min_avail_gb} GB for {a.mem_wait_min} min")
        return 75
    rs = tf.load_runner(WORKTREE)
    device = "cpu" if a.smoke else "cuda"
    rs.init_worker(device)
    import torch
    from dpm import arm, narm, provenance as runner_prov
    if not a.smoke and (torch.__version__ != TORCH_REQ or not torch.cuda.is_available()):
        print(f"torch {torch.__version__} / cuda {torch.cuda.is_available()}: need {TORCH_REQ} with CUDA")
        return 2
    pub = {} if a.smoke else load_published(ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    fjson = out_dir / f"{tag}.jsonl"
    done = set(cell_key(r) for r in read_jsonl(fjson)) if fjson.exists() else set()
    mine = tf.prov()
    t_start, n_new, n_bad, last_group = time.time(), 0, 0, None
    orig = narm.rollout_narm
    stash = {}

    def wrapped(policy, n_arms, k, goals, T=None, q0s=None, record_traj=False):
        if stash.get("calls"):                                          # only the first (ordinary) evaluation is intercepted
            return orig(policy, n_arms, k, goals, T=T, q0s=q0s, record_traj=record_traj)
        stash["calls"] = 1
        rec = StreamRecorder(policy)
        res = orig(rec, n_arms, k, goals, T=T, q0s=q0s, record_traj=(a.exp == "e4"))
        stash.update(res=res, stream=rec.stream, goals=np.array(goals, float), q0s=None if q0s is None else np.array(q0s, float), N=n_arms, k=k, T=T)
        if a.exp == "e1":
            E = len(goals)
            perm = derangement(E, stash["eval_seed"])
            stash["perm"] = perm
            stash["variants"] = eval_variants(orig, policy, rec.stream, perm, np.asarray(goals, float), q0s, k, VARIANTS, T)
            stash["selfcheck"] = {}
            for i in sorted({0, n_arms - 1}):
                r1 = orig(MixPolicy(policy, rec.stream, perm, i, n_arms, k, "normal"), 1, k, np.asarray(goals, float)[:, i:i + 1], T=T,
                          q0s=None if q0s is None else q0s[:, i:i + 1])["arms"]
                stash["selfcheck"][i] = all(np.array_equal(np.asarray(r1[f])[:, 0], np.asarray(res["arms"][f])[:, i]) for f in ("event", "t_event", "side"))
                stash["selfcheck"][i] &= bool(np.array_equal(np.nan_to_num(np.asarray(r1["cross_y"])[:, 0], nan=9e9), np.nan_to_num(np.asarray(res["arms"]["cross_y"])[:, i], nan=9e9)))
        return res

    narm.rollout_narm = wrapped
    try:
        for c in cells:
            coupling, lab, N, k, n, s = c
            key = (coupling, lab, N, k, n, s)
            if key in done:
                continue
            if time.time() - t_start + 0.5 * estimate([c], pub, a.exp) > a.wall_cap:
                print(f"wall cap {a.wall_cap:.0f} s reached after {n_new} new rows; resubmit to resume")
                return 76
            grp = (coupling, N, k, s)
            if last_group is not None and grp != last_group:
                rs._expert_cache.clear()                                # eval blocks are cached per (N, k, eval seed); keep memory flat
            last_group = grp
            f, tok = find_call(lab, coupling, N, k, n, s)
            o = make_opts(rs, tok, out_dir, tag, a.smoke)
            o["prov"] = runner_prov.capture()
            stash.clear()
            stash["eval_seed"] = o["eval_base"] + s
            t0 = time.time()
            row = None
            for row, _ in rs.compute_group((o, N, k, n, s, ["MIP"])):
                pass
            if row is None or "res" not in stash:
                print(f"no row / no intercepted evaluation for {key}")
                return 2
            res, arms = stash["res"], stash["res"]["arms"]
            rec = dict(exp=a.exp, tag=tag, model=lab, coupling=coupling, n_arms=N, n_links=k, n_demos=n, seed_idx=s, smoke=bool(a.smoke),
                       call_file=str(f.relative_to(ROOT)), expert_success=row["expert_success"], norm_success_full=row["norm_success"], final_loss=row["final_loss"],
                       width=row["width"], steps=row["steps"], lr=row["lr"], seed=row["seed"], eval_seed=row["eval_seed"], demo_seed=row["demo_seed"],
                       demo_sha=row["demo_sha"], eval_eps=row["eval_eps"], bar_half=row["bar_half"], T=row["T"],
                       full=dict(success=row["s_arm"], collision=row["collision"], timeout=row["timeout"], per_arm=arm_counts(arms)),
                       runner_git_sha=row["git_sha"], runner_git_dirty=row["git_dirty"], runner_torch=row["torch_version"], device=row["device"],
                       script=dict(git_sha=mine["git_sha"], git_dirty=mine["git_dirty"], argv=mine["argv"]), secs=time.time() - t0, secs_train=row["secs_train"])
            rec["verify"] = None if a.smoke else verify_row(row, pub.get(key))
            rec["intercept_s_arm_equals_row"] = bool(abs(float((np.asarray(arms["event"]) == 1).mean()) - float(row["s_arm"])) < 1e-12)
            if rec["verify"] is not None and not rec["intercept_s_arm_equals_row"]:
                rec["verify"]["ok"] = False                           # the intercepted rollout is not the row's own evaluation
            arrays = {}
            if a.exp == "e1":
                _, sides, _ = narm.sample_arm_tasks(row["eval_eps"], row["eval_seed"], N, coupling)
                perm = stash["perm"]
                rec["perm_seed"] = int(row["eval_seed"])
                rec["perm_fixed_points"] = int((perm == np.arange(len(perm))).sum())
                rec["selfcheck_normal_single_arm_equals_full"] = {str(i): bool(v) for i, v in stash["selfcheck"].items()}
                rec["variants"] = {v: arm_counts_single(stash["variants"][v]) for v in VARIANTS}
                if coupling == "C1":
                    match = [donor_side_match(sides, perm, i) for i in range(N)]
                    rec["shuffle_donor_agree"] = agree_counts(stash["variants"]["shuffle"], match, arms["event"])
                for v in VARIANTS:
                    arrays[f"{v}_event"] = np.stack([np.asarray(x["event"])[:, 0] for x in stash["variants"][v]]).astype(np.int8)
                    arrays[f"{v}_cross_y"] = np.stack([np.asarray(x["cross_y"])[:, 0] for x in stash["variants"][v]]).astype(np.float32)
                arrays["full_event"] = np.asarray(arms["event"]).T.astype(np.int8)
            else:
                traj = res["traj"]
                h = float(row["bar_half"])
                ev, te = np.asarray(arms["event"]), np.asarray(arms["t_event"])
                cp = contact_points(traj, ev, te, h)
                yp = plane_crossing(traj)
                col = ev == 2
                u_c = np.abs(cp[..., 1]) / h
                u_p = np.abs(yp) / h
                rec["n_arm_episodes"] = int(ev.size)
                rec["n_collision"] = int(col.sum())
                rec["n_collision_contact_missing"] = int((col & ~np.isfinite(cp[..., 1])).sum())
                rec["u_contact"] = [round(float(x), 5) for x in u_c[col & np.isfinite(u_c)]]
                rec["x_contact_mean"] = float(np.nanmean(cp[..., 0][col])) if col.any() else None
                rec["u_edges"] = [x if math.isfinite(x) else None for x in U_EDGES]
                rec["hist_contact"] = u_hist(u_c[col])
                rec["hist_plane"] = {nm: u_hist(u_p[m]) for nm, m in (("collision", col), ("success", ev == 1), ("timeout", ev == 0))}
                rec["never_reach_plane"] = {nm: int((~np.isfinite(yp) & m).sum()) for nm, m in (("collision", col), ("success", ev == 1), ("timeout", ev == 0))}
                rec["runner_cross_y_finite_among_collisions"] = int((np.isfinite(arms["cross_y"]) & col).sum())
                arrays.update(event=ev.astype(np.int8), t_event=te.astype(np.int16), contact_xy=cp.astype(np.float32), plane_y=yp.astype(np.float32),
                              runner_cross_y=np.asarray(arms["cross_y"]).astype(np.float32))
            if arrays:
                ep = out_dir / f"{tag}_eplog" / f"{lab}_{coupling}_N{N}_L{k}_nd{n}_s{s}.npz"
                ep.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(ep, **arrays)
                rec["eplog"] = dict(path=str(ep.relative_to(out_dir)), sha256=hashlib.sha256(ep.read_bytes()).hexdigest())
            rs.append_row(str(fjson), rec)
            n_new += 1
            ok = a.smoke or rec["verify"]["ok"]
            n_bad += 0 if ok else 1
            print(f"{tag} {coupling} {lab} N={N} k={k} n={n} s={s}: written ({rec['secs']:.0f} s) verify={'smoke' if a.smoke else ('ok' if ok else 'FAILED')}", flush=True)
            if n_bad >= MAX_VERIFY_FAIL:
                print(f"{n_bad} rows failed the check against the published rows; stopping (the environment does not reproduce the published models)")
                return 3
    finally:
        narm.rollout_narm = orig
    print(f"{tag}: finished, {n_new} new rows, {n_bad} failing the check")
    return 0 if n_bad == 0 else 3


def arm_counts_single(per_arm):
    """per target arm: the share counts of its single-arm rollout (list over arms of the same dict arm_counts would give for N = 1)."""
    keys = ("success", "collision", "timeout", "n_side_plus", "n_side_minus", "n_side_none")
    parts = [arm_counts(x) for x in per_arm]
    return {k_: [p[k_][0] for p in parts] for k_ in keys}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", required=True, choices=["e1", "e4"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default=None, help="default results/narm/tierC/<exp>")
    ap.add_argument("--tag", default=None, help="default <exp>")
    ap.add_argument("--min-avail-gb", type=float, default=0.0)
    ap.add_argument("--mem-wait-min", type=float, default=30.0)
    ap.add_argument("--wall-cap", type=float, default=19800.0, help="seconds; no new cell starts when elapsed + half a cell would pass this (5.5 h)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="CPU, width 64, 60 steps, 6 episodes; no verification; not under results/narm/tierC")
    ap.add_argument("--limit", type=int, default=0, help="only the first LIMIT planned cells (tests)")
    a = ap.parse_args(argv)
    if a.dry_run:
        return dry_run(a.exp)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
