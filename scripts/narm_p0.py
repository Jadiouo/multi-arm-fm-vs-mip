"""P0 (CPU, no training) environment checks for the N-arm testbed, spec .scratch/PLAN_narm_v2.md 7.1, items (a)-(i).
For each configuration instance (C0 x 11, C1 x 4, C1 N=8 descriptive x 2 = 17) prints and writes:
  (a) expert per-arm success >= 0.995, joint >= 0.95 (on the eval-like tasks)
  (b) the t=0 observation cannot predict any arm's side (5-fold CV accuracy of a logistic model on [obs, obs^2] <= 0.55; C1: the common side)
  (c) arms independent: pairwise |r| of goal x, goal y (and side for C0) <= 0.07; C1: all sides identical
  (d) unimodality of each arm's demos (per mode: R^2 > 0.95, bimodality coeff < 0.555, separation > 2)
  (e) measured start spread: ee RMS within rho0 +- 10 %, joint perturbation norm, null-space share
  (f) arm 0 (and, in C0, every arm i) of the N-arm demos equals the first-platform demos for the derived seed, bitwise
  (g) timing: s / demo, s / expert eval, s of a zero-policy latched rollout (MuJoCo cost of one cell), peak RSS (no VRAM: CPU only)
  (h) --run_tests: the (a)-(g) / S4 tests of tests/test_narm.py
  (i) expert s_pair >= 0.97 (C0 without side condition, C1 with it)
Seeds are a P0-only range (demo 220000, eval 120500) disjoint from every range used so far.
Output: results/narm/p0/<tag>.json and <tag>.md (provenance footer on both)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # CPU parallelism <= 2 on the shared machine
    os.environ.setdefault(_v, "2")
import argparse, json, resource, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from dpm import arm, arm_eval, narm, provenance

C0_CONFIGS = [(1, 8), (2, 4), (4, 2), (1, 16), (2, 8), (4, 4), (8, 2), (1, 32), (2, 16), (4, 8), (8, 4)]
C1_CONFIGS = [(2, 8), (4, 4), (2, 16), (4, 8)]
C1_N8 = [(8, 2), (8, 4)]
DEMO_SEED, EVAL_SEED = 220000, 120500


def cv_logistic_accuracy(X, y, folds=5, l2=1.0, iters=8, seed=0):
    """5-fold CV accuracy of an L2 logistic regression (Newton / IRLS) on standardised [X, X^2]. y in {-1,+1}."""
    X = np.asarray(X, float)
    F = np.concatenate([X, X ** 2], 1)
    idx = np.random.default_rng(seed).permutation(len(y))
    parts = np.array_split(idx, folds)
    correct = 0
    for f in range(folds):
        te = parts[f]
        tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        A = np.concatenate([np.ones((len(tr), 1)), (F[tr] - mu) / sd], 1)
        B = np.concatenate([np.ones((len(te), 1)), (F[te] - mu) / sd], 1)
        t = (y[tr] > 0).astype(float)
        w = np.zeros(A.shape[1])
        R = l2 * np.eye(A.shape[1]); R[0, 0] = 0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            H = A.T @ (A * (p * (1 - p))[:, None]) + R
            w = w + np.linalg.solve(H, A.T @ (t - p) - R @ w)
        correct += int((((B @ w) > 0) == (y[te] > 0)).sum())
    return correct / len(y)


def t0_obs(N, k, goals, q0):
    """[M, N(k+4)] observations at t = 0 (what the policy sees first)."""
    env = narm.ArmEnv(k)
    M = len(goals)
    out = np.zeros((M, N * (k + 4)), np.float32)
    for e in range(M):
        for i in range(N):
            out[e, i * (k + 4):(i + 1) * (k + 4)] = env.reset(goals[e, i], None if q0 is None else q0[e, i])
    return out


def r2_goal_q0(ds, i):
    """min over modes of the R^2 of the arm-i joint trajectories regressed on [1, goal, goal^2, g1 g2, q0] (descriptive, jittered demos)."""
    Z = ds.q_traj[:, i].reshape(len(ds), -1)
    modes = ds.sides[:, i]
    out = []
    for m in np.unique(modes):
        idx = modes == m
        g, q0 = ds.goals[idx, i], ds.q0[idx, i]
        X = np.column_stack([np.ones(idx.sum()), g, g ** 2, g[:, :1] * g[:, 1:], q0])
        z = Z[idx]
        beta, *_ = np.linalg.lstsq(X, z, rcond=None)
        res = z - X @ beta
        out.append(1 - (res ** 2).sum() / max(((z - z.mean(0)) ** 2).sum(), 1e-12))
    return float(min(out))


class _Zero:
    def __init__(self, N, k):
        self.N, self.k = N, k

    def sample(self, obs, n=1):
        return np.zeros((len(obs), arm_eval.H_P, self.N * self.k), np.float32)


def check_config(N, k, coupling, a, rho0):
    t_cfg = time.time()
    res = dict(N=N, k=k, D=N * k, coupling=coupling)
    sig = narm.sigma_for_rho(k, rho0)
    res["sigma"] = sig
    # ---- (b)(c)(e): task / start-state sample at the training distribution
    M = a.n_pred
    goals, sides, margins = narm.sample_arm_tasks(M, DEMO_SEED, N, coupling)
    q0 = narm.sample_arm_q0(k, M, DEMO_SEED, N, sig)
    obs0 = t0_obs(N, k, goals, q0)
    accs = []
    for i in range(N if coupling == "C0" else 1):
        accs.append(cv_logistic_accuracy(obs0, sides[:, i].astype(float), seed=i))
    res["b_side_cv_acc_max"] = float(max(accs))
    iu = np.triu_indices(N, 1)
    feats = {"goal_x": goals[..., 0], "goal_y": goals[..., 1]}
    if coupling == "C0":
        feats["side"] = sides.astype(float)
    corr = {nm: (np.abs(np.corrcoef(F.T)[iu]).max() if N > 1 else 0.0) for nm, F in feats.items()}
    res["c_max_abs_corr"] = {nm: float(v) for nm, v in corr.items()}
    res["c_sides_all_equal"] = bool((sides == sides[:, :1]).all())
    res["c_side_balance_arm_means"] = [float(x) for x in sides.mean(0)]
    st = narm.start_spread_stats(k, q0.reshape(-1, k))
    res["e_spread"] = dict(st, rho0=rho0, within_10pct=bool(abs(st["ee_rms"] - rho0) <= 0.1 * rho0), null_frac_expected=(k - 2) / k)
    # ---- (a)(i)(g): expert on eval-like tasks (eval seed), sigma_eval = sigma_train = rho0
    t = time.time()
    ed = narm.generate_demos(N, k, a.eval_eps, EVAL_SEED, coupling, q0_sigma=sig)
    t_exp = time.time() - t
    em = narm.arm_metrics(ed.ok, ed.side_obs, coupling)
    res["a_expert"] = dict(s_arm=em["s_arm"], min_p_arm=min(em["p_arm"]), s_joint=em["s_joint"], s_pair=em["s_pair"], kappa=em["kappa"],
                           pass_arm=bool(min(em["p_arm"]) >= 0.995), pass_joint=bool(em["s_joint"] >= 0.95))
    res["i_expert_s_pair_ok"] = None if em["s_pair"] is None else bool(em["s_pair"] >= 0.97)
    t = time.time()
    zr = narm.rollout_narm(_Zero(N, k), N, k, ed.goals[:a.rollout_eps], q0s=None if ed.q0 is None else ed.q0[:a.rollout_eps])
    t_roll = time.time() - t
    res["g_timing"] = dict(sec_per_demo=t_exp / a.eval_eps, sec_expert_eval=t_exp, sec_zero_rollout=t_roll, rollout_eps=a.rollout_eps,
                           sec_rollout_per_300_eps=t_roll * 300 / a.rollout_eps, mujoco_sec=zr["t_eval_mujoco"])
    # ---- (d): unimodality. The frozen thresholds (R^2 > 0.95 on the goal, BC < 0.555, sep > 2) are defined for demos WITHOUT start jitter
    # (the within-mode manifold is then a function of the goal only); with jitter the start posture adds nuisance variance that the goal
    # regression cannot explain, so the pass flag uses sigma = 0 demos and the jittered demos are reported descriptively, also with q0
    # added to the regression (r2_goal_q0).
    t = time.time()
    d0 = narm.generate_demos(N, k, a.n_uni, DEMO_SEED, coupling, q0_sigma=0.0)
    t_demo = time.time() - t
    dj = narm.generate_demos(N, k, a.n_uni, DEMO_SEED, coupling, q0_sigma=sig)
    uni, unij = [], []
    for i in range(N):
        us = arm.unimodality_stats(d0.arm_demo_set(i))
        uni.append(dict(arm=i, r2_goal_min=min(v["r2_goal"] for v in us.values()), bc_max=max(v["bc_max"] for v in us.values()),
                        sep_min=min(v["sep"] for v in us.values())))
        uj = arm.unimodality_stats(dj.arm_demo_set(i))
        unij.append(dict(arm=i, r2_goal_min=min(v["r2_goal"] for v in uj.values()), bc_max=max(v["bc_max"] for v in uj.values()),
                         sep_min=min(v["sep"] for v in uj.values()), r2_goal_q0_min=r2_goal_q0(dj, i)))
    res["d_unimodality"] = dict(per_arm=uni, n_demos=a.n_uni, demo_success=float(d0.ok.mean()),
                                ok=bool(all(u["r2_goal_min"] > 0.95 and u["bc_max"] < 0.555 and u["sep_min"] > 2 for u in uni)),
                                ok_without_bc=bool(all(u["r2_goal_min"] > 0.95 and u["sep_min"] > 2 for u in uni)),
                                bc_max_over_arms=float(max(u["bc_max"] for u in uni)),
                                jittered_descriptive=unij, demo_success_jittered=float(dj.ok.mean()))
    res["g_timing"]["sec_per_demo_train"] = t_demo / a.n_uni
    # ---- (f): arm 0 (C0: every arm) equals the first-platform demos of the derived seed
    chk = []
    nd = a.n_chk
    nn = narm.generate_demos(N, k, nd, DEMO_SEED, coupling, q0_sigma=sig)
    for i in range(N if coupling == "C0" else 1):
        ref = arm.generate_demos(k, nd, narm.arm_seed(DEMO_SEED, i), "A", q0_sigma=sig)
        chk.append(bool(np.array_equal(ref.q_traj, nn.q_traj[:, i]) and np.array_equal(ref.goals, nn.goals[:, i])
                        and ref.meta["success_rate"] == nn.ok[:, i].mean()))
    res["f_matches_first_platform"] = dict(arms_checked=len(chk), all_equal=bool(all(chk)))
    res["g_rss_mb_peak"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res["secs"] = time.time() - t_cfg
    res["pass_except_bc"] = bool(res["a_expert"]["pass_arm"] and res["a_expert"]["pass_joint"] and res["b_side_cv_acc_max"] <= 0.55
                                 and max(res["c_max_abs_corr"].values()) <= 0.07 and res["d_unimodality"]["ok_without_bc"]
                                 and res["e_spread"]["within_10pct"] and res["f_matches_first_platform"]["all_equal"]
                                 and res["i_expert_s_pair_ok"] in (None, True) and (coupling == "C0" or res["c_sides_all_equal"]))
    res["pass"] = bool(res["a_expert"]["pass_arm"] and res["a_expert"]["pass_joint"] and res["b_side_cv_acc_max"] <= 0.55
                       and max(res["c_max_abs_corr"].values()) <= 0.07 and res["d_unimodality"]["ok"]
                       and res["e_spread"]["within_10pct"] and res["f_matches_first_platform"]["all_equal"]
                       and res["i_expert_s_pair_ok"] in (None, True)
                       and (coupling == "C0" or res["c_sides_all_equal"]))
    return res


def table(rows):
    h = ("| cfg | cpl | D | exp s_arm (min p) | exp joint | exp pair | side-CV | max abs r gx/gy/side | RMS (rho0) | null | unimodal (BC max) | =S1 | s/demo | s/rollout300 | pass |\n"
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        e = r["a_expert"]
        c = r["c_max_abs_corr"]
        f = lambda x: "-" if x is None else f"{x:.3f}"
        h += (f"| {r['N']}x{r['k']} | {r['coupling']} | {r['D']} | {e['s_arm']:.3f} ({e['min_p_arm']:.3f}) | {e['s_joint']:.3f} | {f(e['s_pair'])} | "
              f"{r['b_side_cv_acc_max']:.3f} | {c['goal_x']:.3f}/{c['goal_y']:.3f}/{f(c.get('side'))} | {r['e_spread']['ee_rms']:.4f} | "
              f"{r['e_spread']['null_frac']:.2f} | {'y' if r['d_unimodality']['ok'] else 'N'} ({r['d_unimodality']['bc_max_over_arms']:.3f}) | {'y' if r['f_matches_first_platform']['all_equal'] else 'N'} | "
              f"{r['g_timing']['sec_per_demo']:.4f} | {r['g_timing']['sec_rollout_per_300_eps']:.1f} | {'PASS' if r['pass'] else ('pass-ex-BC' if r['pass_except_bc'] else 'FAIL')} |\n")
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p0_small")
    ap.add_argument("--out", default="results/narm/p0")
    ap.add_argument("--rho0", type=float, default=0.033)
    ap.add_argument("--n_pred", type=int, default=3200, help="tasks for the side-predictability / correlation / spread checks")
    ap.add_argument("--n_uni", type=int, default=3200, help="demos for the unimodality check")
    ap.add_argument("--eval_eps", type=int, default=300, help="expert eval episodes")
    ap.add_argument("--n_chk", type=int, default=20, help="demos for the first-platform equality check (f)")
    ap.add_argument("--rollout_eps", type=int, default=30, help="episodes of the zero-policy timing rollout (scaled to 300)")
    ap.add_argument("--only", default=None, help="comma list of 'C0:NxK' / 'C1:NxK' to run (default: all 17)")
    ap.add_argument("--run_tests", action="store_true")
    a = ap.parse_args()
    arm_eval.set_config(0.16, 60)
    todo = [("C0", n, k) for n, k in C0_CONFIGS] + [("C1", n, k) for n, k in C1_CONFIGS] + [("C1", n, k) for n, k in C1_N8]
    if a.only:
        want = set(a.only.split(","))
        todo = [t for t in todo if f"{t[0]}:{t[1]}x{t[2]}" in want]
    rows = []
    t0 = time.time()
    for cpl, n, k in todo:
        r = check_config(n, k, cpl, a, a.rho0)
        rows.append(r)
        print(f"{cpl} {n}x{k}: exp s_arm {r['a_expert']['s_arm']:.3f} joint {r['a_expert']['s_joint']:.3f} side-CV {r['b_side_cv_acc_max']:.3f} "
              f"corr {max(r['c_max_abs_corr'].values()):.3f} uni {r['d_unimodality']['ok']} rms {r['e_spread']['ee_rms']:.4f} "
              f"=S1 {r['f_matches_first_platform']['all_equal']} {'PASS' if r['pass'] else ('pass-ex-BC' if r['pass_except_bc'] else 'FAIL')} ({r['secs']:.0f}s)", flush=True)
    tests = None
    if a.run_tests:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_narm.py"], cwd=ROOT, capture_output=True, text=True)
        tests = dict(returncode=p.returncode, tail=p.stdout.strip().splitlines()[-3:])
        print("tests:", tests)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(args=vars(a), total_secs=time.time() - t0, tests=tests, seeds=dict(demo=DEMO_SEED, eval=EVAL_SEED))
    prov = provenance.capture()
    (out / f"{a.tag}.json").write_text(json.dumps(dict(meta=meta, provenance=prov, rows=rows), indent=1))
    md = f"# P0 {a.tag}\n\nrho0={a.rho0}, n_pred={a.n_pred}, n_uni={a.n_uni}, eval_eps={a.eval_eps}; total {meta['total_secs']:.0f}s\n\n" + table(rows)
    (out / f"{a.tag}.md").write_text(md + "\n" + provenance.footer() + "\n")
    print(table(rows))
    print(f"total {meta['total_secs']:.0f}s; {sum(r['pass'] for r in rows)}/{len(rows)} configurations pass strictly, "
          f"{sum(r['pass_except_bc'] for r in rows)}/{len(rows)} pass when the bimodality-coefficient criterion is ignored")


if __name__ == "__main__":
    main()
