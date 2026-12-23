import numpy as np
import pytest

from dpm import arm
from dpm.arm import ArmEnv, generate_demos, unimodality_stats, fk, sample_tasks, SEED_BASE, JLIM, GOAL_TOL

NS = (2, 3, 5, 8, 12, 20)
SEED = SEED_BASE + 1000


@pytest.fixture(scope="module")
def demos():
    return {n: generate_demos(n, 40, SEED, sweep="A") for n in NS}


@pytest.mark.parametrize("n", NS)
def test_fk_matches_mujoco_site(n):
    rng = np.random.default_rng(SEED + n)
    env = ArmEnv(n)
    for _ in range(10):
        q = rng.uniform(-1.5, 1.5, n)
        env.reset([0.9, 0.0], q0=q)
        assert np.allclose(env.ee(), fk(q), atol=1e-9)
        assert np.allclose(env.jac_mj(), arm.jac(q), atol=1e-9)
    # total arm length is 1
    assert np.isclose(np.linalg.norm(fk(np.zeros(n))), 1.0)


@pytest.mark.parametrize("n", NS)
def test_ik_demos_reach_goal(demos, n):
    ds = demos[n]
    err = np.linalg.norm(ds.ee_traj[:, -1] - ds.goals, axis=1)
    assert (err < GOAL_TOL).all()
    assert ds.meta["success_rate"] == 1.0
    assert ds.meta["min_obstacle_dist_ee"] > 0
    for k in ("jerk_ee_mean", "jerk_joint_mean", "min_obstacle_dist_links", "gen_seconds", "max_joint_step"):
        assert k in ds.meta


@pytest.mark.parametrize("n", NS)
def test_mode_labels_balanced_and_match_geometry(demos, n):
    ds = demos[n]
    modes = np.array([e.mode for e in ds.episodes])
    assert set(modes) == {-1, 1} and abs((modes == 1).sum() - (modes == -1).sum()) <= 1
    for e, X in zip(ds.episodes, ds.ee_traj):
        assert arm.side_of(X) == e.mode


def test_goal_distribution_identical_across_n(demos):
    g0 = demos[2].goals
    for n in NS:
        assert np.array_equal(demos[n].goals, g0)
        assert np.allclose(demos[n].episodes[0].obs[0, -2:], g0[0], atol=1e-6)   # goal part of obs
    assert (g0 >= arm.GOAL_LO).all() and (g0 <= arm.GOAL_HI).all()
    # different seeds, same distribution: two-sample KS on both goal coordinates
    from scipy.stats import ks_2samp
    a = sample_tasks(400, SEED + 1)[0]
    b = sample_tasks(400, SEED + 2)[0]
    for d in range(2):
        assert ks_2samp(a[:, d], b[:, d]).pvalue > 0.01


@pytest.mark.parametrize("n", NS)
def test_joint_limits_and_action_range(demos, n):
    ds = demos[n]
    assert np.abs(ds.q_traj).max() <= JLIM + 1e-6
    assert ds.meta["joint_limit_violation"] == 0.0
    acts = np.concatenate([e.act for e in ds.episodes])
    assert np.abs(acts).max() <= 1.0 + 1e-6 and acts.shape[1] == n


@pytest.mark.parametrize("n", NS)
def test_within_mode_joint_trajectories_unimodal(demos, n):
    u = unimodality_stats(demos[n])
    assert set(u) == {-1, 1}                       # exactly 2 modes regardless of n
    for m, s in u.items():
        assert s["r2_goal"] > 0.95                 # one smooth goal->trajectory manifold (single posture branch)
        assert s["bc_max"] < 0.555                 # no second cluster among top residual PCs
        assert s["sep"] > 2.0 and s["resid_ratio"] < 0.1


def test_unimodality_statistic_detects_posture_modes():
    """Sweep B has extra posture classes; the statistic must flag them (a sanity check of the check)."""
    ds = generate_demos(8, 60, SEED, sweep="B")
    assert len(set(e.mode for e in ds.episodes)) > 2
    # modes are split by posture class in B, so lump by side only and the within-side r2/bc must degrade
    lumped = arm.ArmDemoSet([arm.Episode(e.obs, e.act, mode=int(np.sign(e.mode))) for e in ds.episodes], ds.meta,
                            ds.q_traj, ds.ee_traj, ds.goals)
    ul = unimodality_stats(lumped)
    assert min(s["r2_goal"] for s in ul.values()) < 0.9


def test_chunk_dataset_compat_and_determinism():
    ds = generate_demos(5, 4, SEED, sweep="A")
    ch = ds.chunks(16)
    assert ch.obs.shape == (4 * arm.T_STEPS, 5 + 4) and ch.act.shape == (4 * arm.T_STEPS, 16, 5)
    ds2 = generate_demos(5, 4, SEED, sweep="A")
    assert np.array_equal(ds.episodes[0].act, ds2.episodes[0].act)
