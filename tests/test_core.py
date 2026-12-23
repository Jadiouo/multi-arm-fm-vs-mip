import numpy as np
import torch
from dpm.normalize import ActionNormalizer, ObsNormalizer
from dpm.policies import ddpm_schedule, q_sample, POLICIES
from dpm.data import ChunkDataset, make_chunk_dataset
from dpm import nav


def test_normalizers_invertible():
    rng = np.random.default_rng(0)
    a = rng.uniform(-3, 5, (50, 16, 2)).astype(np.float32)
    an = ActionNormalizer.fit(a)
    z = an.encode(a)
    assert z.min() >= -1 - 1e-5 and z.max() <= 1 + 1e-5
    np.testing.assert_allclose(an.decode(z), a, atol=1e-5)
    o = rng.normal(3, 2, (50, 4)).astype(np.float32)
    on = ObsNormalizer.fit(o)
    np.testing.assert_allclose(on.decode(on.encode(o)), o, atol=1e-5)
    np.testing.assert_allclose(on.encode(o).mean(0), 0, atol=1e-5)


def test_ddpm_closed_form():
    _, alphas, abar = ddpm_schedule(100)
    x0 = torch.randn(5, 8)
    eps = torch.randn(5, 8)
    k = torch.tensor([0, 10, 50, 99, 3])
    got = q_sample(x0, k, eps, abar)
    # iterative forward process with the same noise realisation is not equal; check the closed form
    # directly and the marginal variance of x_k: Var = abar + (1-abar) when x0 has unit variance.
    for i in range(5):
        ab = torch.prod(alphas[: k[i] + 1])
        exp = ab.sqrt() * x0[i] + (1 - ab).sqrt() * eps[i]
        torch.testing.assert_close(got[i], exp)
    big = q_sample(torch.zeros(20000, 1), torch.full((20000,), 99), torch.randn(20000, 1), abar)
    assert abs(big.std() - (1 - abar[99]).sqrt()) < 0.03
    assert abar[99] < 1e-3  # terminal state is ~pure noise


def _toy_ds(n=64, H=16, D=2):
    rng = np.random.default_rng(1)
    return ChunkDataset(rng.normal(size=(n, 4)).astype(np.float32),
                        rng.uniform(-1, 1, (n, H, D)).astype(np.float32))


def test_sample_shapes_all_policies():
    ds = _toy_ds()
    for name, cls in POLICIES.items():
        p = cls(steps=3, batch=16, hidden=32, depth=2, seed=100000)
        p.fit(ds)
        o = ds.obs[:5]
        assert p.sample(o).shape == (5, 16, 2), name
        assert p.sample(o, n_samples=3).shape == (5, 3, 16, 2), name
        assert np.abs(p.sample(o)).max() <= 1.0 + 1e-5
        assert p.n_params() > 0


def test_param_counts_equal():
    ds = _toy_ds()
    counts = set()
    for name, cls in POLICIES.items():
        if name == "HT-Policy":        # + scalar scale head (hidden + 1 params); checked in tests/test_ht_policy.py
            continue
        p = cls(steps=1, batch=8, seed=100000)
        p.fit(ds)
        counts.add(p.n_params())
    assert len(counts) == 1


def test_mode_function_handmade():
    xs = np.linspace(0, 6, 61)
    up = np.stack([xs, 1.3 * np.exp(-((xs - 3) ** 2))], -1)
    down = up * np.array([1, -1])
    short = np.stack([np.linspace(0, 2, 10), np.zeros(10)], -1)  # never crosses x=3
    assert nav.mode_of_trajectory(up) == 1
    assert nav.mode_of_trajectory(down) == -1
    assert nav.mode_of_trajectory(short) == 0
    assert not nav.mode_switched(up) and not nav.mode_switched(down)
    flip = np.stack([xs, 1.0 * np.sin((xs - 2) * 3)], -1)
    assert nav.mode_switched(flip)


def test_demos_are_bimodal_and_safe():
    eps = nav.make_demos(40, seed=100000)
    modes = [nav.mode_of_trajectory(np.vstack([e.obs[:, :2]])) for e in eps]
    assert [m for m in modes] == [e.mode for e in eps]
    for e in eps:
        assert (np.linalg.norm(e.obs[:, :2] - nav.OBST, axis=-1) >= nav.R).all()
    ds = make_chunk_dataset(eps, 16)
    assert ds.act.shape[1:] == (16, 2)


def _oracle_policy(points, schedule, T=50, ddim=25):
    """DDPMPolicy whose network is the exact eps-predictor for a discrete uniform data distribution.
    Posterior mean E[x0|x_k] = sum_i w_i p_i, w_i ~ exp(-|x - sqrt(ab) p_i|^2 / (2(1-ab)))."""
    from dpm.policies import DDPMPolicy
    pol = DDPMPolicy(T=T, ddim_steps=ddim, schedule=schedule)
    pol.x_dim = points.shape[1]
    P = torch.tensor(points, dtype=torch.float32)

    def net(x, o, t):
        k = (t * T).round().long()          # sampler passes k/T
        ab = pol.abar[k][:, None]
        d2 = ((x[:, None] - ab.sqrt()[:, None] * P[None]) ** 2).sum(-1)
        w = torch.softmax(-d2 / (2 * (1 - ab)), -1)
        x0 = w @ P
        return (x - ab.sqrt() * x0) / (1 - ab).sqrt()
    return pol, net


def test_ddim_oracle_recovers_data_exactly():
    """With the exact eps-predictor, DDIM must land on the data points. Catches alpha_bar off-by-one,
    a wrong DDIM update, or a mishandled last step (each leaves samples off the support)."""
    pts = np.array([[-0.6, 0.5], [0.6, -0.5]])
    for sched in ("cosine", "linear"):
        pol, net = _oracle_policy(pts, sched)
        torch.manual_seed(0)
        x = pol._sample_norm(net, torch.zeros(400, 1), 1)
        d = torch.cdist(x, torch.tensor(pts, dtype=torch.float32)).min(1).values
        assert d.max() < 0.05, (sched, float(d.max()))
        left = (x[:, 0] < 0).float().mean()
        assert 0.35 < left < 0.65


def test_cosine_schedule_properties():
    b, a, ab = ddpm_schedule(100)
    assert ab[0] > 0.99 and ab[-1] < 1e-3 and (ab[1:] < ab[:-1]).all() and b.max() <= 0.999
    # squaredcos_cap_v2 reference: abar_k = cos^2((t+s)/(1+s)*pi/2)/cos^2(s/(1+s)*pi/2) up to the max_beta cap
    t = torch.arange(1, 101) / 100
    ref = torch.cos((t + 0.008) / 1.008 * torch.pi / 2) ** 2 / np.cos(0.008 / 1.008 * np.pi / 2) ** 2
    torch.testing.assert_close(ab[:-1], ref[:-1].float(), atol=1e-4, rtol=1e-3)


def test_to_x0_eps_roundtrip_all_params():
    """Each parameterisation's target, fed back through to_x0_eps, must return the true (x0, eps)."""
    from dpm.policies import to_x0_eps
    torch.manual_seed(0)
    _, _, abar = ddpm_schedule(100)
    x0, eps = torch.randn(7, 6), torch.randn(7, 6)
    k = torch.tensor([0, 1, 20, 50, 80, 98, 99])
    ab = abar[k][:, None]
    x = q_sample(x0, k, eps, abar)
    tgt = {"eps": eps, "x0": x0, "v": ab.sqrt() * eps - (1 - ab).sqrt() * x0}
    for param, t in tgt.items():
        x0h, epsh = to_x0_eps(t, x, ab, param)
        torch.testing.assert_close(x0h, x0, atol=2e-4, rtol=1e-3)
        torch.testing.assert_close(epsh, eps, atol=2e-4, rtol=1e-3)


def test_ddim_oracle_recovers_data_for_v_and_x0_param():
    """Same oracle test as eps, but the network emits the v / x0 quantity (computed from the exact posterior mean)."""
    pts = np.array([[-0.6, 0.5], [0.6, -0.5]])
    from dpm.policies import DDPMPolicy
    for param in ("v", "x0"):
        pol, eps_net = _oracle_policy(pts, "cosine")
        pol.param = param

        def net(x, o, t, eps_net=eps_net, pol=pol, param=param):
            eps = eps_net(x, o, t)
            ab = pol.abar[(t * pol.T).round().long()][:, None]
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            return x0 if param == "x0" else ab.sqrt() * eps - (1 - ab).sqrt() * x0
        torch.manual_seed(0)
        x = pol._sample_norm(net, torch.zeros(400, 1), 1)
        d = torch.cdist(x, torch.tensor(pts, dtype=torch.float32)).min(1).values
        assert d.max() < 0.05, (param, float(d.max()))
        assert 0.35 < (x[:, 0] < 0).float().mean() < 0.65


def test_ddpm_param_losses_train_and_shapes():
    ds = _toy_ds()
    from dpm.policies import DDPMPolicy
    for param in ("eps", "v", "x0"):
        p = DDPMPolicy(param=param, steps=3, batch=16, hidden=32, depth=2, seed=100000)
        p.fit(ds)
        assert p.sample(ds.obs[:4], 2).shape == (4, 2, 16, 2)


def test_narrow_variant_is_symmetric_and_base_unchanged():
    rng = np.random.default_rng(5)
    p, g = nav.sample_starts(2000, rng, "narrow")
    assert abs(p[:, 1]).max() <= 0.01 and abs(g[:, 1]).max() <= 0.01
    p0, g0 = nav.sample_starts(500, np.random.default_rng(5))   # default == base == S0 draws
    p1, g1 = nav.sample_starts(500, np.random.default_rng(5), "base")
    np.testing.assert_array_equal(p0, p1)
    assert abs(p0[:, 1]).max() <= 0.15 and abs(g0[:, 1]).max() <= 0.2


def test_probe_fracs_and_bootstrap():
    lat = np.array([0.5, -0.5, 0.0, 0.1, 0.31])
    f = nav.probe_fracs(lat)
    assert f["probe_left"] == 0.4 and f["probe_right"] == 0.2 and f["probe_mid"] == 0.4
    lo, hi = nav.bootstrap_ci(np.r_[np.ones(500), np.zeros(500)])
    assert 0.44 < lo < 0.5 < hi < 0.56


def test_existing_policies_use_default_net():
    """Guard for the _build_net hook (added with HT-Policy): the four original methods must keep the shared CondMLP
    built by the base-class default, so their RNG order and weights stay as before the hook existed."""
    from dpm.policies import _TorchPolicy
    from dpm.nets import CondMLP
    ds = _toy_ds()
    for name in ("BC-MLP", "MIP", "Diffusion", "FlowMatching"):
        cls = POLICIES[name]
        assert cls._build_net is _TorchPolicy._build_net, name
        p = cls(steps=1, batch=8, seed=100000)
        p.fit(ds)
        assert type(p.net) is CondMLP, name
