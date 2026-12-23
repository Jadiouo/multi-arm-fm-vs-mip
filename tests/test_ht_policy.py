"""HT-Policy (dpm/policies_ht.py): loss formula, nu -> inf limit, small CPU trainings (unimodal / symmetric bimodal),
registration, runner parsing. CPU only, tiny sizes."""
import importlib.util, math, subprocess, sys
from pathlib import Path
import numpy as np
import pytest
import torch

from dpm import arm_eval
from dpm.data import ChunkDataset
from dpm.nets import CondMLP
from dpm.policies import POLICIES
from dpm.policies_ht import HTNet, HTPolicy, ht_nll

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ loss
def test_loss_matches_hand_formula_and_batch_reduction():
    f = torch.tensor([[0.5, -1.0, 2.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    a = torch.tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64)
    sigma = torch.tensor([0.7, 1.5], dtype=torch.float64)
    d = 3
    nu = 4 * d
    S = [0.25 + 1.0 + 1.0, 3.0]                                   # hand-computed |f - a|^2
    want = [0.5 * (nu + d) * math.log1p(S[i] / (nu * float(sigma[i]) ** 2)) + d * math.log(float(sigma[i])) for i in range(2)]
    got = ht_nll(f, a, sigma)
    assert got.tolist() == pytest.approx(want, rel=1e-12)
    # policy.loss: mean over the batch, divided by d, sigma = softplus(raw) + 1e-3 from the network
    torch.manual_seed(0)
    pol = HTPolicy(hidden=8, depth=2, seed=0)
    pol.x_dim = d
    net = HTNet(CondMLP(d, 2, 8, 2), 8, 0.5)
    o = torch.randn(2, 2)
    af = a.float()
    mean, sig = net.mean_and_sigma(torch.zeros_like(af), o, torch.zeros(2))
    assert pol.loss(net, af, o).item() == pytest.approx(ht_nll(mean.double(), a, sig.double()).mean().item() / d, rel=1e-5)
    # mean path of the HT net is exactly the CondMLP forward
    assert torch.equal(net(torch.zeros_like(af), o, torch.zeros(2)), mean)


def test_initial_sigma_equals_rms_of_normalised_actions():
    r = np.random.default_rng(1)
    ds = ChunkDataset(r.normal(size=(64, 3)).astype(np.float32), r.uniform(-2, 5, size=(64, 4, 2)).astype(np.float32))
    pol = HTPolicy(hidden=16, depth=2, seed=0)
    pol.H_p, pol.D = 4, 2
    pol.x_dim = 8
    from dpm.normalize import ActionNormalizer
    A = torch.tensor(ActionNormalizer.fit(ds.act, "minmax").encode(ds.act).reshape(64, -1), dtype=torch.float32)
    net = pol._build_net(ds, A)
    _, sig = net.mean_and_sigma(torch.zeros(64, 8), torch.randn(64, 3), torch.zeros(64))
    rms = float(A.pow(2).mean().sqrt())
    assert sig.min().item() == pytest.approx(rms, rel=1e-4) and sig.max().item() == pytest.approx(rms, rel=1e-4)
    assert net.scale_head.weight.abs().max().item() == 0.0 and net.scale_head.bias.numel() == 1


@pytest.mark.parametrize("which", ["f", "sigma"])
def test_large_nu_gradient_matches_heteroscedastic_gaussian(which):
    r = torch.Generator().manual_seed(0)
    f = torch.randn(5, 4, generator=r, dtype=torch.float64)
    a = torch.randn(5, 4, generator=r, dtype=torch.float64)
    sg = (torch.rand(5, generator=r, dtype=torch.float64) + 0.5)
    d = 4

    def grads(fn):
        f_, s_ = f.clone().requires_grad_(), sg.clone().requires_grad_()
        fn(f_, s_).sum().backward()
        return (f_.grad if which == "f" else s_.grad)

    gauss = lambda f_, s_: 0.5 * ((f_ - a) ** 2).sum(-1) / s_ ** 2 + d * torch.log(s_)
    g_ref = grads(gauss)
    errs = [(grads(lambda f_, s_: ht_nll(f_, a, s_, nu_c=c)) - g_ref).abs().max().item() for c in (4.0, 1e3, 1e6)]
    assert errs[2] < 1e-4 * g_ref.abs().max().item() and errs[2] < errs[1] < errs[0]          # converges to the Gaussian as nu grows
    # Eq. 2 for the mean: grad_f = (r / sigma^2) (nu + d) / (nu + |r|^2 / sigma^2) at the default nu = 4d
    if which == "f":
        f_ = f.clone().requires_grad_()
        ht_nll(f_, a, sg).sum().backward()
        nu, res = 4 * d, f - a
        S = (res ** 2).sum(-1, keepdim=True)
        eq2 = res / sg[:, None] ** 2 * (nu + d) / (nu + S / sg[:, None] ** 2)
        assert torch.allclose(f_.grad, eq2)


# ------------------------------------------------------------------ small trainings (CPU)
def _fit(o, a, steps=1500):
    torch.set_num_threads(2)
    pol = HTPolicy(steps=steps, hidden=64, depth=2, lr=1e-3, seed=0)
    pol.fit(ChunkDataset(o, a))
    return pol


def _data(kind, N=2000, noise=0.05, c=1.0, seed=0):
    r = np.random.default_rng(seed)
    o = r.uniform(-1, 1, size=(N, 2)).astype(np.float32)
    if kind == "uni":
        a = c * o[:, :1, None] * np.ones((1, 2, 2)) + noise * r.normal(size=(N, 2, 2))
    else:
        a = r.choice([-1.0, 1.0], size=(N, 1, 1)) * c * np.ones((N, 2, 2)) + noise * r.normal(size=(N, 2, 2))
    return o, a.astype(np.float32)


def test_unimodal_linear_mean_accurate_and_sigma_at_noise_scale():
    noise, c = 0.05, 1.0
    o, a = _data("uni", noise=noise, c=c)
    pol = _fit(o, a)
    ot = np.random.default_rng(5).uniform(-1, 1, size=(200, 2)).astype(np.float32)
    m = pol.sample(ot)
    err = np.sqrt(((m - c * ot[:, :1, None] * np.ones((1, 2, 2))) ** 2).mean())
    sig = pol.predict_sigma(ot)
    half_range = float((a.max() - a.min()) / 2)                    # minmax normalisation: normalised sigma ~ noise / half_range
    print(f"\n[unimodal] mean rmse {err:.4f} (noise {noise}); sigma median {np.median(sig):.4f} normalised, "
          f"expected ~ {noise / half_range:.4f}")
    assert err < 0.02
    assert 0.5 * noise / half_range < np.median(sig) < 2.0 * noise / half_range


def test_symmetric_bimodal_mean_between_the_modes_and_sigma_larger():
    c = 1.0
    o, a = _data("bi", c=c)
    pol = _fit(o, a)
    ot = np.random.default_rng(5).uniform(-1, 1, size=(200, 2)).astype(np.float32)
    m = pol.sample(ot)
    sig = pol.predict_sigma(ot)
    o2, a2 = _data("uni", c=c)
    sig_uni = float(np.median(_fit(o2, a2).predict_sigma(ot)))
    print(f"\n[bimodal +-{c}] max|mean| {np.abs(m).max():.4f} (< c/2 = {c / 2}); mean of mean {m.mean():+.4f}; "
          f"sigma median {np.median(sig):.4f} vs unimodal {sig_uni:.4f} (x{np.median(sig) / sig_uni:.1f})")
    assert np.abs(m).max() < c / 2                                  # between the two peaks, no side picked
    assert np.median(sig) > 5 * sig_uni                             # sigma absorbs the mode distance


def test_sample_noise_raises_and_deterministic_single_forward():
    o, a = _data("uni", N=200)
    pol = _fit(o, a, steps=20)
    with pytest.raises(ValueError):
        pol.sample(o[:2], noise=np.zeros((2, pol.x_dim), np.float32))
    assert np.array_equal(pol.sample(o[:3]), pol.sample(o[:3]))
    assert pol.sample(o[:3], n_samples=2).shape == (3, 2, 2, 2)


def test_param_count_is_bc_plus_scale_head():
    o, a = _data("uni", N=100)
    ds = ChunkDataset(o, a)
    ht = HTPolicy(steps=2, hidden=32, depth=2)
    bc = POLICIES["BC-MLP"](steps=2, hidden=32, depth=2)
    ht.fit(ds)
    bc.fit(ds)
    assert ht.n_params() == bc.n_params() + 32 + 1


# ------------------------------------------------------------------ registration / runner
@pytest.mark.parametrize("first", ["dpm.policies", "dpm.policies_ht"])
def test_registered_in_either_import_order(first):
    code = f"import {first}; from dpm.policies import POLICIES; assert POLICIES['HT-Policy'].name == 'HT-Policy'; " \
           f"assert list(POLICIES)[:4] == ['BC-MLP','MIP','Diffusion','FlowMatching']"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_run_s2_parses_ht_policy_and_job_check_plan(tmp_path):
    s2 = _load("run_s2")
    argv = ["--tag", "t_ht", "--configs", "1x8", "--n_demos", "50,200", "--seeds", "2", "--train_base", "170000",
            "--eval_base", "170500", "--methods", "HT-Policy", "--method_cfg",
            "HT-Policy:act_norm=minmax,width=512,steps=24000"]
    o = vars(s2.parse(argv))
    s2.check_opts(o)
    c = s2.method_cfgs(o, ["HT-Policy"])["HT-Policy"]
    assert (c["act_norm"], c["width"], c["steps"]) == ("minmax", 512, 24000)
    with pytest.raises(SystemExit):
        s2.method_cfgs(o, ["MIP"])                                   # cfg for a method not in --methods is still refused
    calls = tmp_path / "calls.txt"
    calls.write_text(" ".join(argv) + "\n")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "narm_job_check.py"), "plan", str(calls), "--root", str(tmp_path)],
                         check=True, capture_output=True, text=True, cwd=ROOT).stdout.strip().split("\t")
    assert out[1] == "t_ht" and out[2] == "4" and out[3].endswith("t_ht.jsonl")      # 1 config x 2 n_demos x 2 seeds x 1 method


def test_runner_compute_group_runs_ht_policy_on_the_narm_testbed():
    arm_eval.set_config(0.16, 60)
    try:
        s2 = _load("run_s2")
        argv = ["--tag", "t", "--n_demos", "4", "--seeds", "1", "--train_base", "170000", "--eval_base", "170500", "--steps", "20",
                "--eval_eps", "5", "--probe_n", "8", "--configs", "1x3", "--methods", "HT-Policy", "--extra_eval", "steps=1",
                "--method_cfg", "HT-Policy:width=32"]
        o = vars(s2.parse(argv))
        rows = [r for r, _ in s2.compute_group((o, 1, 3, 4, 0, ["HT-Policy"]))]
        assert rows[0]["method"] == "HT-Policy" and rows[0]["width"] == 32 and rows[0]["n_params"] > 0
        assert rows[0]["extra_evals"] == []       # no sampling steps: skipped like BC-MLP/MIP
    finally:
        arm_eval.set_config(0.08, 60)
