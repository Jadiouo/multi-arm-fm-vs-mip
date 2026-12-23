import json, subprocess, sys
from pathlib import Path

import pytest

from dpm import provenance

ROOT = Path(__file__).resolve().parents[1]


def _check_meta(m):
    assert isinstance(m["git_sha"], str) and len(m["git_sha"]) == 40
    assert isinstance(m["git_dirty"], bool)
    assert isinstance(m["argv"], list) and all(isinstance(x, str) for x in m["argv"])
    assert isinstance(m["torch_version"], str)


def test_capture_types():
    _check_meta(provenance.capture())


def test_runner_row_has_meta_and_golden_values_unchanged():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_s1", ROOT / "scripts" / "run_s1.py")
    run_s1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_s1)
    gold = json.loads((ROOT / "tests" / "data" / "golden_tiny_cell.json").read_text())
    o = dict(steps=20, eval_eps=4, probe_n=8, bar_half=0.08, T=60, device="cpu", train_base=107000, eval_base=107500, file="")
    for m, g in gold.items():
        (r, _), = list(run_s1.compute_group((o, 3, 4, 0, [m])))
        _check_meta({k: r[k] for k in provenance.META_KEYS})
        rest = provenance.strip_meta(r)
        assert not any(k in rest for k in provenance.META_KEYS)
        for k, v in g.items():                     # original metrics bit-identical; only the metadata keys are new
            assert rest[k] == v, (m, k)


def test_smoke_cli_writes_meta_into_jsonl(tmp_path):
    cmd = [sys.executable, str(ROOT / "scripts/run_s1.py"), "--tag", "p", "--out", str(tmp_path), "--links", "3", "--methods", "BC-MLP",
           "--n_demos", "4", "--seeds", "1", "--train_base", "107000", "--eval_base", "107500", "--steps", "5", "--eval_eps", "2",
           "--probe_n", "4", "--workers", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    (row,) = [json.loads(l) for l in (tmp_path / "p.jsonl").read_text().splitlines()]
    _check_meta({k: row[k] for k in provenance.META_KEYS})
    assert row["argv"][1:3] == ["--tag", "p"] and "--workers" in row["argv"]


def _fresh_capture(monkeypatch, root):
    monkeypatch.setattr(provenance, "ROOT", root)
    provenance.capture.cache_clear()
    try:
        return provenance.capture()
    finally:
        provenance.capture.cache_clear()


def _git(cwd, *a):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True, capture_output=True)


def test_dirty_ignores_outputs_but_sees_code(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    (tmp_path / "scripts").mkdir(); (tmp_path / "scripts" / "a.py").write_text("x=1\n")
    _git(tmp_path, "add", "-A"); _git(tmp_path, "commit", "-qm", "c")
    assert _fresh_capture(monkeypatch, tmp_path)["git_dirty"] is False
    for d in ("results/s1", ".scratch", "docs"):                       # runner output / scratch / docs must not flip the flag
        (tmp_path / d).mkdir(parents=True); (tmp_path / d / "o.jsonl").write_text("{}\n")
    assert _fresh_capture(monkeypatch, tmp_path)["git_dirty"] is False
    (tmp_path / "scripts" / "a.py").write_text("x=2\n")
    m = _fresh_capture(monkeypatch, tmp_path)
    assert m["git_dirty"] is True and len(m["git_sha"]) == 40


def test_no_git_gives_null_not_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    m = _fresh_capture(monkeypatch, tmp_path)
    assert m["git_sha"] is None and m["git_dirty"] is None and isinstance(m["argv"], list)
