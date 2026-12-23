import json, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import narm_tierb_describe as d

SHA_F, SHA_T = "5b1642d" + "0" * 33, "1216fcd" + "0" * 33


def row(method, coupling, cfg, n, seed, y, sha=SHA_F, dirty=False, pair=0.5, p16=0.1, mmd=0.01):
    return dict(method=method, coupling=coupling, n_arms=cfg[0], n_links=cfg[1], n_demos=n, seed_idx=seed, norm_success=y,
                norm_s_pair=pair, probe16_mid=p16, mmd=mmd, git_sha=sha, git_dirty=dirty, final_loss=-9.9)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def fill(root, tags=("tb_bc", "tb_ddpm_c0", "tb_ddpm_c1", "tb_ht_c0", "tb_ht_c1"), y=0.5):
    for tag in tags:
        m, cp, cfgs, ns, _, sha = d.SPEC[tag]
        full = sha + "0" * 33
        write(root / "tierb" / f"{tag}.jsonl", [row(m, cp, c, n, s, y, sha=full) for c in cfgs for n in ns for s in d.SEEDS])
    main = [row(m, "C0", c, n, s, 0.8) for m in (d.M_FM, d.M_MIP) for c in set(d.BC_CFGS + d.S5_C0) for n in d.NS_AUC for s in range(6)]
    write(root / "main" / "m.jsonl", main)
    write(root / "c1" / "c.jsonl", [row(m, "C1", (4, 4), n, s, 0.7) for m in (d.M_FM, d.M_MIP) for n in d.NS_AUC for s in range(6)])


def test_auc_formula_and_clip():
    assert d.auc({50: 1, 200: 1, 800: 1, 3200: 1}) == pytest.approx(1.0)
    assert d.auc({50: 0.6, 200: 0.0, 800: 0.0, 3200: 0.0}) == pytest.approx(0.1)
    assert d.auc({50: 0, 200: 0, 800: 0, 3200: 0.6}) == pytest.approx(0.1)
    assert d.auc({50: 0, 200: 0.3, 800: 0.6, 3200: 0}) == pytest.approx(0.3)   # (2*.3+2*.6)/6
    assert d.auc({50: 1.5, 200: -0.2, 800: 1.0, 3200: 2.0}) == pytest.approx((1 + 0 + 2 + 1) / 6)   # clipped to [0,1]


def test_ok_path_and_no_verdict_words(tmp_path):
    fill(tmp_path / "r")
    out = tmp_path / "r" / "tierb" / "tierb_describe.md"
    assert d.main(["--results", str(tmp_path / "r"), "--out", str(out)]) == 0
    md = out.read_text()
    j = json.loads(out.with_suffix(".json").read_text())
    assert not j["integrity_failures"] and not j["missing"]
    assert j["table1_bc"][0]["BC"]["auc_mean"] == pytest.approx(0.5)
    assert j["table1_bc"][0]["FM"]["auc_mean"] == pytest.approx(0.8)
    assert j["table3_s5_c1"][0]["FM"]["s_pair_mean"] == pytest.approx(0.5)
    assert "provenance:" in md and "不成對" in md
    for bad in ("p 值", "p-value", "優於", "劣於", "final_loss", "sample_steps", "-9.9"):
        assert bad not in md and bad not in out.with_suffix(".json").read_text()


def test_missing_files_skip_without_error(tmp_path):
    fill(tmp_path / "r", tags=("tb_bc", "tb_ddpm_c0", "tb_ddpm_c1"))
    out = tmp_path / "o.md"
    assert d.main(["--results", str(tmp_path / "r"), "--out", str(out)]) == 0
    assert "tb_ht_c0" in out.read_text() and "尚未產生" in out.read_text()
    empty = tmp_path / "e"
    assert d.main(["--results", str(empty), "--out", str(tmp_path / "e.md")]) == 0
    assert (tmp_path / "e.md").read_text().count("尚未產生") >= 3


@pytest.mark.parametrize("mut,msg", [
    ("drop", "列數"), ("dirty", "git_dirty"), ("sha", "git_sha"), ("dupseed", "seed_idx")])
def test_integrity_failure(tmp_path, mut, msg):
    root = tmp_path / "r"
    fill(root)
    p = root / "tierb" / "tb_ht_c1.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    if mut == "drop":
        rows = rows[:-1]
    elif mut == "dirty":
        rows[0]["git_dirty"] = True
    elif mut == "sha":
        rows[0]["git_sha"] = SHA_F
    else:
        rows[1]["seed_idx"] = 0
    write(p, rows)
    out = tmp_path / "o.md"
    assert d.main(["--results", str(root), "--out", str(out)]) == 1
    md = out.read_text()
    assert md.startswith("完整性失敗：") and msg in md and "| 配置" not in md
    assert json.loads(out.with_suffix(".json").read_text())["table1_bc"] is None
