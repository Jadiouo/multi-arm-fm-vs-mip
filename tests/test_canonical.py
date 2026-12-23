import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_canonical", ROOT / "scripts" / "check_canonical.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def test_canonical_numbers_match_results():
    assert cc.main([]) == 0


def test_zero_rows_fails(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "canonical_numbers.md").write_text("| 編號 | 校驗鍵 |\n|---|---|\n")
    assert cc.main(["--root", str(tmp_path)]) == 1


def test_mismatch_detected(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results" / "s1").mkdir(parents=True)
    (tmp_path / "results" / "s1" / "x.json").write_text('{"a": [0.1234, 0.5]}')
    hdr = "| 編號 | 數字 | 結果檔 | commit | 校驗鍵 |\n|---|---|---|---|---|\n"
    md = tmp_path / "docs" / "canonical_numbers.md"
    md.write_text(hdr + "| N1 | 0.123 0.50 | x.json | - | `results/s1/x.json::a` |\n")
    assert cc.main(["--root", str(tmp_path)]) == 0
    md.write_text(hdr + "| N1 | 0.124 0.50 | x.json | - | `results/s1/x.json::a` |\n")
    assert cc.main(["--root", str(tmp_path)]) == 1
