"""Tests for scripts/analyze_v3_ext.py (plan docs/ANALYSIS_PLAN_v3_ext.md): the s6.1 interpretation table, the integrity gate, the selftest
against the v3 J-train numbers, and an end-to-end run on synthetic data. No ext data exists when this is written."""
import copy, json, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_v3_ext as E  # noqa: E402
import analyze_s1a as A  # noqa: E402

D = A.DELTA_AUC
# (point, lo, hi) examples for each of the 5 tri() outputs
T_NEG = (-0.05, -0.08, -0.03)          # 有方向（負）   (lo < -delta)
T_NEG_BAND = (-0.012, -0.015, -0.005)  # 方向存在（負），幅度在容忍帶內
T_POS = (0.05, 0.03, 0.08)
T_POS_BAND = (0.012, 0.005, 0.015)
T_EQ = (0.0, -0.01, 0.01)
T_UND = (-0.01, -0.05, 0.02)
R1_ALL_NEG = {L: (-0.03, -0.06, -0.001) for L in E.ALL_LINKS}
R2, R3, V3 = (-0.02, -0.04, -0.001), (-0.03, -0.09, 0.02), (-0.0242, -0.0460, -0.0015)


def r1_with(flips, val=0.01):
    d = dict(R1_ALL_NEG)
    for L in flips:
        d[L] = (val, -0.02, 0.04)
    return d


# ---------------------------------------------------------------- interpretation table (plan s6.1 + supplementary rules 0-5)
def test_tri_examples_are_the_five_tri_outputs():
    got = [A.tri(t[1], t[2], D) for t in (T_NEG, T_NEG_BAND, T_POS, T_POS_BAND, T_EQ, T_UND)]
    assert got == ["有方向（負）", "方向存在（負），幅度在容忍帶內", "有方向（正）", "方向存在（正），幅度在容忍帶內", "與 D 無關（等價）", "不能判定"]


def sel(main, r1=R1_ALL_NEG, ceiling=False):
    return E.select_sentence(main, r1, R2, R3, V3, ceiling)


def test_neg_robust_sentence_and_required_items():
    s = sel(T_NEG)
    assert s["key"] == "NEG_ROBUST" and s["flips"] == [] and not s["band"]
    assert s["text"].startswith("**J-train 負斜率對單一 D 強健**。")
    assert E.fs(R2) in s["text"] and E.fs(R3) in s["text"]                       # both R2 and R3 point estimate + interval
    assert "僅指符號對移除任一單一 D 不變；不含幅度，不含對 σ、任務、設定的推廣" in s["text"]
    assert "依賴" not in s["text"] and "幅度在容忍帶內" not in s["text"]


def test_neg_robust_band_variant_copies_the_band_phrase():
    s = sel(T_NEG_BAND)
    assert s["key"] == "NEG_ROBUST+BAND" and s["band"]
    assert "**J-train 負斜率對單一 D 強健**。幅度在容忍帶內。" in s["text"]


@pytest.mark.parametrize("flips", [[20], [2], [16, 34], [3, 20, 26]])
def test_neg_depends_lists_every_flipping_D_with_subset_slope(flips):
    r1 = r1_with(flips)
    s = sel(T_NEG, r1)
    assert s["key"] == "NEG_DEPENDS" and s["flips"] == sorted(flips)
    assert f"**J-train 負斜率依賴 D={'、'.join(map(str, sorted(flips)))}**" in s["text"]
    for L in flips:
        assert f"去掉 D={L}：{E.fs(r1[L])}" in s["text"]
    assert "強健" not in s["text"]


def test_rule1_exact_zero_counts_as_flip():
    r1 = r1_with([8], val=0.0)
    r1[8] = (0.0, -0.02, 0.02)
    s = sel(T_NEG, r1)
    assert s["key"] == "NEG_DEPENDS" and s["flips"] == [8]


def test_neg_band_depends_variant():
    s = sel(T_NEG_BAND, r1_with([20]))
    assert s["key"] == "NEG_DEPENDS+BAND" and "依賴 D=20**。幅度在容忍帶內。" in s["text"]


def test_positive_rows():
    s = sel(T_POS)
    assert s["key"] == "POS"
    assert "擴充網格上 H1 斜率為**正**，與 v3 J-train 的負向結果方向相反；v3 的負斜率不能推廣到 D≥26。" in s["text"]
    assert E.fs(V3) in s["text"] and E.fs(T_POS) in s["text"]                      # v3 and ext both listed
    sb = sel(T_POS_BAND)
    assert sb["key"] == "POS+BAND" and "幅度在容忍帶內。" in sb["text"]


def test_undetermined_row_uses_no_robust_or_depends_words_even_if_r1_flips():
    s = sel(T_UND, r1_with([20]))
    assert s["key"] == "UNDET"
    assert s["text"] == "在 9 D、8 seeds 上，H1 斜率**不能判定**；v3 的『有方向（負）』在擴充網格上**未被確認**。"
    assert "強健" not in s["text"] and "依賴" not in s["text"]
    assert sel(T_UND, R1_ALL_NEG)["text"] == s["text"]                              # R1 does not matter here
    # point estimate negative but interval contains 0 -> still undetermined
    assert sel((-0.02, -0.05, 0.001))["key"] == "UNDET"


def test_equivalence_row_lists_v3():
    s = sel(T_EQ)
    assert s["key"] == "EQUIV"
    assert f"擴充網格上 FM−MIP 的 AUC 差與 D 無關（等價帶 δ={D}）。" in s["text"] and E.fs(V3) in s["text"]


def test_ceiling_adds_a_separate_note_without_changing_the_sentence():
    for main, r1 in ((T_NEG, R1_ALL_NEG), (T_NEG, r1_with([20])), (T_EQ, R1_ALL_NEG)):
        a, b = sel(main, r1, ceiling=False), sel(main, r1, ceiling=True)
        assert a["text"] == b["text"] and a["notes"] == [] and len(b["notes"]) == 1 and "無鑑別力" in b["notes"][0]
    for main in (T_POS, T_UND):                                                      # the plan fixes no note for these rows
        assert sel(main, ceiling=True)["notes"] == []


def test_every_state_and_robustness_combination_maps_to_exactly_one_distinct_sentence():
    seen = {}
    states = {"NEG": T_NEG, "NEG_BAND": T_NEG_BAND, "POS": T_POS, "POS_BAND": T_POS_BAND, "EQ": T_EQ, "UND": T_UND}
    r1s = {"all_neg": R1_ALL_NEG, "flip20": r1_with([20]), "flip_two": r1_with([16, 20])}
    for sn, main in states.items():
        for rn, r1 in r1s.items():
            s = sel(main, r1)
            seen.setdefault(s["key"], set()).add(s["text"])
    # 6 distinct tri outputs -> neg x {robust, depends} x {band, no band} + pos x {band, no band} + undet + equiv = 8 keys
    assert set(seen) == {"NEG_ROBUST", "NEG_DEPENDS", "NEG_ROBUST+BAND", "NEG_DEPENDS+BAND", "POS", "POS+BAND", "UNDET", "EQUIV"}
    # a key never carries two different texts unless the flip set differs (NEG_DEPENDS names the flipping D's)
    for k, v in seen.items():
        assert len(v) == (2 if k.startswith("NEG_DEPENDS") else 1), k
    allt = [t for v in seen.values() for t in v]
    assert len(allt) == len(set(allt))                                               # no two cells share a sentence


def test_descriptive_line_never_gives_a_verdict():
    for t in (R2, R3, (0.01, -0.01, 0.03)):
        s = E.desc_line("R3", t)
        assert "強健" not in s and "依賴" not in s and "點估計為" in s


# ---------------------------------------------------------------- synthetic data
def synth_rows(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for src, spec in E.SRC_SPEC.items():
        for m in E.METHODS:
            for L in spec["links"]:
                for n in E.GRID:
                    for s in spec["seeds"]:
                        base = {"BC-MLP": 0.5, "MIP": 0.4, "Diffusion": 0.45, "FlowMatching": 0.5 - 0.01 * L}[m] + 0.1 * np.log10(n / 10)
                        lr, act, w = E.SHARED[m]
                        r = dict(method=m, n_links=L, n_demos=n, seed_idx=s, seed=140000 + s, eval_seed=140500 + s, demo_seed=240000 + s,
                                 norm_success=float(np.clip(base + 0.05 * rng.standard_normal(), 0, 1)),
                                 probe_mid=float(rng.random()), probe_never=0.1, probe_top=0.2, probe_bottom=0.2,
                                 mmd=float(0.1 * rng.standard_normal()), expert_success=1.0, bar_half=0.16, T=60, steps=24000, eval_eps=100,
                                 probe_n=1000, device="cuda", q0_jitter=0.02, q0_jitter_mode="full", q0_jitter_train=True,
                                 lr=lr, act_norm=act, width=w, _src=src, _file=f"{src}_{m}")
                        if src != "main":
                            r.update(git_sha="a" * 40, git_dirty=False)
                        rows.append(r)
    return rows


@pytest.fixture(scope="module")
def good_rows():
    return synth_rows()


def test_integrity_accepts_complete_synthetic_data(good_rows):
    assert len(good_rows) == 1440
    problems, info = E.integrity(good_rows)
    assert problems == [] and info["expert_min"] == 1.0
    assert info["provenance"]["main"]["rows_without_git_fields"] == 600       # old rows have no git fields: recorded, not an error
    assert info["provenance"]["s57"]["git_dirty"] == {"False": 360}


def _drop(rows, pred):
    return [r for r in rows if not pred(r)]


def test_integrity_rejects_missing_seed(good_rows):
    rows = _drop(good_rows, lambda r: r["_src"] == "newD" and r["method"] == "MIP" and r["n_links"] == 26 and r["n_demos"] == 200 and r["seed_idx"] == 6)
    problems, _ = E.integrity(rows)
    assert problems and any("缺格 1" in p for p in problems) and any("seed_idx" in p and "0–7" in p for p in problems)


def test_integrity_rejects_a_missing_seed_in_the_old_batches(good_rows):
    rows = _drop(good_rows, lambda r: r["_src"] == "s57" and r["method"] == "FlowMatching" and r["n_links"] == 2 and r["n_demos"] == 10 and r["seed_idx"] == 5)
    assert E.integrity(rows)[0]


def test_integrity_rejects_duplicate_seed(good_rows):
    rows = list(good_rows) + [copy.deepcopy(next(r for r in good_rows if r["_src"] == "main" and r["seed_idx"] == 2))]
    problems, _ = E.integrity(rows)
    assert problems and any("重複 1" in p for p in problems)


def test_integrity_rejects_a_duplicate_that_replaces_a_missing_cell(good_rows):
    """same row count (1440) but one seed twice and another absent: must still fail."""
    rows = copy.deepcopy(good_rows)
    i = next(k for k, r in enumerate(rows) if r["_src"] == "newD" and r["seed_idx"] == 7 and r["n_links"] == 34)
    rows[i]["seed_idx"], rows[i]["seed"], rows[i]["eval_seed"], rows[i]["demo_seed"] = 6, 140006, 140506, 240006
    assert len(rows) == 1440 and E.integrity(rows)[0]


def test_integrity_rejects_cells_in_the_wrong_batch_or_extra_seed(good_rows):
    rows = copy.deepcopy(good_rows)
    next(r for r in rows if r["_src"] == "s57" and r["seed_idx"] == 5)["seed_idx"] = 0       # an s57 file holding seed 0
    assert E.integrity(rows)[0]
    rows2 = list(good_rows) + [dict(next(r for r in good_rows if r["_src"] == "newD"), seed_idx=8, seed=140008, eval_seed=140508, demo_seed=240008)]
    assert E.integrity(rows2)[0]


def test_integrity_rejects_dirty_missing_sha_low_expert_and_wrong_config(good_rows):
    for mut in (lambda r: r.update(git_dirty=True), lambda r: r.pop("git_sha"), lambda r: r.update(git_sha=None),
                lambda r: r.update(expert_success=0.97), lambda r: r.update(width=64), lambda r: r.update(device="cpu"),
                lambda r: r.update(seed=1), lambda r: r.update(q0_jitter_train=False)):
        rows = copy.deepcopy(good_rows)
        mut(next(r for r in rows if r["_src"] == "newD" and r["method"] == "FlowMatching"))
        assert E.integrity(rows)[0], mut


def test_load_all_reports_every_missing_file_and_stops(tmp_path):
    with pytest.raises(E.DataError) as ei:
        E.load_all(tmp_path)
    msg = str(ei.value)
    assert "缺檔" in msg and "main_v3m_jit_MIP.jsonl" in msg and "ext_jit_FlowMatching_newD.jsonl" in msg and "ext_jit_BC-MLP_s57.jsonl" in msg


def test_main_returns_error_code_on_missing_data(tmp_path, capsys):
    assert E.main(["--data_dir", str(tmp_path), "--out", str(tmp_path / "o"), "--boot", "5", "--no_figs", "--skip_selftest"]) == 2
    assert not (tmp_path / "o" / "ext_report.md").exists()


def write_dir(rows, d):
    d.mkdir(parents=True, exist_ok=True)
    for src, m, p in E.src_files(d):
        with open(p, "w") as f:
            for r in rows:
                if r["_src"] == src and r["method"] == m:
                    f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}) + "\n")


def test_end_to_end_on_synthetic_data_writes_report_and_summary(good_rows, tmp_path):
    write_dir(good_rows, tmp_path / "d")
    assert E.main(["--data_dir", str(tmp_path / "d"), "--out", str(tmp_path / "o"), "--boot", "40", "--no_figs", "--skip_selftest"]) == 0
    rep = (tmp_path / "o" / "ext_report.md").read_text()
    js = json.loads((tmp_path / "o" / "ext_summary.json").read_text())
    assert "<!-- provenance: git_sha=" in rep and rep.index("<!-- provenance") < rep.index("## 0.")      # footer at the top
    assert "測試用" in rep and js["selftest"]["skipped"] is True and "git_sha" in js["meta"]
    assert js["sentence"]["text"] in rep                                                               # the chosen sentence is printed verbatim
    assert len(js["robustness"]["R1"]) == 9 and js["data"]["rows"] == 1440
    assert "事後、非凍結" in rep and "本次新增，非 plan §9" in rep and "徑向 RMS" in rep and "每軸 RMS std" in rep
    assert all(l in rep for l in E.plan_s9()) and len(js["posthoc"]["perD"]) == 9
    for bad in ("優勢隨動作維度下降", "回歸在高維更好"):
        assert bad not in rep
    # a missing file in the same dir now stops the run without writing a new report
    (tmp_path / "d" / "ext_jit_MIP_newD.jsonl").unlink()
    (tmp_path / "o" / "ext_report.md").unlink()
    assert E.main(["--data_dir", str(tmp_path / "d"), "--out", str(tmp_path / "o"), "--boot", "40", "--no_figs", "--skip_selftest"]) == 2
    assert not (tmp_path / "o" / "ext_report.md").exists()


def test_r1_r2_r3_columns_equal_direct_refits(good_rows):
    """subsets are taken from the 9-D AUC columns; refitting on the subset tensor directly must give the same slopes."""
    S = E.tensors(good_rows, E.ALL_LINKS, 8)
    boots = E.make_boots(8, 25)
    R = E.analyze_h1(S, E.ALL_LINKS, boots)
    k = [E.ALL_LINKS.index(L) for L in E.OLD_LINKS]
    Rs = E.analyze_h1(S[:, k], E.OLD_LINKS, boots, with_loo=False)
    sub = E.sub(R["diff0"], R["diffB"], R["X"], k)
    assert np.array_equal(sub, Rs["auc"])


# ---------------------------------------------------------------- selftest against the real v3 files (skipped if absent)
V3_FILES = [ROOT / "results/s1" / f"main_v3m_jit_{m}.jsonl" for m in E.METHODS] + [ROOT / "results/s1/main_v3_summary.json"]


@pytest.mark.skipif(not all(p.exists() for p in V3_FILES), reason="v3 result files not present")
def test_selftest_reproduces_v3_jit_numbers_bit_for_bit():
    rows = E.load_all(ROOT / "results/s1", srcs=("main",))
    assert E.integrity(rows, srcs=("main",))[0] == []
    st = E.selftest(rows, ROOT / "results/s1", A.BOOT)
    assert st["ok"] and st["all_exact"]
    R = st["R"]
    assert [round(v, 4) for v in R["auc"]] == [-0.0242, -0.0460, -0.0015]
    assert round(R["loo"][20][0], 4) == 0.0163
    assert [round(v, 4) for v in R["quad"]["quad"]] == [-0.0486, -0.0806, -0.0143]


def test_plan_s9_is_nine_verbatim_items_and_jitter_spread_is_radial_sqrt2_times_per_axis():
    items = E.plan_s9()
    assert len(items) == 9 and items[6].startswith("7. ") and "4 格" in items[6]
    sp = E.jitter_spread([2, 34])
    assert all(abs(b / a - 2 ** 0.5) < 1e-9 for a, b in sp) and sp[1][1] > 3 * sp[0][1]
