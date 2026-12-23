"""diag34 Wave 0: the pinned runner must reproduce the existing baseline rows bit for bit (plan s8.1; same idea as .scratch/ext_repro_check.py).

New rows: results/diag34/dg34_repro_{FlowMatching,MIP}.jsonl = links 12,34 x n 200,800 x seed_idx 0 (4 cells per method, 8 in all), run with the
baseline setting (J-train sigma 0.02).  Old rows: D=34 from ext_jit_<m>_newD, D=12 seed_idx 0 from main_v3m_jit_<m>.  Every field except timing
and provenance must be equal (fields present on only one side count as different).  Exit 0 only if all 8 cells agree; prints field names only.
usage: .venv/bin/python scripts/diag34_repro_check.py [--w2]
  --w2 : the single cell the w2 job re-runs at its start (dg34_repro2_FlowMatching: FM, D=34, n=200, seed 0) against the same baseline row; exit 0 only if equal.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag34_arms as AR  # noqa: E402

SKIP = {"secs", "secs_train", "secs_eval", "secs_probe", "secs_demo", "argv", "git_sha", "git_dirty", "torch_version", "t_policy", "t_env",
        "policy_calls", "ts_policy", "ts_env"}
CELLS = [(D, n) for D in (12, 34) for n in AR.NS]


def diff_fields(new, old):
    keys = (set(new) | set(old)) - SKIP
    return sorted(k for k in keys if new.get(k) != old.get(k) and not k.startswith("secs") and not k.startswith("t_"))


def compare(rows_by_tag, tab):
    """rows_by_tag: {tag: [rows]}; tab: baseline table. Returns (problems, per-cell diff lists)."""
    probs, detail = [], {}
    for m in (AR.METHODS_FM, AR.METHODS_MIP):
        new = {(r["n_links"], r["n_demos"], r["seed_idx"]): r for r in rows_by_tag.get(f"dg34_repro_{m}", [])}
        if len(new) != len(CELLS) or set(new) != {(D, n, 0) for D, n in CELLS}:
            probs.append(f"重現核對 {m}：新列 {sorted(new)}，預期 {[(D, n, 0) for D, n in CELLS]}")
            continue
        for D, n in CELLS:
            d = diff_fields(new[(D, n, 0)], tab[(m, D, n, 0)])
            detail[(m, D, n)] = d
            if d:
                probs.append(f"重現核對 {m} D={D} n={n}：欄位不同 {d}")
    return probs, detail


def compare2(rows):
    """w2-start single-cell reproduction (plan s8.1): rows of dg34_repro2_FlowMatching vs the baseline row. Returns (problems, differing fields)."""
    tab = AR.baseline_table((AR.METHODS_FM,))
    if len(rows) != 1 or (rows[0].get("n_links"), rows[0].get("n_demos"), rows[0].get("seed_idx")) != (34, 200, 0):
        return [f"w2 重現核對：新列 {[(r.get('n_links'), r.get('n_demos'), r.get('seed_idx')) for r in rows]}，預期 [(34, 200, 0)]"], []
    d = diff_fields(rows[0], tab[(AR.METHODS_FM, 34, 200, 0)])
    return ([f"w2 重現核對 FlowMatching D=34 n=200：欄位不同 {d}"] if d else []), d


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if "--w2" in argv:
        probs, d = compare2(AR.read_rows(AR.tag_path(AR.REPRO2_TAG)))
        print(f"repro2 FlowMatching D=34 n=200: differing fields {d}")
        for p in probs:
            print("PROBLEM:", p)
        return 1 if probs else 0
    tab = AR.baseline_table((AR.METHODS_FM, AR.METHODS_MIP))
    rows = {f"dg34_repro_{m}": AR.read_rows(AR.DG / f"dg34_repro_{m}.jsonl") for m in (AR.METHODS_FM, AR.METHODS_MIP)}
    probs, detail = compare(rows, tab)
    for (m, D, n), d in sorted(detail.items()):
        print(f"repro {m} D={D} n={n}: differing fields {d}")
    for p in probs:
        print("PROBLEM:", p)
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
