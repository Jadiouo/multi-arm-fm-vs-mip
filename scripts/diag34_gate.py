"""diag34 Wave 2 gate (docs/ANALYSIS_PLAN_diag34.md s2.4): decides which Wave 2 arms run.  It uses the SAME zone() and the SAME Wave 1 statistics as
scripts/analyze_diag34.py (imports them) and prints ONLY the arms to run and the booleans of the gate conditions - never a success rate, a delta or a zone.
What this reveals about Wave 1 (declared in the plan): which of W12/S12/C12/WS34/ALL34 are gated on, i.e. one bit per condition.

usage: .venv/bin/python scripts/diag34_gate.py [--write results/diag34/gate_wave2.json]
exit 0: decision printed.  exit 2: Wave 1 / reproduction integrity failed (N3); nothing is decided and no number is printed.
Output (stdout, fixed format):  RUN <comma list in execution order or ->  /  GATE_FALSE <list>  /  CAP_EXCLUDED <list>
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_diag34 as A  # noqa: E402
import diag34_arms as AR  # noqa: E402


def decide(data, tab, sha=None, n_boot=A.BOOT, unexpected=(), tree_diff=()):
    """returns (problems, decision). decision: arm -> dict(status, gate).  tree_diff: pinned scripts that differ from the tag (N3, plan s10.3)"""
    w1 = A.wave1(data, tab, sha, n_boot, unexpected, tree_diff)
    if w1["stop"]:
        return w1["stop"], None
    return None, A.wave2_decision({a: w1["recs"][a] for a in AR.WAVE1_MAIN})


def format_decision(dec):
    run_order = [a for a in dec["_order"] if dec[a]["status"] == "RUN"]                      # execution (priority) order
    by = {"RUN": run_order, **{k: [a for a in AR.WAVE2_ORDER if dec[a]["status"] == k] for k in ("GATE_FALSE", "CAP_EXCLUDED")}}
    return [f"{k} {','.join(v) if v else '-'}" for k, v in by.items()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", default=None)
    a = ap.parse_args(argv)
    probs, dec = decide(A.load_data(), AR.baseline_table(), A.pinned_sha(), unexpected=A.unexpected_files(), tree_diff=AR.pinned_diff())
    if probs:
        print("GATE_STOP N3: Wave 1 / reproduction integrity failed (details: run scripts/analyze_diag34.py)", file=sys.stderr)
        return 2
    for l in format_decision(dec):
        print(l)
    print("conditions: " + " ".join(f"{k}={dec[k]['gate']}" for k in AR.WAVE2_ORDER))
    if a.write:
        Path(a.write).parent.mkdir(parents=True, exist_ok=True)
        Path(a.write).write_text(json.dumps({**{k: dec[k] for k in AR.WAVE2_ORDER}, "_order": dec["_order"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
