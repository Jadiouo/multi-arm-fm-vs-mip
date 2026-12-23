"""Seed counts for the unpredicted (8,4) same-side reversal in E2 (docs/narm/tierC_addendum_6.md; post hoc description, no rule).
Reads results/narm/main (published C0) and results/narm/tierC/e2_s*.jsonl; writes results/narm/tierC_describe/tierC_e2_counts.{md,json}."""
import glob, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "narm" / "tierC_describe"
NS, SEEDS = (50, 200, 800, 3200), range(12)


def rows(pattern):
    for f in sorted(glob.glob(str(ROOT / pattern))):
        for line in open(f):
            yield f, json.loads(line)


def main():
    R, files = {}, set()
    for pat in ("results/narm/main/*.jsonl", "results/narm/tierC/e2_s*.jsonl"):
        for f, r in rows(pat):
            if r["n_arms"] == 8:
                R[(r["coupling"], r["method"], r["n_links"], r["n_demos"], r["seed_idx"])] = r
                files.add(f)
    need = [(c, m, k, n, s) for c in ("C0", "C1") for m in ("FlowMatching", "MIP") for k in (2, 4) for n in NS for s in SEEDS]
    missing = [x for x in need if x not in R]
    if missing or len(R) != len(need):
        sys.exit(f"integrity: {len(missing)} missing cells, {len(R)} rows")
    v = lambda c, m, k, n, s: float(np.clip(R[(c, m, k, n, s)]["norm_success"], 0, 1))
    out = {}
    for k in (2, 4):
        for n in NS:
            out[f"({8},{k}) n={n}"] = dict(
                fm_c0=np.mean([v("C0", "FlowMatching", k, n, s) for s in SEEDS]), fm_c1=np.mean([v("C1", "FlowMatching", k, n, s) for s in SEEDS]),
                mip_c0=np.mean([v("C0", "MIP", k, n, s) for s in SEEDS]), mip_c1=np.mean([v("C1", "MIP", k, n, s) for s in SEEDS]),
                seeds_mip_above_fm_c1=int(sum(v("C1", "MIP", k, n, s) > v("C1", "FlowMatching", k, n, s) for s in SEEDS)),
                seeds_fm_c1_below_c0=int(sum(v("C1", "FlowMatching", k, n, s) < v("C0", "FlowMatching", k, n, s) for s in SEEDS)))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "scripts", "dpm", "tests"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    prov = dict(git_sha=sha, git_dirty=dirty, argv=sys.argv, inputs={str(Path(f).relative_to(ROOT)): hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sorted(files)})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(cells=out, provenance=prov), open(OUT / "tierC_e2_counts.json", "w"), indent=1, default=float)
    md = ["# E2：(8,2)、(8,4) 逐 n 的水準與 seed 計數（事後描述，沒有規則；截斷後正規化逐臂成功率，12 seed）", "",
          "| 格 | FM C0 | FM C1 | MIP C0 | MIP C1 | C1 時 MIP 高於 FM 的 seed 數 | FM 的 C1 低於 C0 的 seed 數 |", "|---|---|---|---|---|---|---|"]
    md += [f"| {c} | {d['fm_c0']:.3f} | {d['fm_c1']:.3f} | {d['mip_c0']:.3f} | {d['mip_c1']:.3f} | {d['seeds_mip_above_fm_c1']}/12 | {d['seeds_fm_c1_below_c0']}/12 |" for c, d in out.items()]
    md += ["", f"<!-- provenance: git_sha={sha} git_dirty={dirty} argv={' '.join(sys.argv)} -->"]
    (OUT / "tierC_e2_counts.md").write_text("\n".join(md) + "\n")
    print("wrote", OUT / "tierC_e2_counts.md")


if __name__ == "__main__":
    main()
