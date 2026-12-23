"""Post hoc description of D3 (no rule): per-N first- and second-pass all-same-side shares at t=0 and the room the first pass leaves.

Written 2026-12-23 after the D3 results and the external review v12.1 (which pointed out that the H3a threshold of 0.25 may exceed the
room left at N=8).  Reads results/narm/tierD/d3.jsonl only; writes results/narm/tierD_describe/tierD_d3_room.{md,json}.
Per seed: mean over the two configurations at N and n in {200, 800} (the same averaging as the D3 rule); room = 1 - first-pass share.
This is arithmetic on committed outputs; it returns no rule sentence and is not a test of H3a or H3b.
"""
import hashlib, json, statistics as st, subprocess, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results/narm/tierD/d3.jsonl"
OUT = ROOT / "results/narm/tierD_describe/tierD_d3_room"


def main():
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    assert len(rows) == 96, len(rows)
    out = {}
    for cp in ("C1", "C0"):
        for N in (2, 4, 8):
            per_seed = defaultdict(list)
            for r in rows:
                if r["coupling"] == cp and r["n_arms"] == N:
                    per_seed[r["seed_idx"]].append((r["t0"]["all_same_1"], r["t0"]["all_same_2"]))
            assert len(per_seed) == 4 and all(len(v) == 4 for v in per_seed.values()), (cp, N)
            a1 = [st.mean(x[0] for x in v) for v in per_seed.values()]
            a2 = [st.mean(x[1] for x in v) for v in per_seed.values()]
            room = [1 - x for x in a1]
            rise = [b - a for a, b in zip(a1, a2)]
            out[f"{cp}_N{N}"] = dict(first=st.mean(a1), second=st.mean(a2), rise=st.mean(rise), room=st.mean(room),
                                     room_min_seed=min(room), room_max_seed=max(room),
                                     rise_over_room_of_means=st.mean(rise) / st.mean(room))
    # H3b: per seed, the largest possible Delta_8 - Delta_2 given the observed Delta_2 is room_8 - Delta_2 (added after review v13 r1)
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["coupling"] == "C1":
            by[r["n_arms"]][r["seed_idx"]].append((r["t0"]["all_same_1"], r["t0"]["all_same_2"]))
    h3b_max = []
    for s_ in sorted(by[8]):
        room8 = 1 - st.mean(x[0] for x in by[8][s_])
        rise2 = st.mean(x[1] - x[0] for x in by[2][s_])
        h3b_max.append(room8 - rise2)
    out["H3b_max_possible_d8_minus_d2_by_seed"] = h3b_max
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "scripts", "results/narm/tierD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    prov = dict(git_sha=sha, git_dirty=dirty, argv=sys.argv, input=str(SRC.relative_to(ROOT)),
                input_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest())
    OUT.with_suffix(".json").write_text(json.dumps(dict(values=out, provenance=prov), indent=1))
    lines = ["# D3 事後描述：各 N 第一步、第二步的全臂同邊比例與第一步留下的空間（無規則，不是 H3a/H3b 的檢定）", "",
             "逐 seed：N 的兩個配置 × n∈{200,800} 平均（與 D3 規則同樣的平均）；空間＝1 − 第一步比例。H3a 的「consistent with」需要 Δ_N 下界 ≥ 0.25。", "",
             "| 示範 | N | 第一步 | 第二步 | 增加 | 空間（平均） | 空間（seed 最小–最大） | 增加／空間（平均之比） |", "|---|---|---|---|---|---|---|---|"]
    for k, v in out.items():
        if k.startswith('H3b'):
            continue
        cp, N = k.split("_N")
        lines.append(f"| {cp} | {N} | {v['first']:.4f} | {v['second']:.4f} | {v['rise']:.4f} | {v['room']:.4f} | "
                     f"{v['room_min_seed']:.4f}–{v['room_max_seed']:.4f} | {v['rise_over_room_of_means']:.3f} |")
    lines += ["", "H3b（consistent with 需要 Δ8−Δ2 下界 > 0.10）：在觀察到的 Δ2 下，各 seed 的 Δ8−Δ2 最大可能值（N=8 空間 − Δ2）："
              + "、".join(f"{x:.4f}" for x in h3b_max) + f"（最大 {max(h3b_max):.4f}）。"]
    lines += ["", f"<!-- provenance: git_sha={sha} git_dirty={dirty} argv={' '.join(sys.argv)} input_sha256={prov['input_sha256']} -->", ""]
    OUT.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
