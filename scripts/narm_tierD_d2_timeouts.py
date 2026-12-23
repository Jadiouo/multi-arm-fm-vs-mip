"""Post hoc description of D2 (no rule): where the timed-out same-side FM arms at (8,4) end, and how close they came to the goal;
collision and timeout rates of FM and MIP at (8,4) in the published 12-seed runs.

Written 2026-12-23 after paper v13.1, prompted by the coach session's provisional check (.scratch/coach_v13/), which this script redoes
from committed outputs.  The paper's sentence "end at x>=0.78" uses the D2 classification threshold (scripts/narm_tierD_run.py STOP_X),
not an observed position.  Reads results/narm/tierD/d2.jsonl and d2_eplog/*.npz (git-ignored, sha256 in rows), results/narm/tierC/e2_s{0,6}.jsonl
(same-side 8-arm runs) and results/narm/main/m0_N8_s{0,6}.jsonl (published independent runs).  Writes results/narm/tierD_describe/tierD_d2_timeouts.{md,json}.
Goals are rebuilt with dpm.narm.sample_arm_tasks(300, eval_seed, 8, coupling); the rebuild is checked against the recorded events
(every successful arm must come within GOAL_TOL of its goal, no timed-out arm may).
"""
import hashlib, json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import arm, narm  # noqa: E402

OUT = ROOT / "results/narm/tierD_describe/tierD_d2_timeouts"
Q = [0, 5, 25, 50, 75, 95, 100]


def L(p):
    return [json.loads(l) for l in (ROOT / p).read_text().splitlines() if l.strip()]


def main():
    rows = [r for r in L("results/narm/tierD/d2.jsonl") if r["coupling"] == "C1"]
    assert len(rows) == 12, len(rows)
    closest, final_x, final_d = [], [], []
    ok = bad = 0
    for r in rows:
        f = ROOT / f"results/narm/tierD/d2_eplog/FM_C1_N8_L4_nd{r['n_demos']}_s{r['seed_idx']}.npz"
        z = np.load(f)
        goals = narm.sample_arm_tasks(300, r["eval_seed"], 8, "C1")[0]                      # [E,N,2]
        d = np.linalg.norm(z["traj"] - goals[:, :, None], axis=-1)                           # [E,N,T+1]
        ev = z["event"]                                                                      # 0 timeout, 1 success, 2 collision
        m = d[..., 1:].min(-1)
        ok += int((m[ev == 1] < arm.GOAL_TOL + 1e-5).sum())
        bad += int((m[ev == 1] >= arm.GOAL_TOL + 1e-5).sum()) + int((m[ev == 0] < arm.GOAL_TOL - 1e-5).sum())
        t = ev == 0
        closest.append(m[t]); final_d.append(d[..., -1][t]); final_x.append(z["traj"][..., -1, 0][t])
    assert bad == 0, bad
    closest, final_d, final_x = map(np.concatenate, (closest, final_d, final_x))
    assert len(closest) == 1894, len(closest)

    def rates(path_list, method, coupling):
        out = {}
        rs = [r for p in path_list for r in L(p) if r["method"] == method and r["n_links"] == 4 and r["n_arms"] == 8 and r["coupling"] == coupling]
        for n in (800, 3200):
            sel = [r for r in rs if r["n_demos"] == n]
            assert len(sel) == 12, (method, coupling, n, len(sel))
            out[n] = dict(fail=float(np.mean([1 - r["norm_success"] for r in sel])),
                          collision=float(np.mean([r["collision"] for r in sel])), timeout=float(np.mean([r["timeout"] for r in sel])))
        return out

    e2 = ["results/narm/tierC/e2_s0.jsonl", "results/narm/tierC/e2_s6.jsonl"]
    main_ = ["results/narm/main/m0_N8_s0.jsonl", "results/narm/main/m0_N8_s6.jsonl"]
    vals = dict(
        n_timeout_arms=int(len(closest)), goal_rebuild_consistent=ok, goal_rebuild_inconsistent=bad, goal_tol=arm.GOAL_TOL, bar_x=arm.BAR_X,
        final_x_min=float(final_x.min()), final_x_median=float(np.median(final_x)), final_x_max=float(final_x.max()),
        closest_pct={str(q): float(np.percentile(closest, q)) for q in Q},
        final_dist_pct={str(q): float(np.percentile(final_d, q)) for q in Q},
        closest_share_below={str(h): float((closest < h).mean()) for h in (0.03, 0.04, 0.05)},
        rates_same_side={"FM": rates(e2, "FlowMatching", "C1"), "MIP": rates(e2, "MIP", "C1")},
        rates_independent={"FM": rates(main_, "FlowMatching", "C0"), "MIP": rates(main_, "MIP", "C0")},
        d2_arm_counts_same_side={k: int(sum(r["split"][k] for r in rows)) for k in ("n_arms_total", "n_collision", "n_timeout", "n_failed", "n_episodes")},
    )
    c = vals["d2_arm_counts_same_side"]
    assert c["n_timeout"] == len(closest)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "scripts", "dpm"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    srcs = ["results/narm/tierD/d2.jsonl"] + e2 + main_
    prov = dict(git_sha=sha, git_dirty=dirty, argv=sys.argv, inputs={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in srcs})
    OUT.with_suffix(".json").write_text(json.dumps(dict(values=vals, provenance=prov), indent=1))
    f4 = lambda x: f"{x:.4f}"
    lines = ["# D2 事後描述：同側 FM (8,4) 逾時手臂的位置與離目標的距離（無規則）", "",
             f"- 逾時手臂 {vals['n_timeout_arms']} 個（seed 0–5，n∈{{800,3200}}）。目標重建核對：成功臂到過 {arm.GOAL_TOL} 以內 {ok} 個，不符 {bad} 個。",
             f"- 最終 x：{f4(vals['final_x_min'])}–{f4(vals['final_x_max'])}，中位數 {f4(vals['final_x_median'])}（桿在 x＝{arm.BAR_X}）。",
             "- 離目標最近距離（百分位 " + "/".join(map(str, Q)) + "）：" + "、".join(f4(v) for v in vals["closest_pct"].values()) + f"；成功門檻 {arm.GOAL_TOL}。",
             "- 最終距離（同百分位）：" + "、".join(f4(v) for v in vals["final_dist_pct"].values()) + "。",
             f"- D2 同側計數（seed 0–5，n∈{{800,3200}}）：手臂 {c['n_arms_total']}，失敗臂 {c['n_collision'] + c['n_timeout']}（撞桿 {c['n_collision']}、逾時 {c['n_timeout']}）；失敗 episode {c['n_failed']}／{c['n_episodes']}。",
             "- 最近距離低於 0.03／0.04／0.05 的比例：" + "、".join(f"{v:.3f}" for v in vals["closest_share_below"].values()) + "。", "",
             "| 示範 | 方法 | n | 失敗率 | 撞桿率 | 逾時率 |", "|---|---|---|---|---|---|"]
    for lab, key in (("同側（E2，12 seeds）", "rates_same_side"), ("獨立（已發布，12 seeds）", "rates_independent")):
        for meth in ("FM", "MIP"):
            for n, v in vals[key][meth].items():
                lines.append(f"| {lab} | {meth} | {n} | {f4(v['fail'])} | {f4(v['collision'])} | {f4(v['timeout'])} |")
    lines += ["", f"<!-- provenance: git_sha={sha} git_dirty={dirty} argv={' '.join(sys.argv)} -->", ""]
    OUT.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
