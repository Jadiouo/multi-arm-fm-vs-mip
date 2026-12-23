"""E1 stratification check (post hoc, no rule): does the side an arm was assigned for demonstrations (the side used to split
donors into same-side / opposite-side in docs/narm/tierC_addendum_6.md) predict the side the same-side MIP arm actually takes?
Uses the shuffle variant's realized crossing y (the only per-arm side logged). Writes results/narm/tierC_describe/tierC_e1_sidecheck.{md,json}."""
import collections, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import narm  # noqa: E402

E1 = ROOT / "results" / "narm" / "tierC" / "e1"
OUT = ROOT / "results" / "narm" / "tierC_describe"


def main():
    rows = [json.loads(l) for l in open(E1 / "e1.jsonl") if l.strip()]
    by, inputs = collections.defaultdict(lambda: [0, 0]), {}
    for r in rows:
        if r["coupling"] != "C1" or r["model"] != "MIP":
            continue
        p = E1 / r["eplog"]["path"]
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if "sha256" in r["eplog"] and r["eplog"]["sha256"] != h:
            sys.exit(f"integrity: {p} sha256 mismatch")
        inputs[str(p.relative_to(ROOT))] = h
        cy = np.load(p)["shuffle_cross_y"]
        _, sides, _ = narm.sample_arm_tasks(r["eval_eps"], r["eval_seed"], r["n_arms"], "C1")
        k = f"({r['n_arms']},{r['n_links']}) n={r['n_demos']}"
        for i in range(r["n_arms"]):
            ok = np.isfinite(cy[i])
            by[k][0] += int((np.sign(cy[i][ok]) == sides[ok, i]).sum())
            by[k][1] += int(ok.sum())
    tot = [sum(v[0] for v in by.values()), sum(v[1] for v in by.values())]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "scripts", "dpm"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    res = dict(overall=dict(agree=tot[0], n=tot[1], share=tot[0] / tot[1]),
               cells={k: dict(agree=v[0], n=v[1], share=v[0] / v[1]) for k, v in sorted(by.items())},
               provenance=dict(git_sha=sha, git_dirty=dirty, argv=sys.argv, inputs=inputs))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "tierC_e1_sidecheck.json", "w"), indent=1)
    sh = [v["share"] for v in res["cells"].values()]
    md = ["# E1 分層檢查（事後描述，沒有規則）：指派側別與同側 MIP 實際過桿側別（shuffle）的一致率", "",
          f"- 全部：{tot[0]}／{tot[1]}＝{tot[0]/tot[1]:.4f}；各格範圍 {min(sh):.3f}–{max(sh):.3f}（{len(sh)} 格）",
          "- 讀法：指派側別只用來產生示範，策略看不到；一致率約 0.5 表示用它把捐贈回合分成同側／相反側，等於隨機切半。", "",
          f"<!-- provenance: git_sha={sha} git_dirty={dirty} argv={' '.join(sys.argv)} -->"]
    (OUT / "tierC_e1_sidecheck.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:3]))


if __name__ == "__main__":
    main()
