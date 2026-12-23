"""Tier B descriptive tables (docs/narm/tierB_addendum_1.md, tierB_addendum_2.md; plan docs/ANALYSIS_PLAN_narm.md s5 AUC).

DESCRIPTION ONLY: means, sds and counts. No test, no interval of a difference, no verdict. Paired (DDPM-v vs HT: same seeds / demos)
and unpaired (vs main-sweep FM / MIP seed_idx 0-3) columns are only placed side by side.
Not printed on purpose: HT final_loss (NLL/d, different scale), sample_steps, sigma.

  python scripts/narm_tierb_describe.py [--results results/narm] [--out results/narm/tierb/tierb_describe.md]

Writes <out> (markdown) and the same stem + .json, each with a provenance footer (git sha, dirty flag, argv).
A missing input file -> that table says "尚未產生" (no error). Any integrity mismatch -> only the failure list is written, no table.
"""
import argparse, json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEEDS = (0, 1, 2, 3)
NS_AUC = (50, 200, 800, 3200)
AUC_W = {50: 1, 200: 2, 800: 2, 3200: 1}          # trapezoid on log2-equispaced n, divided by 6
NS_S5 = (200, 800)
BC_CFGS = [(1, 16), (2, 8), (4, 4), (8, 2), (1, 32), (2, 16), (4, 8), (8, 4)]   # (n_arms, n_links), C0
S5_C0 = [(2, 4), (4, 4), (8, 2), (4, 8)]
S5_C1 = [(4, 4)]
M_BC, M_DDPM, M_HT, M_FM, M_MIP = "BC-MLP", "Diffusion", "HT-Policy", "FlowMatching", "MIP"
# tag -> (method, coupling, configs, ns, expected rows, sha prefix)
SPEC = {
    "tb_bc": (M_BC, "C0", BC_CFGS, NS_AUC, 128, "5b1642d"),
    "tb_ddpm_c0": (M_DDPM, "C0", S5_C0, NS_S5, 32, "5b1642d"),
    "tb_ddpm_c1": (M_DDPM, "C1", S5_C1, NS_S5, 8, "5b1642d"),
    "tb_ht_c0": (M_HT, "C0", S5_C0, NS_S5, 32, "1216fcd"),
    "tb_ht_c1": (M_HT, "C1", S5_C1, NS_S5, 8, "1216fcd"),
}


def clip01(x):
    return min(1.0, max(0.0, float(x)))


def auc(y_by_n):
    """AUC = (y50 + 2 y200 + 2 y800 + y3200) / 6, y clipped to [0,1] (plan s5)."""
    return sum(AUC_W[n] * clip01(y_by_n[n]) for n in NS_AUC) / 6.0


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else None)


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def read_dir(d):
    """rows of every *.jsonl in d, or None when the directory does not exist / has no jsonl."""
    d = Path(d)
    fs = sorted(d.glob("*.jsonl")) if d.is_dir() else []
    return [r for f in fs for r in read_jsonl(f)] if fs else None


def cell(rows, method, coupling, cfg, n):
    return sorted((r for r in rows if r["method"] == method and r["coupling"] == coupling and (r["n_arms"], r["n_links"]) == cfg
                   and r["n_demos"] == n and r["seed_idx"] in SEEDS), key=lambda r: r["seed_idx"])


def check_tierb(tag, rows):
    method, coupling, cfgs, ns, nrows, sha = SPEC[tag]
    bad = []
    if len(rows) != nrows:
        bad.append(f"{tag}: 列數 {len(rows)} != {nrows}")
    if any(r.get("git_dirty") is not False for r in rows):
        bad.append(f"{tag}: 有列 git_dirty 不是 False")
    shas = {str(r.get("git_sha"))[:7] for r in rows}
    if shas != {sha}:
        bad.append(f"{tag}: git_sha 前綴 {sorted(shas)} != {sha}")
    for cfg in cfgs:
        for n in ns:
            c = cell(rows, method, coupling, cfg, n)
            if [r["seed_idx"] for r in c] != list(SEEDS):
                bad.append(f"{tag}: 格 {cfg} n={n} 的 seed_idx={[r['seed_idx'] for r in c]}，應為 0-3 各一列")
    return bad


def check_ref(name, rows, need):
    """need: iterable of (coupling, cfg, n); FM and MIP must each have exactly seeds 0-3 in every needed cell."""
    bad = []
    for coupling, cfg, n in need:
        for m in (M_FM, M_MIP):
            got = [r["seed_idx"] for r in cell(rows, m, coupling, cfg, n)]
            if got != list(SEEDS):
                bad.append(f"{name}: {m} {coupling} {cfg} n={n} seed_idx={got}，應為 0-3 各一列")
    return bad


def stats(rows, method, coupling, cfg, n, pair=False):
    c = cell(rows, method, coupling, cfg, n)
    s = [clip01(r["norm_success"]) for r in c]
    m, sd = mean_sd(s)
    p16, _ = mean_sd([r.get("probe16_mid") for r in c])
    mmd, _ = mean_sd([r.get("mmd") for r in c])
    o = dict(n_seeds=len(c), s_arm_mean=m, s_arm_sd=sd, probe16_mid_mean=p16, mmd_mean=mmd)
    if pair:
        o["s_pair_mean"], o["s_pair_sd"] = mean_sd([clip01(r["norm_s_pair"]) for r in c])
    return o


def auc_stats(rows, method, coupling, cfg):
    per = []
    for s in SEEDS:
        y = {}
        for n in NS_AUC:
            r = [x for x in cell(rows, method, coupling, cfg, n) if x["seed_idx"] == s]
            if len(r) != 1:
                return dict(n_seeds=0, auc_mean=None, auc_sd=None)
            y[n] = r[0]["norm_success"]
        per.append(auc(y))
    m, sd = mean_sd(per)
    return dict(n_seeds=len(per), auc_mean=m, auc_sd=sd, auc_per_seed=per)


def f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def pm(m, sd):
    return "—" if m is None else (f"{m:.3f}±{sd:.3f}" if sd is not None else f"{m:.3f}")


def build(results):
    results = Path(results)
    tb = {}
    for tag in SPEC:
        p = results / "tierb" / f"{tag}.jsonl"
        tb[tag] = read_jsonl(p) if p.exists() else None
    main = read_dir(results / "main")
    c1 = read_dir(results / "c1")
    fails = []
    for tag, rows in tb.items():
        if rows is not None:
            fails += check_tierb(tag, rows)
    if main is not None and tb["tb_bc"] is not None:
        fails += check_ref("main", main, [("C0", cfg, n) for cfg in BC_CFGS for n in NS_AUC])
    if main is not None and (tb["tb_ddpm_c0"] is not None or tb["tb_ht_c0"] is not None):
        fails += check_ref("main", main, [("C0", cfg, n) for cfg in S5_C0 for n in NS_S5])
    if c1 is not None and (tb["tb_ddpm_c1"] is not None or tb["tb_ht_c1"] is not None):
        fails += check_ref("c1", c1, [("C1", cfg, n) for cfg in S5_C1 for n in NS_S5])
    out = dict(integrity_failures=fails, table1_bc=None, table2_s5_c0=None, table3_s5_c1=None, missing=[])
    if fails:
        return out
    # table 1
    if tb["tb_bc"] is None:
        out["missing"].append("tb_bc")
    else:
        t = []
        for cfg in BC_CFGS:
            t.append(dict(config=list(cfg), D=cfg[0] * cfg[1], BC=auc_stats(tb["tb_bc"], M_BC, "C0", cfg),
                          FM=auc_stats(main, M_FM, "C0", cfg) if main else None, MIP=auc_stats(main, M_MIP, "C0", cfg) if main else None))
        out["table1_bc"] = t
    # table 2 / 3
    def s5(tags, ref, coupling, cfgs, pair):
        t = []
        for cfg in cfgs:
            for n in NS_S5:
                row = dict(config=list(cfg), n=n)
                for name, tag, m in (("DDPM-v", tags[0], M_DDPM), ("HT-Policy", tags[1], M_HT)):
                    row[name] = stats(tb[tag], m, coupling, cfg, n, pair) if tb[tag] is not None else None
                row["FM"] = stats(ref, M_FM, coupling, cfg, n, pair) if ref else None
                row["MIP"] = stats(ref, M_MIP, coupling, cfg, n, pair) if ref else None
                t.append(row)
        return t
    if tb["tb_ddpm_c0"] is None and tb["tb_ht_c0"] is None:
        out["missing"] += ["tb_ddpm_c0", "tb_ht_c0"]
    else:
        out["table2_s5_c0"] = s5(("tb_ddpm_c0", "tb_ht_c0"), main, "C0", S5_C0, False)
        out["missing"] += [t for t in ("tb_ddpm_c0", "tb_ht_c0") if tb[t] is None]
    if tb["tb_ddpm_c1"] is None and tb["tb_ht_c1"] is None:
        out["missing"] += ["tb_ddpm_c1", "tb_ht_c1"]
    else:
        out["table3_s5_c1"] = s5(("tb_ddpm_c1", "tb_ht_c1"), c1, "C1", S5_C1, True)
        out["missing"] += [t for t in ("tb_ddpm_c1", "tb_ht_c1") if tb[t] is None]
    return out


def render(out, footer):
    L = []
    if out["integrity_failures"]:
        L.append("完整性失敗：" + "；".join(out["integrity_failures"]))
        L += ["", "（未印任何表）", "", footer]
        return "\n".join(L) + "\n"
    L += ["# Tier B 描述表（探索性，只描述；無檢定、無判定）", "",
          "s̃ 為截斷到 [0,1] 的 norm_success；±為 4 seeds 的樣本 sd（ddof=1）。ρ0=0.017。", ""]
    L += ["## 表 1：BC 的 AUC（附錄 1）", "",
          "AUC=(y50+2y200+2y800+y3200)/6。BC 與 FM、MIP（主掃描 seed_idx 0-3）**不成對（不同 seed 基數），只並列**。", ""]
    if out["table1_bc"] is None:
        L.append("tb_bc 尚未產生。")
    else:
        L += ["| 配置 (n_arms,n_links) | D | AUC_BC | AUC_FM | AUC_MIP |", "|---|---|---|---|---|"]
        for r in out["table1_bc"]:
            a = lambda k: pm(r[k]["auc_mean"], r[k]["auc_sd"]) if r[k] and r[k]["n_seeds"] else "—"
            L.append(f"| ({r['config'][0]},{r['config'][1]}) | {r['D']} | {a('BC')} | {a('FM')} | {a('MIP')} |")
    note = "DDPM-v 與 HT-Policy 同 seed、同示範、同評估任務（成對）；與 FM、MIP（主掃描 seed_idx 0-3）不成對。只並列。"
    for key, title, tags, pair in (("table2_s5_c0", "表 2：S5，C0（附錄 1、2）", "tb_ddpm_c0 / tb_ht_c0", False),
                                   ("table3_s5_c1", "表 3：S5，C1 (4,4)（附錄 1、2），另含 s̃_pair", "tb_ddpm_c1 / tb_ht_c1", True)):
        L += ["", f"## {title}", "", note, ""]
        t = out[key]
        if t is None:
            L.append(f"{tags} 尚未產生。")
            continue
        miss = [x for x in out["missing"] if x in tags]
        if miss:
            L += [f"{'、'.join(miss)} 尚未產生（對應欄位為 —）。", ""]
        h = "| 配置 | n | 方法 | s̃_arm | probe16_mid 平均 | chunk MMD 平均 |" + (" s̃_pair |" if pair else "")
        L += [h, "|---|---|---|---|---|---|" + ("---|" if pair else "")]
        for r in t:
            for name in ("DDPM-v", "HT-Policy", "FM", "MIP"):
                s = r[name]
                if s is None or not s["n_seeds"]:
                    cols = ["—"] * (3 + pair)
                else:
                    cols = [pm(s["s_arm_mean"], s["s_arm_sd"]), f(s["probe16_mid_mean"], 4), f(s["mmd_mean"], 4)]
                    if pair:
                        cols.append(pm(s["s_pair_mean"], s["s_pair_sd"]))
                L.append(f"| ({r['config'][0]},{r['config'][1]}) | {r['n']} | {name} | " + " | ".join(cols) + " |")
    L += ["", footer]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(ROOT / "results" / "narm"))
    ap.add_argument("--out", default=str(ROOT / "results" / "narm" / "tierb" / "tierb_describe.md"))
    a = ap.parse_args(argv)
    from dpm import provenance
    out = build(a.results)
    out["provenance"] = {k: v for k, v in provenance.capture().items()}
    md = Path(a.out)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(out, provenance.footer()))
    md.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {md} and {md.with_suffix('.json')}; integrity_failures={len(out['integrity_failures'])}; missing={out['missing']}")
    return 1 if out["integrity_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
