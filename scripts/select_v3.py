"""Mechanical execution of ANALYSIS_PLAN_v3 s2.4 (one-SE rule, priority order, sensitivity trigger) on the 16 tuning jsonl files
results/s1/tune_<A..H>_<fixed|jit>.jsonl. No judgement calls: every comparison is done on values rounded to 4 decimals.
Writes results/s1/select_v3.json and prints markdown tables (s8 of the plan)."""
import json, math, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpm import provenance  # noqa: E402
OUT = ROOT / "results" / "s1"
CFG = {"A": (1e-3, "minmax", 256), "B": (1e-3, "minmax", 512), "C": (1e-3, "zscore", 256), "D": (1e-3, "zscore", 512),
       "E": (3e-4, "minmax", 256), "F": (3e-4, "minmax", 512), "G": (3e-4, "zscore", 256), "H": (3e-4, "zscore", 512)}
ORDER = list(CFG)                                   # priority A > B > ... > H
METHODS = [("BC-MLP", "BC-MLP"), ("MIP", "MIP"), ("Diffusion", "DDPM-v"), ("FlowMatching", "FM")]
VERS = ["fixed", "jit"]
LINKS, NDEMOS, SEEDS = (3, 8, 20), (50, 800), (0, 1, 2)
R = lambda x: round(x, 4)


def load():
    rows, dup, bad = {}, 0, []
    n = 0
    for c in ORDER:
        for v in VERS:
            f = OUT / f"tune_{c}_{v}.jsonl"
            if not f.exists():
                bad.append(f"missing file {f.name}")
                continue
            for l in f.read_text().splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                n += 1
                k = (c, v, r["method"], r["n_links"], r["n_demos"], r["seed_idx"])
                if k in rows:
                    dup += 1
                lr, an, w = CFG[c]
                ok = (r.get("lr", 1e-3) == lr and r.get("act_norm", "minmax") == an and r.get("width", 256) == w
                      and r["steps"] == 24000 and r["bar_half"] == 0.16 and r["T"] == 60 and r["eval_eps"] == 100 and r["probe_n"] == 1000
                      and r["device"] == "cuda" and r["seed"] == 130000 + r["seed_idx"] and r["eval_seed"] == 130500 + r["seed_idx"]
                      and r["demo_seed"] == 230000 + r["seed_idx"] and r.get("sample_steps", 20) == 20
                      and (r["q0_jitter"] == 0.02 and r.get("q0_jitter_train") is True and r.get("q0_jitter_mode", "full") == "full" if v == "jit"
                           else r["q0_jitter"] == 0.0 and not r.get("q0_jitter_train", False)))
                if not ok:
                    bad.append(f"bad params {k}")
                rows[k] = r
    return rows, n, dup, bad


def one_se(sbar, m, cells, ses_n):
    """sbar[(m,c,cell)] -> s. cells = list of cell keys. Returns dict with S, c*, K, per-c d/SE, pick."""
    S = {c: R(sum(sbar[(m, c, i)] for i in cells) / len(cells)) for c in ORDER}
    best = max(S.values())
    cstar = next(c for c in ORDER if S[c] == best)             # ties -> priority order
    K, info = [cstar], {}
    for c in ORDER:
        if c == cstar:
            continue
        d = [sbar[(m, cstar, i)] - sbar[(m, c, i)] for i in cells]
        dbar = st.mean(d)
        se = st.stdev(d) / math.sqrt(len(d))
        inK = R(dbar) == 0 or R(dbar) < R(se)
        info[c] = (R(dbar), R(se), inK)
        if inK:
            K.append(c)
    pick = next(c for c in ORDER if c in K)
    return S, cstar, K, info, pick


def main():
    rows, n, dup, bad = load()
    sbar = {}
    missing = []
    for m, _ in METHODS:
        for c in ORDER:
            for v in VERS:
                for D in LINKS:
                    for nd in NDEMOS:
                        vals = []
                        for s in SEEDS:
                            r = rows.get((c, v, m, D, nd, s))
                            if r is None:
                                missing.append((c, v, m, D, nd, s))
                            else:
                                vals.append(r["norm_success"])
                        if len(vals) == 3:
                            sbar[(m, c, (v, D, nd))] = sum(vals) / 3
    exp_min = min(r["expert_success"] for r in rows.values())
    seeds_tr = sorted({r["seed"] for r in rows.values()})
    seeds_ev = sorted({r["eval_seed"] for r in rows.values()})
    seeds_dm = sorted({r["demo_seed"] for r in rows.values()})
    comp = dict(rows=n, expected=1152, duplicates=dup, missing=len(missing), problems=bad[:20], n_problems=len(bad), expert_min=exp_min,
                train_seeds=[seeds_tr[0], seeds_tr[-1], len(seeds_tr)], eval_seeds=[seeds_ev[0], seeds_ev[-1], len(seeds_ev)],
                demo_seeds=[seeds_dm[0], seeds_dm[-1], len(seeds_dm)])
    print("COMPLETENESS", json.dumps(comp))
    if n != 1152 or dup or missing or bad:
        sys.exit("integrity check failed; stop and report (plan s2.5)")
    all_cells = [(v, D, nd) for v in VERS for D in LINKS for nd in NDEMOS]
    res = {}
    for m, name in METHODS:
        S, cstar, K, info, shared = one_se(sbar, m, all_cells, 12)
        sd12 = {c: R(st.stdev([sbar[(m, c, i)] for i in all_cells]) / math.sqrt(12)) for c in ORDER}
        per = {}
        for v in VERS:
            cells = [x for x in all_cells if x[0] == v]
            Sv, cs_v, Kv, infov, cv = one_se(sbar, m, cells, 6)
            ent = dict(S=Sv, cstar=cs_v, K=Kv, c_v=cv, differs=cv != shared)
            if cv != shared:
                e = [sbar[(m, cv, i)] - sbar[(m, shared, i)] for i in cells]
                ebar, se_e = st.mean(e), st.stdev(e) / math.sqrt(6)
                ent.update(ebar=R(ebar), se_e=R(se_e), trigger=bool(ebar > 0 and R(ebar) >= R(se_e)))
            else:
                ent.update(trigger=False)
            ent["rerun"] = bool(ent["trigger"] and name in ("FM", "MIP"))
            per[v] = ent
        res[name] = dict(S=S, S_se_over_cells=sd12, cstar=cstar, K=K, dSE=info, shared=shared, per_version=per)
    json.dump(dict(completeness=comp, result=res, meta=provenance.capture()), open(OUT / "select_v3.json", "w"), indent=1, default=list)
    # ---- markdown ----
    print("\n## S(m,c) and SE of S over the 12 cells (sd/sqrt12)")
    print("| method | " + " | ".join(f"S({c})" for c in ORDER) + " |\n|---|" + "---|" * 8)
    for _, name in METHODS:
        r = res[name]
        print(f"| {name} | " + " | ".join(f"{r['S'][c]:.4f} (±{r['S_se_over_cells'][c]:.4f})" for c in ORDER) + " |")
    print("\n## one-SE detail: c*, d/SE per c, K")
    for _, name in METHODS:
        r = res[name]
        print(f"{name}: c*={r['cstar']} K={''.join(r['K'])} shared={r['shared']}  " +
              "; ".join(f"{c}: {d:.4f}/{s:.4f}{'*' if k else ''}" for c, (d, s, k) in r["dSE"].items()))
    print("\n## sensitivity")
    for _, name in METHODS:
        for v in VERS:
            e = res[name]["per_version"][v]
            print(f"{name} {v}: c_v={e['c_v']} (c*_v={e['cstar']}, K_v={''.join(e['K'])}) shared={res[name]['shared']} differs={e['differs']} "
                  + (f"ebar={e['ebar']:.4f} SE_e={e['se_e']:.4f} " if e['differs'] else "") + f"trigger={e['trigger']} rerun={e['rerun']}")


if __name__ == "__main__":
    main()
