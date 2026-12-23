"""Paper v11, main-text figure: per-arm success (AUC over n) of FM and MIP under independent and same-side demonstrations.

Reads ONLY published outputs (no rows, no GPU, nothing under results/ is written):
  results/narm/posthoc5/posthoc5_diagnose.json   v5.levels  (per-configuration AUC means and 95% t intervals, FM / MIP / MIP-L, C0 / C1)
  results/narm/posthoc/posthoc_describe.json     coupling.arm  (the same levels, and the four-configuration means with their intervals);
                                                 per_config (independent-demonstration AUC at (8,2) and (8,4))
  results/narm/tierC_describe/tierC_e2.json      auc  (additional experiment E2: same-side AUC at (8,2) and (8,4); also the four paired
                                                 configurations, which must equal the two files above)
The files are cross-checked (1e-9) before anything is drawn; a mismatch stops the script with exit code 1.
The four-configuration mean is of the four paired configurations only; the two 8-arm configurations are drawn separately.
The plotted numbers are written next to the figure as JSON so that the figure can be audited without running this script.

Style follows scripts/narm_posthoc2_figs.py: DejaVu Sans 8 pt, embedded TrueType (pdf.fonttype 42), Okabe-Ito colours
(FM blue, MIP vermilion), plus different marker shapes and an x offset per method so that the figure reads in greyscale.

  python scripts/narm_v11_fig_sameside.py [--pdf paper/narm_workshop/figs/narm_sameside.pdf]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "results" / "narm" / "posthoc5" / "posthoc5_diagnose.json"
P1 = ROOT / "results" / "narm" / "posthoc" / "posthoc_describe.json"
E2 = ROOT / "results" / "narm" / "tierC_describe" / "tierC_e2.json"
PDF_DEFAULT = ROOT / "paper" / "narm_workshop" / "figs" / "narm_sameside.pdf"
CONFIGS = ["2x8", "4x4", "2x16", "4x8"]
CONFIGS8 = ["8x2", "8x4"]
E2NAME = {"FM": "FlowMatching", "MIP": "MIP"}
X0 = {"2x8": 0.0, "4x4": 1.0, "2x16": 2.0, "4x8": 3.0, "mean4": 4.35, "8x2": 5.7, "8x4": 6.7}
SERIES = (("FM", "FM", "FlowMatching", "#0072B2", "o"), ("MIP", "MIP", "MIP", "#D55E00", "s"))
XOFF = {"FM": -0.17, "MIP": +0.17}


def load():
    p5 = json.load(open(P5))
    p1 = json.load(open(P1))
    e2 = json.load(open(E2))
    lev = p5["v5"]["levels"]
    arm = p1["coupling"]["arm"]
    data = {}

    def same(a, b, what):
        for f in ("mean", "lo", "hi"):
            if abs(a[f] - b[f]) > 1e-9:
                sys.exit(f"mismatch {what} {f}: {a[f]} vs {b[f]}")

    for short, p1key in (("FM", "FlowMatching"), ("MIP", "MIP")):
        pc = arm[p1key]["per_config"]
        for c in CONFIGS:
            for cond, key in (("C0", "auc_c0"), ("C1", "auc_c1")):
                a, b = lev[f"{short}|{cond}"][c], pc[c][key]
                same(a, b, f"{short} {cond} {c}")
                data.setdefault(short, {}).setdefault(c, {})[cond] = {f: a[f] for f in ("mean", "lo", "hi")}
            # the E2 file carries the same-side AUC of the paired configurations too: it must equal the published one
            same(e2["auc"][f"{c} {E2NAME[short]}"], lev[f"{short}|C1"][c], f"E2 vs published {short} C1 {c}")
        data[short]["mean4"] = {cond: {f: arm[p1key][key][f] for f in ("mean", "lo", "hi")}
                                for cond, key in (("C0", "auc_c0"), ("C1", "auc_c1"))}
        for c in CONFIGS8:
            c0 = p1["per_config"][c]["auc_fm" if short == "FM" else "auc_mip"]
            c1 = e2["auc"][f"{c} {E2NAME[short]}"]
            data[short][c] = {"C0": {f: c0[f] for f in ("mean", "lo", "hi")}, "C1": {f: c1[f] for f in ("mean", "lo", "hi")}}
    return data


def label(c):
    n, k = c.split("x")
    return f"({n},{k})"


def draw(data, pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6})
    groups = CONFIGS + ["mean4"] + CONFIGS8
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    for g in groups:
        x0 = X0[g]
        for name, short, _, col, mk in SERIES:
            x = x0 + XOFF[name]
            c0, c1 = data[short][g]["C0"], data[short][g]["C1"]
            ax.annotate("", xy=(x, c1["mean"]), xytext=(x, c0["mean"]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, shrinkA=2.8, shrinkB=2.8, mutation_scale=7))
            for cond, d, fill in (("indep", c0, "white"), ("same", c1, col)):
                ax.errorbar([x], [d["mean"]], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]], fmt=mk, ms=4.2, mfc=fill,
                            mec=col, ecolor=col, elinewidth=0.9, capsize=1.6, capthick=0.8, zorder=3)
    ax.axhline(0.95, color="0.35", lw=0.8, ls=":")
    ax.axvline(3.6, color="0.7", lw=0.6)
    ax.axvline(5.15, color="0.7", lw=0.6)
    ax.set_xticks([X0[g] for g in groups])
    ax.set_xticklabels([label(c) for c in CONFIGS] + ["mean of\nfour"] + [label(c) for c in CONFIGS8], fontsize=7)
    ax.set_xlim(-0.6, 7.3)
    ax.set_ylim(0.60, 1.05)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.text(6.2, 1.018, "8 arms", ha="center", va="bottom", fontsize=6.5, color="0.3")
    ax.set_xlabel("configuration $(N,k)$")
    ax.set_ylabel("per-arm success (AUC)")
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    # legend: method by colour and marker, demonstrations by fill
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color="#0072B2", mfc="#0072B2", ls="", ms=4.2, label="FM"),
         Line2D([], [], marker="s", color="#D55E00", mfc="#D55E00", ls="", ms=4.2, label="MIP"),
         Line2D([], [], marker="o", color="0.25", mfc="white", ls="", ms=4.2, label="independent"),
         Line2D([], [], marker="o", color="0.25", mfc="0.25", ls="", ms=4.2, label="same-side")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=7, frameon=False, handletextpad=0.2,
              columnspacing=0.9, borderaxespad=0.15)
    fig.tight_layout(pad=0.3)
    Path(pdf).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(PDF_DEFAULT))
    o = ap.parse_args()
    data = load()
    draw(data, o.pdf)
    out = Path(o.pdf).with_suffix(".json")
    json.dump({"sources": [str(P5.relative_to(ROOT)), str(P1.relative_to(ROOT)), str(E2.relative_to(ROOT))],
               "note": "per-arm AUC means with 95% t intervals over 12 seeds; C0 independent, C1 same-side; mean4 = mean of the four paired configurations (2x8, 4x4, 2x16, 4x8); 8x2 and 8x4 = additional experiment E2 (same-side) against the published independent runs",
               "values": data}, open(out, "w"), indent=1)
    print("wrote", o.pdf, out)


if __name__ == "__main__":
    main()
