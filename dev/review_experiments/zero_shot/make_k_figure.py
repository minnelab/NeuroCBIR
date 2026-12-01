"""
Zero-shot disease classification vs. number of retrieved neighbours k (appendix figure, review round 1).
Inputs: results/*_kext.json (k up to 10000) produced by dev/zero_shot/scripts/evaluate_retrieval_disease.py (with the NaN fix).
Outputs (refuses to overwrite): figures/zero_shot_disease_vs_k.{pdf,png}, figures/zero_shot_disease_vs_k.csv

Usage: python -m dev.review_experiments.zero_shot.make_k_figure [out_dir_name]
  (default out_dir_name "figures"; two panels side by side, for a full-width figure*)
"""
import os
import sys
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(HERE, "results"), os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "figures")
K_REPORTED = 500
# k = 10000 is kept in the CSV but not plotted: it is >= the number of reference scans of other subjects in the
# CN/AD set (~9k) and close to it in the 3-class set (~12k), where the inverse-prior rule degenerates (the
# query class, missing its own subject, always gets the lowest score).
K_MAX_PLOT = 5000
# k = max (all scans of other subjects; ~9k for CN/AD, ~12k for CN/MCI/AD) is drawn at a nominal position
# after an axis break, not at its actual k.
X_KMAX = 30000
X_BREAK = 12000
# (panel, json file, region key, label, style)
CURVES = [
    ("3class", "wb_3class_all_kext.json", "whole_brain", "Whole-brain", dict(color="black", lw=1.5, marker="o")),
    ("3class", "wb_3class_aibl_kext.json", "whole_brain", "Whole-brain (AIBL queries)", dict(color="black", lw=1, ls="--", marker="o", mfc="white")),
    ("3class", "regions_3class_all_kext.json", "Left-Hippocampus", "Left-Hippocampus", dict(color="tab:blue", lw=1, marker="s")),
    ("3class", "regions_3class_all_kext.json", "Left-Amygdala", "Left-Amygdala", dict(color="tab:red", lw=1, marker="^")),
    ("3class", "regions_3class_all_kext.json", "Left-Thalamus", "Left-Thalamus", dict(color="tab:green", lw=1, marker="v")),
    ("3class", "regions_3class_all_kext.json", "Left-Lateral-Ventricle", "Left-Lateral-Ventricle", dict(color="tab:purple", lw=1, marker="D")),
    ("cnad", "wb_cnad_all_kext.json", "whole_brain", "Whole-brain", dict(color="black", lw=1.5, marker="o")),
    ("cnad", "wb_cnad_aibl_kext.json", "whole_brain", "Whole-brain (AIBL queries)", dict(color="black", lw=1, ls="--", marker="o", mfc="white")),
    ("cnad", "regions_cnad_all_kext.json", "Left-Hippocampus", "Left-Hippocampus", dict(color="tab:blue", lw=1, marker="s")),
    ("cnad", "regions_cnad_all_kext.json", "Left-Amygdala", "Left-Amygdala", dict(color="tab:red", lw=1, marker="^")),
    ("cnad", "regions_cnad_all_kext.json", "Left-Thalamus", "Left-Thalamus", dict(color="tab:green", lw=1, marker="v")),
    ("cnad", "regions_cnad_all_kext.json", "Left-Lateral-Ventricle", "Left-Lateral-Ventricle", dict(color="tab:purple", lw=1, marker="D")),
]
PANELS = {"3class": ("CN / MCI / AD", 100 / 3), "cnad": ("CN / AD", 50.0)}


def main():
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png", "csv"):
        if os.path.exists(os.path.join(OUT, f"zero_shot_disease_vs_k.{ext}")):
            raise FileExistsError(os.path.join(OUT, f"zero_shot_disease_vs_k.{ext}"))
    rows = []
    for panel, f, region, label, _ in CURVES:
        # *_kext.json: k = 1 ... 10000; *_kmax.json: k = 100000 (> database size, i.e. all scans of other subjects)
        for src, is_max in ((f, False), (f.replace("_kext.json", "_kmax.json"), True)):
            d = json.load(open(os.path.join(RES, src)))[region]
            for k, v in d.items():
                rows.append(dict(task=panel, curve=label, region=region, source=src, k=int(k), k_is_max=is_max,
                                 bacc=100 * v["balanced_accuracy"], mf1=100 * v["f1_macro"], n_queries=v["n_samples"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "zero_shot_disease_vs_k.csv"), index=False)
    kmax = df[df.k_is_max]
    if not (kmax.bacc == 0).all():  # the endpoint drawing below assumes BAcc = 0 at k = max
        raise ValueError(f"BAcc at k = max is not 0 for all curves:\n{kmax[['task', 'curve', 'bacc']]}")

    cm = 1 / 2.54
    with plt.style.context("default"), plt.rc_context({"font.size": 7}):
        fig, axes = plt.subplots(1, 2, figsize=(17.8 * cm, 6.5 * cm))  # side by side, full text width
        for ax, (panel, (title, chance)) in zip(axes, PANELS.items()):
            for p, f, region, label, style in CURVES:
                if p != panel:
                    continue
                g = df[(df.task == panel) & (df.curve == label) & (df.k <= K_MAX_PLOT)].sort_values("k")
                ax.plot(g.k, g.bacc, markersize=3, label=label, **style)
            ax.axhline(chance, color="0.6", lw=0.8, ls=":", label="Chance level")
            # k = max endpoint (BAcc = 0): keep the y-axis limits of the curves and draw the endpoint at the
            # bottom of the axis; each curve continues from k = 5000 to it with a dotted segment.
            ylim = ax.get_ylim()
            y_end = ylim[0] + 0.015 * (ylim[1] - ylim[0])
            for p, f, region, label, style in CURVES:
                if p != panel:
                    continue
                g = df[(df.task == panel) & (df.curve == label) & (df.k == K_MAX_PLOT)]
                ax.plot([K_MAX_PLOT, X_KMAX], [g.bacc.iloc[0], y_end], color=style["color"],
                        lw=style.get("lw", 1), ls=":", zorder=2)
            ax.plot([X_KMAX], [y_end], marker="v", color="black", markersize=5, linestyle="none", zorder=4,
                    clip_on=False, label="$k$ = max (BAcc = 0%)")
            ax.text(X_KMAX * 1.25, y_end, "0%", ha="left", va="center", fontsize=6, clip_on=False)
            ax.set_ylim(ylim)
            # axis-break marks on the x-axis between k = 5000 and k = max
            for dx in (0.93, 1.07):
                ax.plot([X_BREAK * dx / 1.1, X_BREAK * dx * 1.1], [-0.025, 0.025], color="black", lw=0.8,
                        transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)
            ax.axvline(K_REPORTED, color="0.75", lw=1, ls="--", zorder=0)
            ax.text(K_REPORTED * 1.08, 0.03, f"$k$ = {K_REPORTED}", transform=ax.get_xaxis_transform(),
                    ha="left", va="bottom", color="0.4", fontsize=6)
            ax.set_xscale("log")
            ax.set_xlabel("Number of retrieved neighbors $k$")
            ax.set_xticks([1, 10, 100, 1000, X_KMAX])
            ax.set_xticklabels(["1", "10", "100", "1000", "max"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator(
                [m * 10 ** e for e in range(0, 4) for m in range(2, 10) if m * 10 ** e <= K_MAX_PLOT]))
            ax.set_xlim(0.7, X_KMAX * 1.5)
            ax.set_ylabel("Balanced accuracy (%)")
            ax.set_title(title, fontweight="bold")
            ax.grid(axis="both", color="0.95", linestyle="solid", linewidth=1.0)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
        plt.tight_layout(rect=[0, 0.16, 1, 1], w_pad=2.0)
        fig.savefig(os.path.join(OUT, "zero_shot_disease_vs_k.pdf"), format="pdf", bbox_inches="tight", pad_inches=0)
        fig.savefig(os.path.join(OUT, "zero_shot_disease_vs_k.png"), dpi=200, bbox_inches="tight", pad_inches=0)
    print(df.pivot_table(index=["task", "curve"], columns="k", values="bacc").round(1).to_string())


if __name__ == "__main__":
    main()
