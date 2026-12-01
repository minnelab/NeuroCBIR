"""
Manuscript figures for the region-level IG attribution (inputs from ig_region_attribution.py / ig_region_stats.py).

  fig_ig_composition.pdf : share of the explained similarity change (delta_s) vs share of volume for
                           outside-image, unlabeled in-image and labeled voxels (neighbour pairs, mean over queries).
  fig_ig_regions.pdf     : median excess attribution E_R (95% bootstrap CI) for regions with q_E < 0.05,
                           top N positive and top N negative (two panels; default N = 20).
  fig_ig_maps.pdf        : (a) median E_R painted on one test query's segmentation (q_E < 0.05; others grey),
                           (b) voxel-wise mean signed IG over neighbour pairs (noisy at voxel level; for reference).

Usage: python -m ...make_ig_figures <in_dir> [--n_top 20] [--only regions]   (writes <in_dir>/figures/, refuses to overwrite)
"""
import os
import argparse
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

POS, NEG, MUTED = "#c0392b", "#2c6fbb", "#8a8a85"   # diverging poles (red = above volume share, blue = below)
SPECIAL = ["outside_image", "unlabeled_in_image", "other_labeled"]
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})


def pretty(r):
    m = re.match(r"ctx-(lh|rh)-(.*)", r)
    if m:
        return f"{'L' if m[1] == 'lh' else 'R'} {m[2]} (ctx)"
    m = re.match(r"(Left|Right)-(.*)", r)
    if m:
        return f"{m[1][0]} {m[2].replace('-', ' ').lower()}"
    return r.replace("-", " ").replace("_", " ")


def composition(st, out):
    s = st.set_index("region")
    labeled_share = 1 - s.loc[SPECIAL[:2], "share_mean"].sum()
    labeled_vol = 1 - s.loc[SPECIAL[:2], "vol_frac_mean"].sum()
    cats = ["Outside brain image", "Unlabeled, in image", "Labeled regions"]
    share = [s.at["outside_image", "share_mean"], s.at["unlabeled_in_image", "share_mean"], labeled_share]
    vol = [s.at["outside_image", "vol_frac_mean"], s.at["unlabeled_in_image", "vol_frac_mean"], labeled_vol]
    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    y = np.arange(len(cats))
    ax.barh(y - 0.19, share, 0.36, color=POS, label="Share of $\\Delta s$")
    ax.barh(y + 0.19, vol, 0.36, color=MUTED, label="Share of volume")
    for yi, a, v in zip(y, share, vol):
        ax.text(a + 0.01, yi - 0.19, f"{a:.2f}", va="center")
        ax.text(v + 0.01, yi + 0.19, f"{v:.2f}", va="center")
    ax.set_yticks(y, cats)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("Fraction (mean over queries)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_ig_composition.pdf"))
    fig.savefig(os.path.join(out, "fig_ig_composition.png"), dpi=200)


def regions(st, out, n_top):
    """Two panels (most positive / most negative significant E_R), styled like dev/figures/top_20_structures.pdf."""
    named = st[~st.region.isin(SPECIAL) & (st.q_E < 0.05)]
    pos = named[named.E_median > 0].nlargest(n_top, "E_median")
    # 20 most negative, displayed from least to most negative (continues the descending order of the positive panel)
    neg = named[named.E_median < 0].nsmallest(n_top, "E_median").sort_values("E_median", ascending=False)
    if len(pos) < n_top or len(neg) < n_top:
        print(f"WARNING: only {len(pos)} positive / {len(neg)} negative regions with q < 0.05")
    cm = 1 / 2.54
    with plt.style.context("default"), plt.rc_context({"font.size": 7}):
        fig, axes = plt.subplots(2, 1, figsize=(8 * cm, 15 * cm), sharex=True)
        for ax, d, title in [(axes[0], pos, f"Top {len(pos)} positive excess attribution"),
                             (axes[1], neg, f"Top {len(neg)} negative excess attribution")]:
            y = np.arange(len(d))
            ax.axvline(0, color="0.6", linewidth=0.8, zorder=1)  # reference line E_R = 0
            ax.hlines(y, d.E_ci_lo, d.E_ci_hi, colors="blue", linewidth=1.5, alpha=0.5, label="95% CI", zorder=2)
            ax.plot(d.E_median, y, "s", color="black", markersize=3, linestyle="none", label="Median $E_R$",
                    zorder=3)  # forest-plot style point estimate
            ax.set_yticks(y)
            ax.set_yticklabels(d.region, fontsize=6)
            ax.invert_yaxis()
            ax.set_xscale("symlog", linthresh=1e-3)  # same axis as the first version of this figure
            ax.grid(axis="x", color="0.95", linestyle="solid", linewidth=1.5)
            ax.set_axisbelow(True)
            ax.set_title(title, fontweight="bold")
            for s in ("top", "right", "bottom"):
                ax.spines[s].set_visible(False)
        # light grey guide line from the region label (left edge of the axis) to the median E_R
        xlim = axes[0].get_xlim()
        for ax, d in [(axes[0], pos), (axes[1], neg)]:
            ax.hlines(np.arange(len(d)), xlim[0], d.E_median, colors="0.85", linewidth=0.6, zorder=0.8)
        axes[0].set_xlim(xlim)  # shared axis: keep the limits of the plotted data
        # one shared symmetric-log x-axis for both panels (linear for |E_R| < 1e-3)
        axes[0].xaxis.set_ticks_position("none")
        axes[1].set_xlabel("Excess attribution $E_R$ (median, 95% CI)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h[::-1], l[::-1], loc="lower center", bbox_to_anchor=(0.5, 0.016), ncol=2, frameon=False)
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        fig.savefig(os.path.join(out, "fig_ig_regions.pdf"), format="pdf", bbox_inches="tight", pad_inches=0)
        fig.savefig(os.path.join(out, "fig_ig_regions.png"), dpi=200, bbox_inches="tight", pad_inches=0)


def views(v, c):
    """Sagittal / axial / coronal slices through c, displayed upright (orientation checked on the baseline image)."""
    return [(v[c[0]], "upper"), (v[:, c[1]].T, "lower"), (v[:, :, c[2]].T, "upper")]


def maps(in_dir, out, st):
    """Region-level map: each Use==1 region painted with its median E_R (non-significant regions grey),
    shown on the segmentation of the first query in pairs.csv; plus the voxel-wise mean IG (neighbours) for reference."""
    from dev.review_experiments.interpretability.ig_region_attribution import load_tables, load_scans
    pairs = pd.read_csv(os.path.join(in_dir, "pairs.csv"))
    qguid = pairs["query"].iloc[0]
    ds, _ = load_tables()
    qi = int(ds.index[ds.GUID == qguid][0])
    scan = load_scans(ds, [qi])[qi]
    img, seg = scan["images"].astype(np.float32) / 255, scan["segmentations"]
    reg = pd.read_csv(os.path.join(in_dir, "region_attributions.csv"), usecols=["region", "MapID"]).drop_duplicates()
    reg = reg[~reg.region.isin(SPECIAL)].merge(st, on="region")
    emap = np.full(seg.shape, np.nan, np.float32)
    sig = np.zeros(seg.shape, bool)
    for _, r in reg.iterrows():
        m = seg == r.MapID
        emap[m] = r.E_median
        sig[m] = r.q_E < 0.05
    ns = np.where(np.isin(seg, reg.MapID) & ~sig, 1.0, np.nan)
    emap[~sig] = np.nan
    # side of the volume holding the Left labels (to annotate L/R; not assumed)
    lid = reg.loc[reg.region == "Left-Cerebral-White-Matter", "MapID"].iloc[0]
    left_low = np.argwhere(seg == lid)[:, 0].mean() < seg.shape[0] / 2
    c = [int(x) for x in np.argwhere(np.isin(seg, reg.MapID)).mean(0)]
    ig = np.load(os.path.join(in_dir, "mean_maps.npz"))["mean_neighbor"]
    lim_e = np.nanpercentile(np.abs(emap), 99)
    lim_ig = np.percentile(np.abs(ig), 99.5)
    # Paper style (as make_similarity_examples.py): default style, 7 pt, full text width (17.8 cm), bold "(A)" panel
    # titles, white "(A.1)" sub-panel labels. Columns share one pixel scale (width ratios = slice widths).
    cm = 1 / 2.54
    widths = [vw.shape[1] for vw, _ in views(img, c)]
    ratios = widths + [0.04 * sum(widths)]
    row_px = max(vw.shape[0] for vw, _ in views(img, c))
    # explicit grid margins (matplotlib's default left/right = 0.125/0.9 would leave the figure ~15% too narrow);
    # figure height derived from the slice sizes so that the slices fill the width
    fig_w, left, right, bottom, top, ws, hs = 17.8 * cm, 0.0, 0.93, 0.0, 0.92, 0.04, 0.12
    px = (right - left) * fig_w / (1 + 0.75 * ws) / sum(ratios)  # inches per voxel
    fig_h = (2 + hs) * row_px * px / (top - bottom)
    with plt.style.context("default"), plt.rc_context({"font.size": 7, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = fig.add_gridspec(2, 4, width_ratios=ratios, wspace=ws, hspace=hs, left=left, right=right,
                              bottom=bottom, top=top)
        axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(2)])
        for j, ((a, o), (e, _), (n, _), (g, _)) in enumerate(zip(views(img, c), views(emap, c), views(ns, c),
                                                                 views(ig, c))):
            ax = axes[0, j]
            ax.imshow(a, cmap="gray", vmin=0, vmax=1, origin=o)
            # non-significant regions (q >= 0.05): opaque uniform light grey, distinct from unlabeled anatomy
            ax.imshow(n, cmap=matplotlib.colors.ListedColormap(["#c8c8c8"]), vmin=0, vmax=1, origin=o)
            im0 = ax.imshow(e, cmap="RdBu_r", norm=matplotlib.colors.SymLogNorm(1e-3, vmin=-lim_e, vmax=lim_e),
                            origin=o)
            ax = axes[1, j]
            ax.imshow(a, cmap="gray", vmin=0, vmax=1, origin=o, alpha=0.4)
            im1 = ax.imshow(g, cmap="RdBu_r", vmin=-lim_ig, vmax=lim_ig, alpha=0.85, origin=o)
            for i, letter in enumerate("AB"):
                txt = "w" if i == 0 else "k"  # row B is drawn on a light background
                axes[i, j].text(0.03, 0.985, f"({letter}.{j + 1})", transform=axes[i, j].transAxes, ha="left",
                                va="top", color=txt, fontweight="bold", fontsize=6)
                if j > 0:  # axial and coronal: horizontal axis is volume axis 0
                    axes[i, j].text(0.03, 0.02, "L" if left_low else "R", transform=axes[i, j].transAxes,
                                    color=txt, fontsize=6)
                    axes[i, j].text(0.97, 0.02, "R" if left_low else "L", transform=axes[i, j].transAxes,
                                    color=txt, fontsize=6, ha="right")
        for ax in axes.ravel():
            ax.set_axis_off()
        # titles and column headers placed from the grid rows (the tallest slice fills its row, so axes-relative
        # titles would overlap it)
        row_top = [gs[i, 0].get_position(fig).y1 for i in range(2)]
        for j, title in enumerate(["Sagittal", "Axial", "Coronal"]):
            x = gs[0, j].get_position(fig)
            fig.text((x.x0 + x.x1) / 2, row_top[0] + 0.006, title, ha="center", va="bottom", fontweight="bold",
                     fontsize=6.5)
        fig.text(left, row_top[0] + 0.035, "(A) Region-level median excess attribution $E_R$", fontweight="bold",
                 va="bottom")
        fig.text(left, row_top[1] + 0.008, "(B) Voxel-level mean IG over query–neighbor pairs",
                 fontweight="bold", va="bottom")
        cb0 = fig.colorbar(im0, cax=fig.add_subplot(gs[0, 3]))
        cb0.set_label("$E_R$")
        cb1 = fig.colorbar(im1, cax=fig.add_subplot(gs[1, 3]))
        cb1.formatter.set_useMathText(True)  # "x10^-6" instead of "1e-6"
        cb1.formatter.set_powerlimits((-2, 2))
        cb1.update_ticks()
        cb1.set_label("Mean IG per voxel")
        for cb in (cb0, cb1):
            cb.outline.set_linewidth(0.5)
            cb.ax.tick_params(width=0.5, length=2)
        fig.savefig(os.path.join(out, "fig_ig_maps.pdf"), bbox_inches="tight", pad_inches=0.01, dpi=300)
        fig.savefig(os.path.join(out, "fig_ig_maps.png"), dpi=200, bbox_inches="tight", pad_inches=0.01)
    print(f"maps: query {qguid}, slice centre {c}, Left labels at low axis-0 index: {left_low}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("in_dir")
    p.add_argument("--n_top", type=int, default=20)
    p.add_argument("--only", choices=["composition", "regions", "maps"], default=None,
                   help="regenerate a single figure (refuses if that figure already exists)")
    p.add_argument("--out_name", default="figures", help="output sub-directory of in_dir")
    a = p.parse_args()
    out = os.path.join(a.in_dir, a.out_name)
    figs = [a.only] if a.only else ["composition", "regions", "maps"]
    for f in figs:
        if os.path.exists(os.path.join(out, f"fig_ig_{f}.pdf")):
            raise FileExistsError(f"{out}/fig_ig_{f}.pdf")  # move earlier versions explicitly before re-running
    os.makedirs(out, exist_ok=True)
    st = pd.read_csv(os.path.join(a.in_dir, "stats", "region_stats.csv"))
    if "composition" in figs:
        composition(st, out)
    if "regions" in figs:
        regions(st, out, a.n_top)
    if "maps" in figs:
        maps(a.in_dir, out, st)
    print("written:", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
