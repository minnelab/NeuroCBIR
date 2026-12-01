"""
Appendix figure (review round 1): NeuroCBIR cross-subject similarity vs. MS-SSIM, with example brains.

Data: the MS-SSIM sample used for rho_MS-SSIM (original/ms_ssim_sample.csv: 270 queries x ~15,300 references) and the
NeuroCBIR whole-brain embeddings (eval__d_32__ahn_02__lsn_02__asn_02__pn_005). Pool and filters as run_sim_eval
(useable, mislabel == 0, valid_seg). References from the query's own subject are excluded.

One row per dataset (OASIS3, MIRIAD, SLIM). Query selection rule (no hand picking): among the dataset's queries in the
MS-SSIM sample, a query close to the median per-query Spearman correlation between NeuroCBIR rank and MS-SSIM (see PICK).
Left: MS-SSIM vs NeuroCBIR rank (rank among the query's cross-subject references in the sample, 1 = most similar),
with the per-query rho (shown references marked). Right: query and references at ranks 1, 100, 1000, 10000
(coronal above axial mid-slices, as in example_brain_retrieval.pdf).

Outputs (refuse to overwrite): <out_dir>/similarity_examples.{pdf,png}, selection.csv
Usage: python -m dev.review_experiments.reidentification.make_similarity_examples
"""
import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dev.review_experiments.interpretability.ig_region_attribution import load_tables, load_scans, DATA

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = [("A", "oasis3", "OASIS3"), ("B", "miriad", "MIRIAD"), ("C", "slim", "SLIM")]
RANKS = [1, 100, 1000, 10000]
MARK_COLOR = "black"
# Per dataset: which query to show, as the position in the ordering by |rho - dataset median rho|
# (0 = the query closest to the median). OASIS3 uses the second-closest (user request, review round 1).
PICK = {"A": 1, "B": 0, "C": 0}


def tile(img):
    """Coronal (top) above axial (bottom) mid-slices, both displayed upright (orientation checked for the IG figures)."""
    c = [s // 2 for s in img.shape]
    cor = img[:, :, c[2]].T                 # superior at the top
    axl = np.flipud(img[:, c[1]].T)         # anterior at the top
    return np.vstack([cor, axl])


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    for f in ("similarity_examples.pdf", "similarity_examples.png", "selection.csv"):
        if os.path.exists(os.path.join(a.out_dir, f)):
            raise FileExistsError(os.path.join(a.out_dir, f))
    ds, En = load_tables()
    g2i = pd.Series(ds.index.values, index=ds.GUID.values)
    subj = ds.subject.astype(str).to_numpy()
    proj = ds.project.astype(str).str.lower().to_numpy()
    ms = pd.read_csv(os.path.join(DATA, "original", "ms_ssim_sample.csv"))
    ms["query_guid"] = ms.query_guid.astype(str)
    ms["reference_guid"] = ms.reference_guid.astype(str)
    ms = ms[ms.query_guid.isin(g2i.index) & ms.reference_guid.isin(g2i.index)]
    qi, ri = g2i[ms.query_guid].to_numpy(), g2i[ms.reference_guid].to_numpy()
    ms = ms.assign(qi=qi, ri=ri, cos=np.einsum("ij,ij->i", En[qi], En[ri]))
    ms = ms[subj[ms.qi] != subj[ms.ri]]  # cross-subject pairs only
    ms = ms.sort_values(["query_guid", "cos"], ascending=[True, False])
    ms["rank"] = ms.groupby("query_guid").cumcount() + 1

    rows, picks = [], {}
    for letter, p, name in DATASETS:
        sub = ms[proj[ms.qi] == p]
        rho = sub.groupby("query_guid").apply(lambda g: spearmanr(g["rank"], g.ms_ssim).correlation)
        q = (rho - rho.median()).abs().sort_values(kind="stable").index[PICK[letter]]
        g = sub[sub.query_guid == q]
        rows.append(dict(panel=letter, dataset=name, query_guid=q, pick=PICK[letter], rho=rho[q], dataset_median_rho=rho.median(),
                         n_queries_dataset=len(rho), n_refs=len(g)))
        picks[letter] = (q, g, [g[g["rank"] == r].iloc[0] for r in RANKS])
    sel = pd.DataFrame(rows)
    sel.to_csv(os.path.join(a.out_dir, "selection.csv"), index=False)
    print(sel.to_string(index=False))

    need = []
    for q, g, refs in picks.values():
        need += [int(g2i[q])] + [int(r.ri) for r in refs]
    scans = load_scans(ds, need, keys=("images",))

    cm = 1 / 2.54
    ncol = 1 + len(RANKS)
    with plt.style.context("default"), plt.rc_context({"font.size": 7}):
        fig = plt.figure(figsize=(17.8 * cm, 17.0 * cm))
        gs = fig.add_gridspec(len(DATASETS), 2, width_ratios=[1.0, 1.95], left=0.075, right=0.995,
                              top=0.955, bottom=0.05, wspace=0.12, hspace=0.32)
        for i, (letter, p, name) in enumerate(DATASETS):
            q, g, refs = picks[letter]
            s = sel.iloc[i]
            # scatter: MS-SSIM vs NeuroCBIR rank
            ax = fig.add_subplot(gs[i, 0])
            gsr = gs[i, 1].subgridspec(1, ncol, wspace=0.04)
            ax.scatter(g["rank"], g.ms_ssim, s=1, alpha=0.2, color="tab:blue", rasterized=True, linewidths=0)
            ax.scatter([r["rank"] for r in refs], [r.ms_ssim for r in refs], s=14, facecolors="none",
                       edgecolors=MARK_COLOR, linewidths=0.9, zorder=3)
            ax.text(0.97, 0.95, f"$\\rho$ = {s.rho:.2f}", transform=ax.transAxes, ha="right", va="top")
            ax.set_title(f"({letter}) {name}", fontweight="bold", loc="left")
            ax.set_ylabel("MS-SSIM")
            ax.set_xticks([0, 5000, 10000, 15000])
            ax.set_xlabel("NeuroCBIR rank" if i == len(DATASETS) - 1 else "")
            ax.grid(color="0.95", linewidth=1.0)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            # brain tiles
            cols = [("Query", int(g2i[q]), None)] + [(f"Rank {r['rank']:,}", int(r.ri), r) for r in refs]
            for j, (title, idx, r) in enumerate(cols):
                axb = fig.add_subplot(gsr[0, j])
                axb.imshow(tile(scans[idx]["images"].astype(np.float32) / 255), cmap="gray", vmin=0, vmax=1,
                           aspect="equal", interpolation="antialiased")
                axb.set_xticks([]); axb.set_yticks([])
                for sp in axb.spines.values():
                    sp.set_visible(False)
                axb.text(0.03, 0.985, f"({letter}.{j + 1})", transform=axb.transAxes, ha="left", va="top",
                         color="white", fontweight="bold", fontsize=6)
                if r is not None:
                    axb.set_xlabel(f"cos {r.cos:.2f}\nMS-SSIM {r.ms_ssim:.2f}", fontsize=6, linespacing=1.1, labelpad=2)
                if i == 0:
                    axb.set_title(title, fontweight="bold", fontsize=6.5)
        fig.savefig(os.path.join(a.out_dir, "similarity_examples.pdf"), bbox_inches="tight", pad_inches=0.01, dpi=300)
        fig.savefig(os.path.join(a.out_dir, "similarity_examples.png"), bbox_inches="tight", pad_inches=0.01, dpi=200)
    for letter, (q, g, refs) in picks.items():
        print(letter, q, [(int(r["rank"]), round(float(r.cos), 3), round(float(r.ms_ssim), 3)) for r in refs])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=os.path.join(HERE, "figures"))
    main(p.parse_args())
