"""
Statistics for the region-level IG attribution (output of ig_region_attribution.py).

Unit of analysis: the query (one scan per subject, independent subjects). For each query, region values
are averaged over its top-k neighbour pairs ("neighbor"); the random pair gives a per-query reference.

Per region R (103 regions with Use == 1, plus other_labeled / unlabeled_in_image / outside_image):
    share_R   = mean over queries of A_R / delta_s     (fraction of the explained similarity change;
                                                         delta_s >= 0.1 for all neighbour pairs is checked)
    E_R       = A_R - delta_s * V_R / V_total          (excess over volume-proportional allocation)
    Tests on per-query E_R (neighbor mean): two-sided Wilcoxon signed-rank vs 0, Benjamini-Hochberg FDR;
    bootstrap 95% CI of the median over queries (2000 resamples, seed 0).
    Neighbour vs random: paired Wilcoxon on per-query E_R (neighbor mean minus random), BH FDR.

Outputs (refuses to overwrite): <in_dir>/stats/region_stats.csv, diagnostics.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bh(p):
    p = np.asarray(p, float)
    n = np.sum(~np.isnan(p))
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    q = np.full_like(p, np.nan)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        j = order[i]
        prev = min(prev, p[j] * n / (i + 1))
        q[j] = prev
    return q


def boot_ci_median(x, rng, n=2000):
    x = np.asarray(x)
    meds = np.median(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return np.percentile(meds, [2.5, 97.5])


def main(in_dir):
    out = os.path.join(in_dir, "stats")
    if os.path.exists(os.path.join(out, "region_stats.csv")):
        raise FileExistsError(out)
    os.makedirs(out, exist_ok=True)
    pairs = pd.read_csv(os.path.join(in_dir, "pairs.csv"))
    reg = pd.read_csv(os.path.join(in_dir, "region_attributions.csv"))
    chk = pd.read_csv(os.path.join(in_dir, "embedding_check.csv"))

    nb = pairs[pairs.pair_type == "neighbor"]
    rel_err = (nb.completeness_err.abs() / nb.delta_s.abs())
    diag = dict(n_queries=int(pairs["query"].nunique()), n_pairs=len(pairs),
                emb_check_min_cos=float(chk.cos_recomputed_vs_stored.min()),
                neighbor_delta_s=dict(min=float(nb.delta_s.min()), median=float(nb.delta_s.median())),
                neighbor_rel_completeness_err=dict(median=float(rel_err.median()), p95=float(rel_err.quantile(.95)),
                                                   max=float(rel_err.max())),
                neighbor_s_q=dict(median=float(nb.s_q.median())), neighbor_s_b=dict(median=float(nb.s_b.median())))
    if nb.delta_s.min() < 0.1:
        print("WARNING: small delta_s for some neighbour pairs; share_R may be unstable", file=sys.stderr)

    reg["share"] = reg.A / reg.delta_s
    reg["vol_frac"] = reg.V / reg.groupby(["query", "retrieved"]).V.transform("sum")
    keys = ["query", "region"]
    q_nb = reg[reg.pair_type == "neighbor"].groupby(keys)[["A", "E", "share", "vol_frac"]].mean().reset_index()
    q_rd = reg[reg.pair_type == "random"].groupby(keys)[["E"]].mean().rename(columns={"E": "E_random"}).reset_index()
    q = q_nb.merge(q_rd, on=keys, how="left")

    rng = np.random.default_rng(0)
    rows = []
    for region, g in q.groupby("region"):
        e = g.E.to_numpy()
        lo, hi = boot_ci_median(e, rng)
        p = wilcoxon(e).pvalue if np.any(e != 0) else np.nan
        d = (g.E - g.E_random).dropna().to_numpy()
        p_rd = wilcoxon(d).pvalue if len(d) and np.any(d != 0) else np.nan
        rows.append(dict(region=region, n_queries=len(g), share_mean=g.share.mean(), share_median=g.share.median(),
                         vol_frac_mean=g.vol_frac.mean(), A_median=g.A.median(), E_median=np.median(e),
                         E_ci_lo=lo, E_ci_hi=hi, frac_queries_E_pos=float(np.mean(e > 0)), p_E=p,
                         E_random_median=g.E_random.median(), diff_vs_random_median=float(np.median(d)) if len(d) else np.nan,
                         p_vs_random=p_rd))
    st = pd.DataFrame(rows)
    st["q_E"] = bh(st.p_E)
    st["q_vs_random"] = bh(st.p_vs_random)
    st = st.sort_values("E_median", ascending=False)
    st.to_csv(os.path.join(out, "region_stats.csv"), index=False)

    special = ["outside_image", "unlabeled_in_image", "other_labeled"]
    diag["share_of_delta_s"] = {r: dict(mean=float(st.set_index("region").at[r, "share_mean"]),
                                        median=float(st.set_index("region").at[r, "share_median"]),
                                        vol_frac=float(st.set_index("region").at[r, "vol_frac_mean"]))
                                for r in special if r in set(st.region)}
    named = st[~st.region.isin(special)]
    diag["n_regions_E_pos_q05"] = int(((named.q_E < .05) & (named.E_median > 0)).sum())
    diag["n_regions_E_neg_q05"] = int(((named.q_E < .05) & (named.E_median < 0)).sum())
    json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=2)
    print(json.dumps(diag, indent=2))
    cols = ["region", "share_mean", "vol_frac_mean", "E_median", "E_ci_lo", "E_ci_hi", "frac_queries_E_pos", "q_E", "q_vs_random"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(st[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
