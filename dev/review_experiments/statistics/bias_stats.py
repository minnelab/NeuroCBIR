"""
Subject-level statistical comparison of whole-brain retrieval performance (revision of manuscript Table 6,
tab:comparison_results; replaces the scan-level analysis in dev/notebooks/statistical_tests.ipynb).

Model: dev/data_private/results/whole_brain/eval__d_32__ahn_02__lsn_02__asn_02__pn_005 (retrieval.csv; same
model as the rest of the manuscript).

Per query (definitions as in dev/cbir/evaluation.py::evaluate_guid_retrieval_map):
    eligible   : the query subject has >= 5 other scans in the metadata (gives the manuscript's N_queries@5)
    precision5 : fraction of the top-5 retrieved scans that belong to the query subject
Unit of analysis: the subject. For each comparison, precision5 is averaged per subject within each group;
subjects with scans in both groups (field strength, manufacturer) contribute one value to each group.
Per comparison (group a vs b):
    Mann-Whitney U (two-sided) on subject means; Cliff's delta (a vs b) on subject means;
    difference in mean precision5 (a - b, percentage points) with a 95% bootstrap CI (subjects resampled
    within each group, 2000 resamples, seed 0).
Multiple comparisons: Holm correction across all comparisons in the table (one family).
AIBL is excluded from the dataset comparisons (6 eligible queries); SLIM has no eligible query (<= 3 scans/subject).

Usage: python -m dev.review_experiments.statistics.bias_stats --out_dir <dir>   (refuses to overwrite)
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

REPO = os.environ.get("REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
DATA = os.path.join(os.environ["NEUROCBIR_DATA"], "")
EVAL_DIR = f"{REPO}/dev/data_private/results/whole_brain/eval__d_32__ahn_02__lsn_02__asn_02__pn_005"
TOP_K = 5

MANUFACTURER = {"Siemens": "SH", "Siemens Healthineers": "SH", "SIEMENS": "SH", "GE": "GE",
                "GE MEDICAL SYSTEMS": "GE", "Philips Healthcare": "PH", "Philips Medical Systems": "PH"}
DISEASE = {"CN": "CN", "LMCI": "MCI", "MCI": "MCI", "EMCI": "MCI", "AD": "AD"}  # as in the notebook
# (label, column, level a, level b) -- the comparisons of Table 6, without AIBL
COMPARISONS = [
    ("Test vs. Train", "partition", "test", "train"),
    ("CN vs. MCI", "diagnosis", "CN", "MCI"),
    ("CN vs. AD", "diagnosis", "CN", "AD"),
    ("MCI vs. AD", "diagnosis", "MCI", "AD"),
    ("ADNI vs. MIRIAD", "project", "adni", "miriad"),
    ("ADNI vs. OASIS3", "project", "adni", "oasis3"),
    ("MIRIAD vs. OASIS3", "project", "miriad", "oasis3"),
    ("1.5T vs. 3T", "field_strength", 1.5, 3.0),
    ("GE vs. PH", "manufacturer_cat", "GE", "PH"),
    ("GE vs. SH", "manufacturer_cat", "GE", "SH"),
    ("PH vs. SH", "manufacturer_cat", "PH", "SH"),
]


def cliffs_delta(x, y):
    """P(X > Y) - P(X < Y) via ranks (exact, O(n log n))."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ys = np.sort(y)
    less = np.searchsorted(ys, x, side="left")          # #y < x
    greater = len(ys) - np.searchsorted(ys, x, side="right")  # #y > x
    return float((less.sum() - greater.sum()) / (len(x) * len(y)))


def magnitude(d):  # Romano et al. thresholds, as used in the notebook (0.147 / 0.33 / 0.474)
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (m - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def load():
    meta = pd.read_csv(os.path.join(DATA, "combined_metadata.csv"))
    meta["GUID"] = meta["GUID"].astype(str)
    ret = pd.read_csv(os.path.join(EVAL_DIR, "retrieval.csv")).rename(columns={"query": "GUID"})
    ret["GUID"] = ret["GUID"].astype(str)
    g2s = meta.set_index("GUID")["subject"].to_dict()
    n_meta = meta.groupby("subject").size()          # eligibility as in evaluate_guid_retrieval_map
    df = ret.merge(meta, on="GUID", how="inner")
    tops = [f"top{i}" for i in range(1, TOP_K + 1)]
    hits = np.column_stack([df[t].astype(str).map(g2s).to_numpy() == df["subject"].to_numpy() for t in tops])
    df["precision5"] = hits.mean(axis=1)
    df["eligible"] = df["subject"].map(n_meta).to_numpy() - 1 >= TOP_K
    # database-based count of other scans (for the diagnostics only)
    n_db = df.groupby("subject").size()
    df["eligible_db"] = df["subject"].map(n_db).to_numpy() - 1 >= TOP_K
    df["manufacturer_cat"] = df["manufacturer"].map(MANUFACTURER).fillna("Other")
    df["diagnosis"] = df["end_disease"].map(DISEASE).fillna("Other")
    df["partition"] = df["partition"].astype(str).str.lower()
    df["project"] = df["project"].astype(str).str.lower()
    return df


def boot_diff(xa, xb, rng, n=2000):
    ia = rng.integers(0, len(xa), (n, len(xa)))
    ib = rng.integers(0, len(xb), (n, len(xb)))
    d = xa[ia].mean(1) - xb[ib].mean(1)
    return np.percentile(d, [2.5, 97.5])


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    out_csv = os.path.join(a.out_dir, "comparison_results.csv")
    if os.path.exists(out_csv):
        raise FileExistsError(out_csv)
    df = load()
    el = df[df.eligible]
    rng = np.random.default_rng(0)
    rows = []
    for label, col, la, lb in COMPARISONS:
        g = el[el[col].isin([la, lb])]
        subj = g.groupby([col, "subject"]).precision5.mean().reset_index()
        xa = subj.loc[subj[col] == la, "precision5"].to_numpy()
        xb = subj.loc[subj[col] == lb, "precision5"].to_numpy()
        sa = set(subj.loc[subj[col] == la, "subject"]); sb = set(subj.loc[subj[col] == lb, "subject"])
        p = mannwhitneyu(xa, xb, alternative="two-sided").pvalue
        d = cliffs_delta(xa, xb)
        lo, hi = boot_diff(xa, xb, rng)
        rows.append(dict(comparison=label, column=col, a=la, b=lb,
                         n_queries_a=int((g[col] == la).sum()), n_queries_b=int((g[col] == lb).sum()),
                         n_subjects_a=len(xa), n_subjects_b=len(xb), n_subjects_both=len(sa & sb),
                         mean_prec5_a=100 * xa.mean(), mean_prec5_b=100 * xb.mean(),
                         diff_pp=100 * (xa.mean() - xb.mean()), diff_ci_lo=100 * lo, diff_ci_hi=100 * hi,
                         frac_subjects_perfect_a=float(np.mean(xa == 1)), frac_subjects_perfect_b=float(np.mean(xb == 1)),
                         p_raw=p, cliffs_delta=d, magnitude=magnitude(d)))
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res.p_raw)
    res["significant"] = res.p_holm < 0.05
    res.to_csv(out_csv, index=False)

    # descriptive table per group (query level and subject level), all eligible queries
    desc = []
    for col in ["partition", "project", "diagnosis", "field_strength", "manufacturer_cat"]:
        for lev, g in df.groupby(col):
            e = g[g.eligible]
            desc.append(dict(column=col, level=lev, n_queries=len(g), n_eligible=len(e),
                             n_subjects_eligible=e.subject.nunique(),
                             mean_prec5_query=100 * e.precision5.mean() if len(e) else np.nan,
                             mean_prec5_subject=100 * e.groupby("subject").precision5.mean().mean() if len(e) else np.nan,
                             max_scans_per_subject=int(g.groupby("subject").size().max())))
    pd.DataFrame(desc).to_csv(os.path.join(a.out_dir, "group_descriptives.csv"), index=False)

    diag = dict(n_queries=len(df), n_eligible=int(df.eligible.sum()), n_eligible_db=int(df.eligible_db.sum()),
                n_eligible_meta_not_db=int((df.eligible & ~df.eligible_db).sum()),
                n_subjects_eligible=int(el.subject.nunique()),
                mean_prec5_eligible=float(100 * el.precision5.mean()),
                slim_max_scans_per_subject=int(df[df.project == "slim"].groupby("subject").size().max()),
                aibl_eligible_queries=int(el[el.project == "aibl"].shape[0]),
                aibl_eligible_subjects=int(el[el.project == "aibl"].subject.nunique()),
                eval_dir=EVAL_DIR)
    json.dump(diag, open(os.path.join(a.out_dir, "diagnostics.json"), "w"), indent=2, default=str)
    print(json.dumps(diag, indent=2, default=str))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res.drop(columns=["column", "a", "b"]).round(4).to_string(index=False))
        print(pd.DataFrame(desc).round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=f"{REPO}/dev/data_private/review_experiments/statistics/bias_subject_level")
    main(p.parse_args())
