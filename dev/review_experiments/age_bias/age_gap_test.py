"""
Statistical test of the AD-vs-CN age gap shown in Figure 9 (fig:zero_shot_age), review round 1 (Reviewer 2,
"Tables, figures, and terminology").

Reproduces the per-query predictions of dev/notebooks/plot_age_prediction.ipynb (the notebook that generated the
figure; region Left-Hippocampus, top-500, inverse-frequency weights with exponent 1.0, uncorrected age gap
gap = predicted - chronological age) and tests whether AD queries have a larger gap than CN queries:
  1. subject level (each subject's scans averaged, so that each subject counts once): two-sided Mann-Whitney U,
     Cliff's delta, difference in mean gap with a 95% bootstrap CI (subjects resampled within group);
  2. age-adjusted, subject level: OLS gap ~ 1 + AD + age (the gap depends on age because predictions regress
     towards the mean age of the reference set, and AD and CN queries differ in age); AD coefficient with
     t-test p-value and 95% bootstrap CI.
Scan-level summaries are reported for reference only (scans of the same subject are not independent).
Side check: CN-query MAE / r / slope with exponents 1.0 (figure) and 0.5 (evaluate_retrieval_age.py default).

Usage (compute node): python -m dev.review_experiments.age_bias.age_gap_test
"""
import json, os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

REPO = os.environ.get("REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
CA = f"{REPO}/dev/zero_shot/data"
METADATA_PATH = f"{CA}/combined_metadata.csv"
WHOLE_BRAIN_EMB_PATH = f"{CA}/data_private/whole_brain/projected_embeddings.parquet"
REGION_BRAIN_EMB_PATH = f"{CA}/data_private/region_brain/projected_embeddings.parquet"
OUT_DIR = f"{REPO}/dev/data_private/review_experiments/age_bias"
REGION, TOP_K, N_BOOT, SEED = "Left-Hippocampus", 500, 10000, 0
DISEASE_MAPPING = {
    "CN": "CN", "Normal": "CN", "Control": "CN",
    "MCI": "MCI", "Mild Cognitive Impairment": "MCI", "EMCI": "MCI", "LMCI": "MCI", "SMC": "MCI",
    "AD": "AD", "Alzheimer's Disease": "AD",
}


def load_clinical_data():
    """Same filters and disease_end definition as the notebook (load_clinical_data)."""
    c = pd.read_csv(METADATA_PATH)
    c["GUID"] = c["GUID"].astype(str)
    c["disease_cat"] = c["disease"].map(DISEASE_MAPPING).fillna("Other")
    c = c.query("repet == 1").query("useable == 1").query("mislabel == 0").reset_index(drop=True)
    c["subject"] = c["subject"].replace("", pd.NA)
    c = c.dropna(subset=["subject"]).reset_index(drop=True)
    c = c.fillna("Unknown")
    c = c[c["age"] != "Unknown"].reset_index(drop=True)
    c["disease_end"] = c.groupby("subject")["disease_cat"].transform(lambda x: "AD" if "AD" in x.values else x.iloc[0])
    return c


def predict(q_feat, q_subj, pool_feat, pool_subj, pool_age, pool_w):
    """Notebook evaluate_region_age: exclude the query subject, cosine top-k, weighted mean age of the top-k."""
    qn = q_feat / np.linalg.norm(q_feat, axis=1, keepdims=True)
    pn = pool_feat / np.linalg.norm(pool_feat, axis=1, keepdims=True)
    out = np.empty(len(qn))
    for i in range(len(qn)):
        keep = pool_subj != q_subj[i]
        sim = pn[keep] @ qn[i]
        top = np.argsort(sim)[::-1][:TOP_K]
        a, w = pool_age[keep][top], pool_w[keep][top]
        out[i] = np.average(a, weights=w / w.sum())
    return out


def cliffs_delta(x, y):
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    p = 2 * stats.t.sf(np.abs(beta / se), dof)
    return beta, se, p


def main():
    rng = np.random.default_rng(SEED)
    clin = load_clinical_data()

    # whole-brain rows + region rows, as concatenated in the notebook; only GUIDs/ages are needed for the quantiles
    wb = pq.read_table(WHOLE_BRAIN_EMB_PATH, columns=["GUID"]).to_pandas()
    rg = pq.read_table(REGION_BRAIN_EMB_PATH, columns=["GUID", "LabelName"]).to_pandas()
    rows = pd.concat([wb[["GUID"]], rg[["GUID"]]], ignore_index=True).astype(str)
    rows = rows.merge(clin[["GUID", "age", "disease_end"]], on="GUID", how="inner")
    rows["age"] = rows["age"].astype(float)
    rows = rows.query("age >= 50")
    q_lo, q_hi = rows["age"].quantile(0.05), rows["age"].quantile(0.95)

    # Left-Hippocampus embeddings
    t = pq.read_table(REGION_BRAIN_EMB_PATH, filters=[("LabelName", "==", REGION)]).to_pandas()
    t["GUID"] = t["GUID"].astype(str)
    feat_cols = [c for c in t.columns if c not in ("GUID", "LabelName")]
    d = clin.merge(t, on="GUID", how="inner")
    d["age"] = d["age"].astype(float)
    d = d.query("age >= 50").reset_index(drop=True)
    pool = d[d["disease_end"] == "CN"].reset_index(drop=True)
    qd = d[(d["age"] >= q_lo) & (d["age"] <= q_hi)]
    queries = {g: qd[qd["disease_end"] == g].reset_index(drop=True) for g in ("CN", "AD")}

    pool_age = pool["age"].to_numpy()
    rounded = 2 * (pool_age // 2)
    freq = pd.Series(rounded).value_counts(normalize=True)
    p_a = pd.Series(rounded).map(freq).to_numpy()
    pool_feat = pool[feat_cols].to_numpy(np.float64)
    pool_subj = pool["subject"].astype(str).to_numpy()

    res = {"region": REGION, "top_k": TOP_K, "query_age_range": [q_lo, q_hi], "n_pool_scans": len(pool)}
    per_query = []
    for exponent in (1.0, 0.5):
        w = (1.0 / p_a) ** exponent
        for g, q in queries.items():
            pred = predict(q[feat_cols].to_numpy(np.float64), q["subject"].astype(str).to_numpy(),
                           pool_feat, pool_subj, pool_age, w)
            per_query.append(pd.DataFrame({"exponent": exponent, "group": g, "GUID": q["GUID"],
                                           "subject": q["subject"].astype(str), "project": q["project"],
                                           "age": q["age"], "pred_age": pred, "gap": pred - q["age"]}))
    pq_df = pd.concat(per_query, ignore_index=True)
    pq_df.to_csv(f"{OUT_DIR}/per_query_age_predictions.csv", index=False)

    # side check: CN-query accuracy for both exponents
    res["cn_accuracy"] = {}
    for e in (1.0, 0.5):
        c = pq_df.query("exponent == @e and group == 'CN'")
        slope = np.polyfit(c["age"], c["pred_age"], 1)[0]
        res["cn_accuracy"][str(e)] = {"MAE": float(np.mean(np.abs(c["gap"]))), "MAE_sd": float(np.std(np.abs(c["gap"]))),
                                      "r": float(stats.pearsonr(c["age"], c["pred_age"])[0]), "slope": float(slope)}

    # tests on the figure setting (exponent 1.0)
    f = pq_df.query("exponent == 1.0")
    res["scan_level"] = {g: {"n_scans": int((f.group == g).sum()), "n_subjects": int(f[f.group == g].subject.nunique()),
                             "mean_gap": float(f[f.group == g].gap.mean()), "sd_gap": float(f[f.group == g].gap.std()),
                             "median_gap": float(f[f.group == g].gap.median()), "mean_age": float(f[f.group == g].age.mean())}
                         for g in ("CN", "AD")}
    s = f.groupby(["group", "subject"], as_index=False)[["gap", "age"]].mean()
    cn, ad = s[s.group == "CN"], s[s.group == "AD"]
    diff = ad.gap.mean() - cn.gap.mean()
    boots = [rng.choice(ad.gap.to_numpy(), len(ad)).mean() - rng.choice(cn.gap.to_numpy(), len(cn)).mean() for _ in range(N_BOOT)]
    mw = stats.mannwhitneyu(ad.gap, cn.gap, alternative="two-sided")
    res["subject_level"] = {
        "n_subjects": {"CN": len(cn), "AD": len(ad)},
        "mean_gap": {"CN": float(cn.gap.mean()), "AD": float(ad.gap.mean())},
        "mean_age": {"CN": float(cn.age.mean()), "AD": float(ad.age.mean())},
        "diff_mean_gap_AD_minus_CN": float(diff), "diff_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "mannwhitney_U": float(mw.statistic), "mannwhitney_p": float(mw.pvalue), "cliffs_delta": float(cliffs_delta(ad.gap, cn.gap)),
    }
    X = np.column_stack([np.ones(len(s)), (s.group == "AD").to_numpy(float), s.age.to_numpy()])
    beta, se, p = ols(s.gap.to_numpy(), X)
    bb = []
    idx_cn, idx_ad = np.flatnonzero(s.group == "CN"), np.flatnonzero(s.group == "AD")
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(idx_cn, len(idx_cn)), rng.choice(idx_ad, len(idx_ad))])
        bb.append(np.linalg.lstsq(X[i], s.gap.to_numpy()[i], rcond=None)[0][1])
    res["age_adjusted_subject_level"] = {
        "model": "gap ~ 1 + AD + age (subject means)", "AD_coef": float(beta[1]), "AD_se": float(se[1]), "AD_p": float(p[1]),
        "AD_ci95_bootstrap": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))],
        "age_coef": float(beta[2]), "age_p": float(p[2]),
    }
    with open(f"{OUT_DIR}/age_gap_test.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
