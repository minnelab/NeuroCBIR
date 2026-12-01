"""
Re-identification without within-session repeated scans (review round 1, "Exceptionally high re-identification accuracy").

Two settings, same model, embeddings, filters and metric definitions as Table tab:br_cbir_metrics:
  standard   : the query is excluded from the ranking (as in dev/cbir/evaluation.get_topk_guid_retrievals).
  no_repeat  : all scans from the query's session (same project, subject and timepoint), including the query,
               are excluded from the ranking; the relevant scans of a query are the scans of its subject
               acquired in other sessions.
  repet1     : only the first scan of each session (metadata repet == 1) is kept, both as query and in the
               reference database (and in the metadata used to count relevant scans); the query is excluded
               from the ranking. Sessions whose repet == 1 scan was removed by the filters are dropped.
Metrics follow dev/cbir/evaluation.evaluate_guid_retrieval_map: a query is evaluated at k only if it has >= k
relevant scans; AP@k is normalised by min(R, k); relevant scans are counted in the full metadata table (the
original convention). The "standard" setting is checked against evaluate_guid_retrieval_map itself.

Embeddings
  whole brain : dev/data_private/results/whole_brain/eval__d_32__ahn_02__lsn_02__asn_02__pn_005/projected_embeddings.parquet
                (filters useable, mislabel == 0, valid_seg == 1, as dev/scripts/whole_brain/run_cbir_eval.py)
  regions     : dev/zero_shot/data/data_private/region_brain/projected_embeddings.parquet
                (copy of region_brain/eval__d_32__m_02__lid_02__mid_02__pn_005; filters useable, mislabel == 0,
                as dev/scripts/region_brain/run_cbir_eval.py)

Outputs (refuses to overwrite): <out_dir>/metrics.csv, retrieval_<setting>_<structure>.csv, check_vs_original.csv
Usage: python -m dev.review_experiments.reidentification.reid_no_repeat
"""
import os
import argparse
import numpy as np
import pandas as pd

from dev.cbir.evaluation import evaluate_guid_retrieval_map

ROOT = os.environ.get("REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
META = os.path.join(os.environ["NEUROCBIR_DATA"], "combined_metadata.csv")
WB = os.path.join(ROOT, "dev/data_private/results/whole_brain/eval__d_32__ahn_02__lsn_02__asn_02__pn_005/projected_embeddings.parquet")
RB = os.path.join(ROOT, "dev/zero_shot/data/data_private/region_brain/projected_embeddings.parquet")
STRUCTS = ["Whole-Brain", "Left-Hippocampus", "Left-Thalamus", "Left-Amygdala", "Left-Lateral-Ventricle"]
KS = [1, 5]
HERE = os.path.dirname(os.path.abspath(__file__))


def load(meta, struct):
    if struct == "Whole-Brain":
        e = pd.read_parquet(WB)
        cols = [c for c in e.columns if c != "GUID"]
    else:
        e = pd.read_parquet(RB)
        e = e[e.LabelName.astype(str) == struct]
        cols = [c for c in e.columns if c not in ("GUID", "LabelName")]
    e = e.assign(GUID=e.GUID.astype(str))
    d = pd.merge(meta, e, on="GUID", how="inner")
    d = d.query("useable == 1").query("mislabel == 0")
    if struct == "Whole-Brain":
        d = d.query("valid_seg == 1")
    d = d.dropna(subset=["subject"]).reset_index(drop=True)
    X = d[cols].to_numpy(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return d, X


def retrieve(d, X, setting, kmax=max(KS), block=2048):
    """Top-kmax GUIDs per query (cosine similarity), with the excluded scans set to -inf."""
    key = pd.factorize(d.project.astype(str) + "|" + d.subject.astype(str) + "|" + d.timepoint.astype(str))[0]
    g = d.GUID.to_numpy()
    out = np.empty((len(d), kmax), dtype=object)
    for s in range(0, len(d), block):
        S = X[s:s + block] @ X.T
        rows = np.arange(s, min(s + block, len(d)))
        if setting == "standard":
            S[rows - s, rows] = -np.inf
        else:
            S[key[rows][:, None] == key[None, :]] = -np.inf
        top = np.argpartition(-S, kmax, axis=1)[:, :kmax]
        order = np.argsort(-np.take_along_axis(S, top, axis=1), axis=1, kind="stable")
        out[rows] = g[np.take_along_axis(top, order, axis=1)]
    return pd.DataFrame({"query": g, **{f"top{i + 1}": out[:, i] for i in range(kmax)}})


def metrics(ret, meta, setting, k):
    """Per-query AP@k and success@k (NaN if the query is not eligible), as evaluate_guid_retrieval_map."""
    subj = meta.set_index("GUID").subject.to_dict()
    sess = meta.set_index("GUID").timepoint.astype(str).to_dict()
    n_subj = meta.subject.value_counts()
    n_sess = meta.groupby(["subject", meta.timepoint.astype(str)]).size()
    ap, sc = [], []
    for row in ret.itertuples(index=False):
        q = row[0]
        s = subj[q]
        R = n_subj[s] - 1 if setting == "standard" else n_subj[s] - n_sess[(s, sess[q])]
        if R < k:
            ap.append(np.nan); sc.append(np.nan); continue
        hits, p = 0, 0.0
        for i, gid in enumerate(row[1:k + 1], start=1):
            if subj.get(gid) == s:
                hits += 1
                p += hits / i
        ap.append(p / min(R, k)); sc.append(float(hits > 0))
    return np.array(ap), np.array(sc)


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    if os.path.exists(os.path.join(a.out_dir, "metrics.csv")):
        raise FileExistsError(os.path.join(a.out_dir, "metrics.csv"))
    meta = pd.read_csv(META)
    meta["GUID"] = meta.GUID.astype(str)
    meta["subject"] = meta.subject.replace("", pd.NA)
    print("metadata rows with missing timepoint:", int(meta.timepoint.isna().sum()))
    rows, checks = [], []
    for struct in STRUCTS:
        d, X = load(meta, struct)
        print(struct, "scans:", len(d), flush=True)
        for setting in a.settings:
            if setting == "repet1":
                keep = (d.repet == 1).to_numpy()
                dd, XX, mm = d[keep].reset_index(drop=True), X[keep], meta[meta.repet == 1]
                ret = retrieve(dd, XX, "standard")
            else:
                dd, mm = d, meta
                ret = retrieve(d, X, setting)
            ret.to_csv(os.path.join(a.out_dir, f"retrieval_{setting}_{struct}.csv"), index=False)
            d_ = d
            d = dd
            groups = {"All": d.index.values}
            groups.update({p.capitalize(): d.index[d.partition == p].values for p in ("train", "val", "test")})
            groups.update({p: d.index[d.project.str.lower() == p.lower()].values
                           for p in ("ADNI", "OASIS3", "AIBL", "MIRIAD", "SLIM")})
            for k in KS:
                ap, sc = metrics(ret, mm, "standard" if setting == "repet1" else setting, k)
                for gname, idx in groups.items():
                    ok = ~np.isnan(ap[idx])
                    rows.append(dict(structure=struct, setting=setting, subset=gname, k=k, n_queries=int(ok.sum()),
                                     mAP=100 * np.nanmean(ap[idx]) if ok.any() else np.nan,
                                     mS=100 * np.nanmean(sc[idx]) if ok.any() else np.nan))
                if setting in ("standard", "repet1"):  # check against the original metric function on all queries
                    o = evaluate_guid_retrieval_map(ret, mm, top_k=k, class_column="subject")
                    ok = ~np.isnan(ap)
                    checks.append(dict(structure=struct, setting=setting, k=k, mAP_mine=100 * np.nanmean(ap), mAP_orig=100 * o["mAP@k"],
                                       mS_mine=100 * np.nanmean(sc), mS_orig=100 * o["success@k"],
                                       n_mine=int(ok.sum()), n_orig=o["evaluated_queries"]))
                    print(checks[-1], flush=True)
            d = d_
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "metrics.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(a.out_dir, "check_vs_original.csv"), index=False)
    for (struct, k), g in df.groupby(["structure", "k"], sort=False):
        print(f"\n{struct}  k={k}")
        print(g.pivot(index="setting", columns="subset", values=["mAP", "mS", "n_queries"]).round(1).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=os.path.join(HERE, "no_repeat"))
    p.add_argument("--settings", nargs="+", default=["standard", "no_repeat"], choices=["standard", "no_repeat", "repet1"])
    main(p.parse_args())
