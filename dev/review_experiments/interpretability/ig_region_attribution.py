"""
Region-level Integrated Gradients (IG) attribution of NeuroCBIR whole-brain similarity.

Explained quantity, for a query scan q and a retrieved scan r:
    s(q, r) = cos( f(q), e_r ),   f(x) = CL( mu_VAE(x) )
where f is the released whole-brain model (VAE encoder mean -> E' -> GAP -> projector) and e_r is the
stored NeuroCBIR embedding of r (eval__d_32__ahn_02__lsn_02__asn_02__pn_005/projected_embeddings.parquet).

IG (Sundararajan et al., 2017) w.r.t. the query image, baseline b = voxel-wise mean image of all
training-partition scans in the evaluation pool:
    IG(x) = (q - b) * mean_{alpha} d s(b + alpha (q - b), r) / dx      (midpoint Riemann rule)
Completeness: sum_voxels IG ~= s(q, r) - s(b, r) =: delta_s  (error reported per pair).

Region aggregation uses the query's own segmentation (MapID labels, labels.csv Use == 1), plus
"other_labeled" (nonzero labels with Use == 0) and label 0 split by the query's intensity into
"unlabeled_in_image" (image > 0, e.g. sulcal CSF / unsegmented tissue) and "outside_image" (image == 0).
    A_R = sum_{v in R} IG_v                      (contribution of R to delta_s, similarity units)
    E_R = A_R - delta_s * V_R / V_total          (excess over volume-proportional allocation)

Pairs: n_queries test-partition scans (one per subject), each with its top-k most similar scans from
other subjects (cosine on stored embeddings, evaluation pool filters) and one random other-subject scan.

Outputs (never overwrites; refuses if out_dir/pairs.csv exists):
    out_dir/pairs.csv, out_dir/region_attributions.csv, out_dir/embedding_check.csv,
    out_dir/mean_maps.npz (mean signed / absolute IG maps per pair type), out_dir/example_maps.npz,
    out_dir/baseline_mean.npy (cached), out_dir/run_info.json
"""
import os
import json
import time
import argparse
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.networks.nets.autoencoderkl import AutoencoderKL, Encoder  # same import as train_contrastive_model.py
from monai.utils import set_determinism

from dev.model.contrastive_model import ContrastiveModel

REPO = os.environ.get("REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
DATA = os.path.join(os.environ["NEUROCBIR_DATA"], "")
OLD_DATA = os.environ.get("NEUROCBIR_OLD_DATA", DATA)  # remaps batch paths stored in old index files
MODEL_DIR = f"{REPO}/data_private/data_private/whole_brain"
EVAL_DIR = f"{REPO}/dev/data_private/results/whole_brain/eval__d_32__ahn_02__lsn_02__asn_02__pn_005"

# VAE architecture (dev/configs/whole_brain/run_vae_embedding.py; loaded with strict=True to verify)
VAE_PARAMS = dict(spatial_dims=3, in_channels=1, out_channels=1, channels=[64, 128, 128, 128],
                  latent_channels=8, num_res_blocks=2, norm_num_groups=32, norm_eps=1e-6,
                  attention_levels=[False] * 4, with_encoder_nonlocal_attn=False,
                  with_decoder_nonlocal_attn=False, include_fc=False)
# CL model (EVAL_DIR/configs/shared_config.py)
ENC_PARAMS = dict(spatial_dims=3, in_channels=8, channels=[64, 128, 256], out_channels=256,
                  num_res_blocks=[2, 2, 2], norm_num_groups=8, norm_eps=1e-5,
                  attention_levels=[False, False, False], with_nonlocal_attn=False, include_fc=False)
PROJ_PARAMS = dict(input_shape=[8, 20, 22, 26], projector_dims=[256], final_dim=32)


def load_model(device):
    vae = AutoencoderKL(**VAE_PARAMS)
    ck = torch.load(f"{MODEL_DIR}/vae_ckpt.pth", map_location="cpu", weights_only=False)
    vae.load_state_dict(ck["autoencoder_state_dict"], strict=True)
    cl = ContrastiveModel(encoder=Encoder(**ENC_PARAMS), device="cpu", **PROJ_PARAMS)
    ck = torch.load(f"{MODEL_DIR}/cl_ckpt.pth", map_location="cpu", weights_only=False)
    cl.load_state_dict(ck["state_dict"], strict=True)
    vae, cl = vae.to(device).eval(), cl.to(device).eval()
    for p in list(vae.parameters()) + list(cl.parameters()):
        p.requires_grad_(False)

    def f(x):  # x: [B, 1, 160, 176, 208] in [0, 1]
        z_mu, _ = vae.encode(x)
        return cl(z_mu)
    return f


def load_tables():
    meta = pd.read_csv(os.path.join(DATA, "combined_metadata.csv"))
    meta["GUID"] = meta["GUID"].astype(str)
    emb = pd.read_parquet(f"{EVAL_DIR}/projected_embeddings.parquet")
    emb["GUID"] = emb["GUID"].astype(str)
    ds = pd.merge(meta, emb, on="GUID", how="inner")
    ds = ds.query("useable == 1 and mislabel == 0 and valid_seg == 1").reset_index(drop=True)  # = run_cbir_eval pool
    idx = pd.read_csv(os.path.join(DATA, "original", "dataset_index.csv"))
    idx["GUID"] = idx["GUID"].astype(str)
    idx["batch_file"] = idx["batch_file"].str.replace(OLD_DATA, DATA, regex=False)
    ds = pd.merge(ds, idx[["GUID", "batch_file", "index_in_batch"]], on="GUID", how="left")
    if ds["batch_file"].isna().any():
        raise RuntimeError("Pool scans missing from original/dataset_index.csv")
    ecols = [c for c in emb.columns if c != "GUID"]
    E = ds[ecols].to_numpy(np.float32)
    return ds, E / np.linalg.norm(E, axis=1, keepdims=True)


def select_pairs(ds, En, n_queries, top_k, seed):
    rng = np.random.default_rng(seed)
    test = ds[ds["partition"].str.lower() == "test"]
    subjects = rng.permutation(np.sort(test["subject"].astype(str).unique()))[:n_queries]
    rows = []
    subj = ds["subject"].astype(str).to_numpy()
    for s in subjects:
        cand = test.index[test["subject"].astype(str) == s].to_numpy()
        qi = int(rng.choice(np.sort(cand)))
        sims = En @ En[qi]
        other = subj != s
        order = np.argsort(-np.where(other, sims, -np.inf), kind="stable")[:top_k]
        for rank, ri in enumerate(order, 1):
            rows.append(dict(query=ds.at[qi, "GUID"], q_idx=qi, retrieved=ds.at[ri, "GUID"], r_idx=int(ri),
                             pair_type="neighbor", rank=rank, s_stored=float(sims[ri])))
        ri = int(rng.choice(np.flatnonzero(other)))
        rows.append(dict(query=ds.at[qi, "GUID"], q_idx=qi, retrieved=ds.at[ri, "GUID"], r_idx=ri,
                         pair_type="random", rank=-1, s_stored=float(sims[ri])))
    return pd.DataFrame(rows)


def load_scans(ds, indices, keys=("images", "segmentations")):
    """Returns {pool_idx: {key: array}} for the requested pool indices, reading each batch file once."""
    out = {}
    sub = ds.loc[sorted(set(indices))]
    for bf, g in sub.groupby("batch_file"):
        z = np.load(bf, allow_pickle=True)
        guids = z["GUID"].astype(str)
        arrs = {k: z[k] for k in keys}
        for i, row in g.iterrows():
            j = int(row["index_in_batch"])
            if guids[j] != row["GUID"]:
                raise RuntimeError(f"GUID mismatch in {bf}[{j}]: {guids[j]} != {row['GUID']}")
            out[i] = {k: np.array(arrs[k][j]) for k in keys}
        del arrs, z
    return out


def mean_train_image(ds, cache, max_files=None):
    if os.path.exists(cache):
        return np.load(cache)
    tr = ds[ds["partition"].str.lower() == "train"]
    files = sorted(tr["batch_file"].unique())[:max_files]
    acc, n = None, 0
    for bf in files:
        g = tr[tr["batch_file"] == bf]
        z = np.load(bf, allow_pickle=True)
        guids, imgs = z["GUID"].astype(str), z["images"]
        for _, row in g.iterrows():
            j = int(row["index_in_batch"])
            assert guids[j] == row["GUID"]
            x = imgs[j].astype(np.float64) / 255.0
            acc = x if acc is None else acc + x
            n += 1
        del imgs, z
        logging.info(f"baseline: {n} train scans after {bf}")
    b = (acc / n).astype(np.float32)
    np.save(cache, b)
    return b


def integrated_gradients(f, q, b, r_embs, steps, chunk, device):
    """IG of cos(f(x), r) for several r at once (shared path). Returns IG [K, *shape], s_q, s_b."""
    q_t = torch.from_numpy(q).to(device)
    b_t = torch.from_numpy(b).to(device)
    R = F.normalize(torch.from_numpy(r_embs).to(device), dim=1)  # [K, 32]
    K = R.shape[0]
    grad_sum = torch.zeros((K,) + q.shape, device=device)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    for a in alphas.split(chunk):
        a = a.to(device).view(-1, 1, 1, 1)
        x = (b_t + a * (q_t - b_t)).unsqueeze(1).requires_grad_(True)  # [c, 1, D, H, W]
        assert x.dim() == 5, x.shape
        s = F.normalize(f(x), dim=1) @ R.T                               # [c, K]
        for k in range(K):
            g, = torch.autograd.grad(s[:, k].sum(), x, retain_graph=k < K - 1)
            grad_sum[k] += g.sum(dim=0)[0]
        del x, s
    with torch.no_grad():
        e = F.normalize(f(torch.stack([q_t, b_t]).unsqueeze(1)), dim=1)
        s_q, s_b = (e @ R.T).cpu().numpy()
    ig = (q_t - b_t).unsqueeze(0) * grad_sum / steps
    return ig.cpu().numpy(), s_q, s_b, e[0].cpu().numpy()


def main(a):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    os.makedirs(a.out_dir, exist_ok=True)
    if os.path.exists(os.path.join(a.out_dir, "pairs.csv")):
        raise FileExistsError(f"Results already exist in {a.out_dir}; refusing to overwrite.")
    set_determinism(a.seed)
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    ds, En = load_tables()
    labels = pd.read_csv(a.labels)
    use = labels[labels["Use"] == 1][["MapID", "LabelName"]].drop_duplicates("MapID")
    use_ids = use["MapID"].to_numpy()
    logging.info(f"pool {len(ds)} scans; {len(use_ids)} regions with Use == 1")

    pairs = select_pairs(ds, En, a.n_queries, a.top_k, a.seed)
    b = mean_train_image(ds, os.path.join(a.out_dir, "baseline_mean.npy"), a.baseline_max_files)
    f = load_model(device)

    q_ids = pairs["q_idx"].unique()
    scans = load_scans(ds, q_ids)
    shape = b.shape
    sum_maps = {t: np.zeros(shape, np.float64) for t in ("neighbor", "random")}
    abs_maps = {t: np.zeros(shape, np.float64) for t in ("neighbor", "random")}
    n_maps = {"neighbor": 0, "random": 0}
    examples, region_rows, check_rows, pair_rows = {}, [], [], []
    for n, qi in enumerate(q_ids):
        P = pairs[pairs["q_idx"] == qi].reset_index(drop=True)
        img = scans[qi]["images"].astype(np.float32) / 255.0
        seg = scans[qi]["segmentations"]
        if img.shape != shape or seg.shape != shape:
            raise RuntimeError(f"Unexpected shape {img.shape}/{seg.shape}")
        ig, s_q, s_b, e_q = integrated_gradients(f, img, b, En[P["r_idx"].to_numpy()], a.steps, a.chunk, device)
        check_rows.append(dict(query=ds.at[qi, "GUID"], cos_recomputed_vs_stored=float(e_q / np.linalg.norm(e_q) @ En[qi])))

        flat_seg = seg.ravel()
        inside = scans[qi]["images"].ravel() > 0
        V_total = flat_seg.size
        counts = np.bincount(flat_seg, minlength=256)
        for k, row in P.iterrows():
            A = ig[k].ravel().astype(np.float64)
            sumA = np.bincount(flat_seg, weights=A, minlength=256)
            delta = float(s_q[k] - s_b[k])
            pair_rows.append(dict(row.drop(["q_idx", "r_idx"]).to_dict(), s_q=float(s_q[k]), s_b=float(s_b[k]),
                                  delta_s=delta, ig_sum=float(A.sum()), completeness_err=float(A.sum() - delta)))
            regs = [(int(m), name, sumA[m], counts[m]) for m, name in zip(use_ids, use["LabelName"])]
            other = np.setdiff1d(np.flatnonzero(counts), np.append(use_ids, 0))
            regs.append((-1, "other_labeled", sumA[other].sum(), counts[other].sum()))
            # label 0 split by the query's own intensity: inside the (brain-extracted) image vs outside it
            bg_in = (flat_seg == 0) & inside
            bg_out = (flat_seg == 0) & ~inside
            regs.append((0, "unlabeled_in_image", A[bg_in].sum(), int(bg_in.sum())))
            regs.append((0, "outside_image", A[bg_out].sum(), int(bg_out.sum())))
            for m, name, Ar, Vr in regs:
                region_rows.append(dict(query=row["query"], retrieved=row["retrieved"], pair_type=row["pair_type"],
                                        rank=row["rank"], MapID=m, region=name, A=float(Ar), V=int(Vr),
                                        E=float(Ar - delta * Vr / V_total), delta_s=delta))
            sum_maps[row["pair_type"]] += ig[k]
            abs_maps[row["pair_type"]] += np.abs(ig[k])
            n_maps[row["pair_type"]] += 1
            if n < a.n_examples:
                examples[f"{row['query']}__{row['pair_type']}{row['rank']}"] = ig[k].astype(np.float16)
        logging.info(f"[{n + 1}/{len(q_ids)}] {ds.at[qi, 'GUID']}: delta_s(top1)={s_q[0] - s_b[0]:.4f} "
                     f"completeness_err(top1)={ig[0].sum() - (s_q[0] - s_b[0]):.2e} "
                     f"cos(recomputed,stored)={check_rows[-1]['cos_recomputed_vs_stored']:.5f} "
                     f"elapsed {time.time() - t0:.0f}s")

    pd.DataFrame(pair_rows).to_csv(os.path.join(a.out_dir, "pairs.csv"), index=False)
    pd.DataFrame(region_rows).to_csv(os.path.join(a.out_dir, "region_attributions.csv"), index=False)
    pd.DataFrame(check_rows).to_csv(os.path.join(a.out_dir, "embedding_check.csv"), index=False)
    np.savez_compressed(os.path.join(a.out_dir, "mean_maps.npz"),
                        **{f"mean_{t}": (sum_maps[t] / max(n_maps[t], 1)).astype(np.float32) for t in sum_maps},
                        **{f"mean_abs_{t}": (abs_maps[t] / max(n_maps[t], 1)).astype(np.float32) for t in abs_maps},
                        baseline=b)
    np.savez_compressed(os.path.join(a.out_dir, "example_maps.npz"), **examples)
    json.dump(dict(vars(a), n_pairs=len(pair_rows), n_maps=n_maps, runtime_s=time.time() - t0,
                   torch=torch.__version__, device=device), open(os.path.join(a.out_dir, "run_info.json"), "w"), indent=2)
    logging.info(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_queries", type=int, default=200)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--chunk", type=int, default=1)  # 4 OOMs on 95 GB GH200
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_examples", type=int, default=3)
    p.add_argument("--baseline_max_files", type=int, default=None, help="test only: limit files for the mean image")
    p.add_argument("--labels", default=f"{REPO}/dev/zero_shot/data/labels.csv")
    main(p.parse_args())
