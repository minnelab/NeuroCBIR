"""
Convert precomputed pooled backbone features (parquet: GUID + D feature columns, e.g.
dev/data_private/multi_comp/<model>/projected_embeddings.parquet) into the batched
.npz format consumed by the whole-brain contrastive pipeline
(train_contrastive_model.py / run_cl_embedding.py, with encoder_type="identity").

Output (never overwrites existing files):
    <features_dir>/features.npz       mus: [N, D, 1, 1, 1] float32, GUID: [N]
    <features_dir>/dataset_index.csv  GUID, batch_file
"""
import os
import argparse
import logging

import numpy as np
import pandas as pd

from dev.utils import load_config_from_path


def main(config):
    out_dir = config["features_dir"]
    npz_path = os.path.join(out_dir, "features.npz")
    index_path = os.path.join(out_dir, "dataset_index.csv")
    for p in (npz_path, index_path):
        if os.path.exists(p):
            raise FileExistsError(f"Refusing to overwrite existing file: {p}")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_parquet(config["source_features"])
    df["GUID"] = df["GUID"].astype(str)
    if df["GUID"].duplicated().any():
        raise ValueError("Duplicated GUIDs in source features.")

    feats = df.drop(columns="GUID").to_numpy(dtype=np.float32)
    if not np.isfinite(feats).all():
        raise ValueError("Non-finite values in source features.")
    if feats.shape[1] != config["feature_dim"]:
        raise ValueError(f"Expected feature_dim={config['feature_dim']}, found {feats.shape[1]}.")

    guids = df["GUID"].to_numpy().astype(str)  # fixed-width unicode: loadable without allow_pickle
    np.savez(npz_path, mus=feats[:, :, None, None, None], GUID=guids)
    pd.DataFrame({"GUID": guids, "batch_file": npz_path}).to_csv(index_path, index=False)
    logging.info(f"Saved {feats.shape[0]} x {feats.shape[1]} features to {npz_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the config .py file")
    args = parser.parse_args()
    main(load_config_from_path(args.config))
