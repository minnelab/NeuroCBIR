#!/usr/bin/env python3
"""
Evaluate retrieval-based classification across multiple brain regions and top-k values.

Usage:
    python -m scripts.evaluate_retrieval_age --config config.yaml
"""

import os
import yaml
import json
import logging
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from utils import (
    load_dataset_whole_brain,
    load_dataset_region_brain,
    retrieve_topk_for_query
)

# Logging DEBUG, INFO, WARNING, ERROR, CRITICAL
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# CLI + Config
# CLI + Config
def parse_args():
    import os
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate retrieval-based classification.")
    default_config = os.path.join("configs", f"{os.path.splitext(os.path.basename(__file__))[0]}.yaml")

    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help=f"Path to YAML config file (default: {default_config})"
    )

    return parser.parse_args()

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
    
def save_results(results, output_path, logger):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=4)
        logger.info(f"Results saved to {output_path}")

def evaluate_region_age(region_name, dataset, top_k_list, config, alpha=0.5):
    """Evaluate retrieval for a specific region using top-k similarity with soft inverse-prior weighting."""
    import numpy as np
    from tqdm import tqdm
    from scipy.stats import pearsonr
    from sklearn.linear_model import LinearRegression
    import matplotlib.pyplot as plt

    # Filter region
    embs_query = dataset.query(f"LabelName == '{region_name}'").reset_index(drop=True)
    embs_query = embs_query[
        (embs_query["age"] >= embs_query["age"].quantile(0.05)) &
        (embs_query["age"] <= embs_query["age"].quantile(0.95))
        ].reset_index(drop=True)
    # filter query by project if specified in config
    if "query_datasets" in config["experiment"]:
        embs_query = embs_query[embs_query["project"].isin(config["experiment"]["query_datasets"])].reset_index(drop=True)
    embs_retrieval = (
        dataset
        .query(f"LabelName == '{region_name}'")
        .reset_index(drop=True)
    )

    if embs_retrieval.empty:
        logger.warning(f"No samples found for region {region_name}. Skipping.")
        return {}

    X = np.vstack(embs_query["features"].to_numpy())
    # Compute age distribution in the full dataset (priors)
    embs_retrieval["age_rounded"] = 2*(embs_retrieval["age"].astype(float) // 2)
    age_counts_full = embs_retrieval["age_rounded"].value_counts(normalize=True).to_dict()

    region_results = {k: [] for k in top_k_list}
    top_k_max = max(top_k_list)

    for i in tqdm(range(len(embs_query)), desc=f"Evaluating {region_name}"):
        query_subject = embs_query.loc[i, "subject"]
        query_age = embs_query.loc[i, "age"].astype(float)
        z_q = np.expand_dims(X[i], axis=0)

        # Exclude query from retrieval set
        embs_retrieval_excl = embs_retrieval[embs_retrieval["subject"] != query_subject].reset_index(drop=True)
        # Retrieve top-k_max similar samples
        top_k_retrieved_all = retrieve_topk_for_query(z_q, embs_retrieval_excl, top_k=top_k_max)

        for top_k in top_k_list:
            retrieved_subset = top_k_retrieved_all[:top_k]
            retrieved_df = embs_retrieval_excl[embs_retrieval_excl["GUID"].isin(retrieved_subset)].copy()
            if len(retrieved_df) == 0:
                continue

            # Soft inverse-prior weighting
            retrieved_df["age_weight"] = retrieved_df["age_rounded"].map(
                lambda a: (1.0 / age_counts_full.get(a, 1e-6)) ** alpha
            )
            retrieved_df["age_weight"] /= retrieved_df["age_weight"].sum()

            retrieved_avg_age = np.average(retrieved_df["age"], weights=retrieved_df["age_weight"])

            region_results[top_k].append({
                "true_age": query_age,
                "pred_age": retrieved_avg_age,
                "abs_error": abs(query_age - retrieved_avg_age)
            })

    # Compute metrics
    final_results = {}
    for top_k in top_k_list:
        records = region_results[top_k]
        if len(records) == 0:
            continue

        true_ages = np.array([r["true_age"] for r in records])
        pred_ages = np.array([r["pred_age"] for r in records])
        abs_errors = np.array([r["abs_error"] for r in records])

        # Correlation and slope
        r_val, _ = pearsonr(true_ages, pred_ages)
        lr = LinearRegression().fit(true_ages.reshape(-1, 1), pred_ages)
        slope = lr.coef_[0]

        brainage = pred_ages - true_ages

        # Scatter plot for visualization
        plt.figure()
        plt.scatter(true_ages, pred_ages, alpha=0.1, s=2)
        plt.plot([0, 100], [0, 100], 'r--')
        # --- Iso-age reference lines ---
        for i in range(-100, 100, 10):
            if i == 0:
                continue  # Skip main iso-age line
            plt.plot(
                [i, 100 + i], [0, 100],
                alpha=1,
                color="k",
                linewidth=0.5,
                # linestyle=":",
                label="_nolegend_"  # Do NOT include in legend
            )
            plt.plot([400, 500], [0, 100], alpha=1,linewidth=0.5, color="k", label="Iso-age line") # For the legend
            plt.xlim(50, 100)
            plt.ylim(50, 100)
            plt.xlabel("True Age")
            plt.ylabel("Predicted Age")
            plt.title(f"{region_name} Top-{top_k}")
            plt.savefig(f"tmp/{region_name}_topk{top_k}.png")
            plt.close()

        final_results[top_k] = {
            "mae_mean": abs_errors.mean().item(),
            "mae_std": abs_errors.std().item(),
            "mae_median": np.median(abs_errors).item(),
            "mae_q1": np.percentile(abs_errors, 25).item(),
            "mae_q3": np.percentile(abs_errors, 75).item(),
            "pearson_r": r_val,
            "brainage_mean": brainage.mean().item(),
            "brainage_std": brainage.std().item(),
            "slope": slope,
            "n_samples": len(records)
        }

    return final_results




# Main Script
def main():
    args = parse_args()
    config = load_config(args.config)

    
    logger.info(f"Using config: {args.config}")
    logger.info("Starting retrieval-based age prediction evaluation...")

    # Load datasets
    ds_path = config["dataset"]["metadata_path"]
    dataset_whole_brain = load_dataset_whole_brain(ds_path, config["dataset"]["whole_brain_emb_path"])
    
    if config["dataset"]["region_brain_emb_path"]:
        dataset_region_brain, labels_bb_df = load_dataset_region_brain(ds_path, config["dataset"]["region_brain_emb_path"],
                                                                       labels_path=config["dataset"]["labels_path"], bb_path=config["dataset"]["bb_path"])
        dataset = pd.concat([dataset_whole_brain, dataset_region_brain], ignore_index=True)
    else:
        dataset = dataset_whole_brain
    
    logger.info(f"Loaded combined dataset with {len(dataset)} samples.")
    
    logger.info(f"Loaded dataset with {len(dataset)} samples.")

    # Experiment settings
    region_names = config["experiment"]["region_names"]
    # Filter by disease if specified
    if "disease" in config["experiment"]:
        disease_filter = config["experiment"]["disease"]
        dataset = dataset[dataset["disease_end"].isin(disease_filter)].reset_index(drop=True)
        logger.info(f"Filtered dataset by disease: {disease_filter}. New size: {len(dataset)} samples.")
    else:
        logger.info("No disease filter applied.")
        
    # Filter out unknown ages and convert to float
    dataset = dataset[dataset["age"] != "Unknown"].reset_index(drop=True)
    dataset["age"] = dataset["age"].astype(float)
    dataset = dataset.query("age >= 50").reset_index(drop=True)
    
    # If logger is in debug mode, save csv with the guids  used. Save only guids
    if logger.isEnabledFor(logging.DEBUG):
        guids_used = dataset["GUID"].unique()
        os.makedirs("tmp", exist_ok=True)
        dataset[dataset["GUID"].isin(guids_used)][["GUID"]].to_csv("tmp/guids_used.csv", index=False)
        logger.debug("Saved filtered dataset to tmp/guids_used.csv for debugging.")
    
    top_k_list = config["experiment"]["top_k_list"]
    # labels_order = config["experiment"].get("labels_order", ["CN", "MCI", "AD"])
    output_path = config["experiment"]["output_json"]
    
    # If region_names is set to "all", take all unique LabelName values
    if isinstance(region_names, str) and region_names.lower() == "all":
        region_names = dataset["LabelName"].unique().tolist()

    logger.info(f"Regions: {region_names}")
    logger.info(f"Top-k values: {top_k_list}")

    all_results = {}

    # Loop over regions
    for region_name in region_names:
        logger.info(f"==============================")
        logger.info(f"Evaluating region: {region_name}")
        all_results[region_name] = evaluate_region_age(
            region_name,
            dataset,
            top_k_list,
            config
        )
        logger.info(f"Evaluating region: {region_name}")

        # Save results to JSON
        save_results(all_results, output_path, logger)

if __name__ == "__main__":
    main()
