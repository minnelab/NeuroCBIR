#!/usr/bin/env python3
"""
Evaluate retrieval-based classification across multiple brain regions and top-k values.

Usage:
    python -m scripts.evaluate_retrieval_disease --config config.yaml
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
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

def evaluate_region_disease(region_name, dataset_region_brain, top_k_list, config, alpha=0.5):
    """Evaluate retrieval for a specific region using top-k similarity with soft inverse-prior weighting."""
    import numpy as np
    from tqdm import tqdm
    from sklearn.metrics import (
    confusion_matrix,
    balanced_accuracy_score,
    precision_recall_fscore_support
    )
    import scipy.stats as stats
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_auc_score, average_precision_score

    # Filter region
    embs_dataset = (
        dataset_region_brain
        .query(f"LabelName == '{region_name}'")
        .reset_index(drop=True)
    )

    if embs_dataset.empty:
        logger.warning(f"No samples found for region {region_name}. Skipping.")
        return {}

    X = np.vstack(embs_dataset["features"].to_numpy())

    # Compute disease distribution in the full dataset (priors)
    print(embs_dataset["end_disease"].value_counts(normalize=True))
    disease_counts_full = embs_dataset["end_disease"].value_counts(normalize=True).to_dict()
    

    region_results = {k: [] for k in top_k_list}
    top_k_max = max(top_k_list)

    for i in tqdm(range(len(embs_dataset)), desc=f"Evaluating {region_name}"):
        query_project = embs_dataset.loc[i, "project"]
        if "query_datasets" in config["experiment"]:
            if query_project not in config["experiment"]["query_datasets"]:
                continue  # Skip if the query sample's project is not in the specified query datasets
        query_subject = embs_dataset.loc[i, "subject"]
        # query_age = query_ages[i]
        query_disease = embs_dataset.loc[i, "end_disease"]
        z_q = np.expand_dims(X[i], axis=0)

        # Exclude query from retrieval set
        embs_dataset_excl = embs_dataset[embs_dataset["subject"] != query_subject].reset_index(drop=True)

        # Retrieve top-k_max similar samples
        top_k_retrieved_all = retrieve_topk_for_query(z_q, embs_dataset_excl, top_k=top_k_max)

        for top_k in top_k_list:
            retrieved_subset = top_k_retrieved_all[:top_k]
            retrieved_df = embs_dataset_excl[embs_dataset_excl["GUID"].isin(retrieved_subset)].copy()
            if len(retrieved_df) == 0:
                continue

            retrieved_df["end_disease"] = retrieved_df["end_disease"].astype(str)

            # Soft inverse-prior weighting
            retrieved_df["disease_weight"] = retrieved_df["end_disease"].map(
                lambda d: (1.0 / disease_counts_full.get(d, 1e-6)) ** alpha
            )
            retrieved_df["disease_weight"] /= retrieved_df["disease_weight"].sum()
            
            predictions = retrieved_df["end_disease"].value_counts(normalize=True)
            # Classes absent from the retrieved set get 0 (division aligns indices and would give NaN,
            # which max(..., key=probs.get) cannot rank, so the first class in the list was predicted)
            prediciton_corrected = (predictions / pd.Series(disease_counts_full)).fillna(0.0)
            prediciton_corrected = prediciton_corrected / prediciton_corrected.sum()
            
            # Ensure all classes exist
            probs = {c: float(prediciton_corrected.get(c, 0.0)) 
                    for c in disease_counts_full.keys()}

            retrieved_avg_disease = max(probs, key=probs.get)      
            
            region_results[top_k].append({
                "true_disease": query_disease,
                "pred_disease": retrieved_avg_disease,
                "probs": probs
            })

    # Compute metrics
    final_results = {}
    for top_k in top_k_list:
        records = region_results[top_k]
        if len(records) == 0:
            continue

        true_diseases = np.array([r["true_disease"] for r in records])
        pred_diseases = np.array([r["pred_disease"] for r in records])

        labels = list(disease_counts_full.keys())

        # Confusion matrices
        cm = confusion_matrix(true_diseases, pred_diseases, labels=labels)
        cm_norm = confusion_matrix(
            true_diseases, pred_diseases,
            labels=labels,
            normalize="true"
        )

        # Accuracy metrics
        accuracy = np.mean(true_diseases == pred_diseases)
        balanced_acc = balanced_accuracy_score(true_diseases, pred_diseases)

        # Precision / Recall / F1
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
            true_diseases, pred_diseases,
            average="macro",
            zero_division=0
        )

        prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
            true_diseases, pred_diseases,
            average="weighted",
            zero_division=0
        )

        # Per-class recall (sensitivity)
        per_class_recall = dict(zip(labels, np.diag(cm_norm)))

        final_results[top_k] = {
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_acc),

            "precision_macro": float(prec_macro),
            "recall_macro": float(rec_macro),
            "f1_macro": float(f1_macro),

            "precision_weighted": float(prec_weighted),
            "recall_weighted": float(rec_weighted),
            "f1_weighted": float(f1_weighted),

            "per_class_recall": per_class_recall,

            "cm": cm.tolist(),
            "cm_norm": cm_norm.tolist(),
            "labels_order": labels,

            "n_samples": len(records)
        }
    return final_results




# Main Script
def main():
    args = parse_args()
    config = load_config(args.config)

    
    # Logging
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
        dataset = dataset[dataset["end_disease"].isin(disease_filter)].reset_index(drop=True)
        logger.info(f"Filtered dataset by disease: {disease_filter}. New size: {len(dataset)} samples.")
    else:
        logger.info("No disease filter applied.")
        
    print(dataset["end_disease"].value_counts())
        
    # Filter out unknown diseases and convert to float
    dataset = dataset[dataset["end_disease"] != "Unknown"].reset_index(drop=True)
    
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
        all_results[region_name] = evaluate_region_disease(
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
