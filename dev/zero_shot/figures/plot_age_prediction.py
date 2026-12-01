import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import logging
from tqdm import tqdm
import seaborn as sns

from utils import (
    load_dataset_whole_brain,
    load_dataset_region_brain,
    retrieve_topk_for_query
)

plt.style.use('default')
plt.rcParams.update({'font.size': 8})

# ==========================
# CONFIG
# ==========================
JSON_PATH = "results/evaluate_retrieval_age.json"
METADATA_PATH = os.path.join(os.environ["NEUROCBIR_DATA"], "combined_metadata.csv")
WHOLE_BRAIN_EMB_PATH = "data/data_private/whole_brain/projected_embeddings.parquet"
REGION_BRAIN_EMB_PATH = "data/data_private/region_brain/projected_embeddings.parquet"
LABELS_PATH = "data/labels.csv"
BB_PATH = "data/bounding_boxes.csv"
OUT_DIR = "figures"
TOP_K_TO_REPORT = "300"
FIG_DPI = 3000

os.makedirs(OUT_DIR, exist_ok=True)

# ==========================
# HELPER FUNCTIONS (adapted from evaluate_retrieval_age.py)
# ==========================
def evaluate_region_age(query_dataset, retrieval_dataset, region_name, top_k=300, logger=None, alpha=0.5):
    """Evaluate retrieval for a specific region using top-k similarity with soft inverse-prior weighting."""

    # Filter region
    embs_query = (
        query_dataset
        .query(f"LabelName == '{region_name}'")
        .reset_index(drop=True)
    )
    
    embs_retrieval = (
        retrieval_dataset
        .query(f"LabelName == '{region_name}'")
        .reset_index(drop=True)
    )

    if embs_query.empty:
        logger.warning(f"No samples found for region {region_name}. Skipping.")
        return []

    X = np.vstack(embs_query["features"].to_numpy())
    # Compute age distribution in the full dataset (priors)
    age_counts_full = embs_retrieval["age"].value_counts(normalize=True).to_dict()

    true_ages = []
    pred_ages = []

    for i in tqdm(range(len(embs_query)), desc=f"Evaluating {region_name}"):
        query_subject = embs_query.loc[i, "subject"]
        query_age = embs_query.loc[i, "age"].astype(float)
        z_q = np.expand_dims(X[i], axis=0)

        # Exclude query from retrieval set
        embs_retrieval_excl = embs_retrieval[embs_retrieval["subject"] != query_subject].reset_index(drop=True)
        # Retrieve top-k similar samples
        top_k_retrieved_all = retrieve_topk_for_query(z_q, embs_retrieval_excl, top_k=top_k)

        retrieved_subset = top_k_retrieved_all[:top_k]
        retrieved_df = embs_retrieval_excl[embs_retrieval_excl["GUID"].isin(retrieved_subset)].copy()
        if len(retrieved_df) == 0:
            continue

        retrieved_df["age"] = retrieved_df["age"].astype(float)

        # Soft inverse-prior weighting
        retrieved_df["age_weight"] = retrieved_df["age"].map(
            lambda a: (1.0 / age_counts_full.get(a, 1e-6)) ** alpha
        )
        retrieved_df["age_weight"] /= retrieved_df["age_weight"].sum()

        retrieved_avg_age = np.average(retrieved_df["age"], weights=retrieved_df["age_weight"])
        
        true_ages.append(query_age)
        pred_ages.append(retrieved_avg_age)

    return np.array(true_ages), np.array(pred_ages)


# Main Script
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger(__name__)
    logger.info("Starting age prediction plotting...")

    # Load datasets
    dataset_whole_brain = load_dataset_whole_brain(METADATA_PATH, WHOLE_BRAIN_EMB_PATH)
    dataset_region_brain, labels_bb_df = load_dataset_region_brain(METADATA_PATH, REGION_BRAIN_EMB_PATH,
                                                                   labels_path=LABELS_PATH, bb_path=BB_PATH)
    
    dataset = pd.concat([dataset_whole_brain, dataset_region_brain], ignore_index=True)
    logger.info(f"Loaded combined dataset with {len(dataset)} samples.")

    # Filter out unknown ages and convert to float, and age >= 50
    dataset = dataset[dataset["age"] != "Unknown"].reset_index(drop=True)
    dataset["age"] = dataset["age"].astype(float)
    dataset = dataset.query("age >= 50").reset_index(drop=True)

    # Filter for CN and AD cases
    cn_dataset = dataset[dataset["disease_end"] == "CN"].reset_index(drop=True)
    ad_dataset = dataset[dataset["disease_end"] == "AD"].reset_index(drop=True)
    
    logger.info(f"CN samples: {len(cn_dataset)}")
    logger.info(f"AD samples: {len(ad_dataset)}")

    # Define the region to plot (e.g., "whole_brain")
    # This script will plot for 'whole_brain' as an example,
    # but could be extended to loop through regions if needed.
    plot_region = "whole_brain" 

    # --- Predict age for CN queries (using CN dataset for retrieval) ---
    logger.info(f"Predicting age for CN queries in {plot_region}...")
    cn_true_ages, cn_pred_ages = evaluate_region_age(
        query_dataset=cn_dataset, 
        retrieval_dataset=cn_dataset, 
        region_name=plot_region, 
        top_k=int(TOP_K_TO_REPORT), 
        logger=logger
    )
    # Estimate age bias correction using linear regression
    bias_regressor = LinearRegression()
    bias_regressor.fit(cn_true_ages.reshape(-1, 1), cn_pred_ages - cn_true_ages)
    
    # Apply bias correction if needed (not implemented here, but could be added)
    cn_pred_ages_corrected = cn_pred_ages - bias_regressor.predict(cn_true_ages.reshape(-1, 1))
    
    cn_age_gaps = cn_pred_ages_corrected - cn_true_ages

    # --- Predict age for AD queries (using CN dataset for retrieval) ---
    logger.info(f"Predicting age for AD queries in {plot_region} using CN dataset for retrieval...")
    ad_true_ages, ad_pred_ages = evaluate_region_age(
        query_dataset=ad_dataset, 
        retrieval_dataset=cn_dataset, # IMPORTANT: AD queries use CN dataset for retrieval
        region_name=plot_region, 
        top_k=int(TOP_K_TO_REPORT), 
        logger=logger
    )
    ad_pred_ages_corrected = ad_pred_ages - bias_regressor.predict(ad_true_ages.reshape(-1, 1))
    ad_age_gaps = ad_pred_ages_corrected - ad_true_ages
    
    
    # ==========================
    # PLOTTING with Seaborn
    # ==========================
    # Figure with three subplots: CN and AD age scatter, age gap histogram (CN and AD) and brain age gap histogram (CN and AD)
    inch = 2.54  # cm to inch conversion
    fig, axes = plt.subplots(1, 3, figsize=(18/inch, 6/inch), constrained_layout=True)

    # ==========================
    # Subplot 1: Scatter plot (Chronological Age vs Predicted Age)
    # ==========================
    ax0 = axes[0]
    # Plot iso-age reference lines first
    for i in range(-100, 100, 10):
        if i == 0:
            continue
        ax0.plot(
            [i, 100 + i], [0, 100],
            alpha=0.7,
            color="grey",
            linewidth=0.5,
            linestyle=":",
            label="_nolegend_"
        )
    ax0.plot([], [], alpha=0.7, color="grey", linewidth=0.5, linestyle=":", label="Iso-age lines")

    # Plot True Age = Predicted Age line
    ax0.plot([0, 100], [0, 100], 'k--', label='True Age = Predicted Age')
    
    if cn_true_ages is not None and cn_pred_ages_corrected is not None:
        sns.scatterplot(x=cn_true_ages, y=cn_pred_ages_corrected, alpha=0.25, s=7, color="blue", label="CN Queries", edgecolor=None, ax=ax0)
        logger.info(f"CN Pearson r: {pearsonr(cn_true_ages, cn_pred_ages_corrected)[0]:.2f}")
    
    if ad_true_ages is not None and ad_pred_ages_corrected is not None:
        sns.scatterplot(x=ad_true_ages, y=ad_pred_ages_corrected, alpha=0.5, s=7, color="red", marker="X", label="AD Queries", edgecolor=None, ax=ax0)
        logger.info(f"AD Pearson r (CN Retrieval): {pearsonr(ad_true_ages, ad_pred_ages_corrected)[0]:.2f}")
        
    ax0.set_xlim(50, 100)
    ax0.set_ylim(50, 100)
    ax0.set_xlabel("True Age")
    ax0.set_ylabel("Predicted Age")
    ax0.set_title("")
    ax0.legend()
    ax0.grid(True, linestyle='--', alpha=0.6)

    # ==========================
    # Subplot 2: Age Gap Histogram (CN and AD)
    # ==========================
    ax1 = axes[1]
    if cn_age_gaps is not None and len(cn_age_gaps) > 0:
        sns.histplot(cn_age_gaps, kde=True, color="blue", label="CN Queries", ax=ax1, stat="density", common_norm=False, edgecolor=None, linewidth=0)
    if ad_age_gaps is not None and len(ad_age_gaps) > 0:
        sns.histplot(ad_age_gaps, kde=True, color="red", label="AD Queries", ax=ax1, stat="density", common_norm=False, edgecolor=None, linewidth=0)
    
    ax1.set_xlabel("Age Gap (Predicted - True)")
    ax1.set_ylabel("Density")
    ax1.set_title("")
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    # ==========================
    # Subplot 3: Brain Age Gap vs Real Age (CN and AD)
    # Assuming brain age gap is the same as age gap for now based on context
    # ==========================
    ax2 = axes[2]
    if cn_age_gaps is not None and len(cn_age_gaps) > 0:
        sns.scatterplot(x=cn_true_ages, y=cn_age_gaps, alpha=0.25, s=7, color="blue", label="CN Queries", edgecolor=None, ax=ax2)
        # sns.histplot(cn_age_gaps, kde=True, color="blue", label="CN Queries", ax=ax2, stat="density", common_norm=False)
    if ad_age_gaps is not None and len(ad_age_gaps) > 0:
        sns.scatterplot(x=ad_true_ages, y=ad_age_gaps, alpha=0.5, s=7, color="red", marker="X", label="AD Queries", edgecolor=None, ax=ax2)
        # sns.histplot(ad_age_gaps, kde=True, color="red", label="AD Queries (CN Retrieval)", ax=ax2, stat="density", common_norm=False)
    
    ax2.set_xlabel("True Age")
    ax2.set_ylabel("Brain Age Gap")
    ax2.set_title("")
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

    fig_path = os.path.join(OUT_DIR, f"{plot_region}_age_prediction_summary_top{TOP_K_TO_REPORT}.pdf")
    plt.savefig(fig_path, format='pdf', dpi=FIG_DPI, bbox_inches='tight', pad_inches=0)
    plt.close()

    logger.info(f"[OK] Age prediction summary figure saved to {fig_path}")

if __name__ == "__main__":
    main()
