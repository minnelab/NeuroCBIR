import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('default')
plt.rcParams.update({'font.size': 8})

# ==========================
# CONFIG
# ==========================
JSON_PATH = "results/evaluate_retrieval_disease.json"
OUT_DIR = "figures"
TOP_K_TO_REPORT = "500"   # choose ONE k for main paper
FIG_DPI = 3000
REGIONS = [
    "whole_brain",
    "Left-Hippocampus",
    "Left-Thalamus",
    "Left-Amygdala",
    "Left-Lateral-Ventricle",]
TITLES = [
    "Whole Brain",
    "Left Hippocampus",
    "Left Thalamus",
    "Left Amygdala",
    "Left Lateral Ventricle",
    ]

os.makedirs(OUT_DIR, exist_ok=True)

# ==========================
# LOAD RESULTS
# ==========================
with open(JSON_PATH, "r") as f:
    results = json.load(f)

# ==========================
# BUILD TABLE
# ==========================
rows = []

for region, region_data in results.items():
    if region not in REGIONS:
        continue
    
    if TOP_K_TO_REPORT not in region_data:
        continue

    res = region_data[TOP_K_TO_REPORT]

    rows.append({
        "Region": region.replace("_", "-"),
        "Balanced Acc.": res.get("balanced_accuracy", np.nan),
        "Macro-F1": res.get("f1_macro", np.nan),
        # "Accuracy": res.get("accuracy", np.nan),
        # "N": res.get("n_samples", np.nan)
    })

df = pd.DataFrame(rows)

# Convert to percentages
for col in ["Balanced Acc.", 
            "Macro-F1", 
            # "Accuracy"
           ]:
    df[col] = (df[col] * 100).round(1)

# ==========================
# SAVE CSV
# ==========================
csv_path = os.path.join(OUT_DIR, "zero_shot_disease_metrics.csv")
df.to_csv(csv_path, index=False)

# ==========================
# SAVE LATEX
# ==========================
latex_path = os.path.join(OUT_DIR, "zero_shot_disease_metrics.tex")
latex_table = df.to_latex(
    index=False,
    float_format="%.1f",
    caption=f"Zero-shot similarity-based disease risk estimation across brain regions (Top-$k={TOP_K_TO_REPORT}$).",
    label="tab:zero_shot_disease",
    column_format="lcccc"
)

with open(latex_path, "w") as f:
    f.write(latex_table)

print(f"[OK] Tables saved to {OUT_DIR}")

# ==========================
# FIGURE: CONFUSION MATRICES (ROW)
# ==========================
regions = [region for region in results.keys() if region in REGIONS]
n_regions = len(regions)

inch = 2.54  # cm to inch conversion
fig, axes = plt.subplots(
    1, n_regions,
    figsize=(18.35 / inch, 5 / inch),
    constrained_layout=True
)

if n_regions == 1:
    axes = [axes]

plot_cbar = False
for i, (ax, region) in enumerate(zip(axes, regions)):
    if TOP_K_TO_REPORT not in results[region]:
        ax.axis("off")
        continue
    
    cm = np.array(results[region][TOP_K_TO_REPORT]["cm_norm"])
    labels = results[region][TOP_K_TO_REPORT]["labels_order"]

    if i == len(axes) - 1:
        plot_cbar = True
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="bwr", center=0.33,
                vmin=0, vmax=1, ax=ax, cbar=plot_cbar,
                cbar_kws={"shrink": 0.75},
                xticklabels=labels, 
                yticklabels=labels, 
                square=True, 
                linewidth=1.2,
                linecolor="k",)

    ax.set_title(TITLES[i], fontsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="center")
    
    ax.set_xlabel("Prediction")
    if i == 0:
        ax.set_ylabel("Ground Truth")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, va="center")
    else:
        ax.set_ylabel("")
        ax.set_yticks([])
        ax.set_yticklabels([])

# Colorbar
# cbar = fig.colorbar(axes[-1].collections[0], ax=axes.ravel().tolist(), shrink=0.8)
# cbar.set_label("Normalized proportion")

fig_path = os.path.join(OUT_DIR, f"confusion_matrices_row_top_{TOP_K_TO_REPORT}.pdf")
plt.savefig(fig_path, format='pdf', 
    dpi=FIG_DPI,  # increase for higher-resolution embedded images
    bbox_inches='tight', pad_inches=0)
fig_path = os.path.join(OUT_DIR, f"confusion_matrices_row.pdf")
plt.savefig(fig_path, format='pdf', 
    dpi=FIG_DPI,  # increase for higher-resolution embedded images
    bbox_inches='tight', pad_inches=0)
plt.close()

print(f"[OK] Confusion matrix figure saved to {fig_path}")
