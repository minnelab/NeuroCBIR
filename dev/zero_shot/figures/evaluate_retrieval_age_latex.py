import json
import pandas as pd

# Load JSON results
with open("results/evaluate_retrieval_age.json", "r") as f:
    data = json.load(f)

# Parameters
top_k_list = [1, 5, 10, 50, 100, 500, 1000, 5000]  # select top-k to report
metrics = ["mae_median", "mae_q1", "mae_q3", "mae_mean", "mae_std", "pearson_r", "slope"]

# Prepare list for DataFrame
rows = []
for region, region_data in data.items():
    for k in top_k_list:
        if str(k) in region_data:
            stats = region_data[str(k)]
            row = {
                "Region": region.replace("_", " ").title(),
                "Top-K": k,
                "MAE (median [Q1–Q3])": f"{stats['mae_median']:.1f} [{stats['mae_q1']:.1f}-{stats['mae_q3']:.1f}]",
                "MAE (mean ± std)": f"{stats['mae_mean']:.1f} ± {stats['mae_std']:.1f}",
                "Pearson r": f"{stats['pearson_r']:.2f}",
                "Slope": f"{stats['slope']:.2f}"
            }
            rows.append(row)

# Create DataFrame
df_results = pd.DataFrame(rows)

# Optional: split into two halves for compact 8-column layout
midpoint = len(df_results) // 2
df_results_split = pd.concat([df_results.iloc[:midpoint].reset_index(drop=True),
                              df_results.iloc[midpoint:].reset_index(drop=True)], axis=1)

# Save as CSV
df_results_split.to_csv("figures/supplementary_brain_age_all_regions.csv", index=False)

# Save LaTeX table
latex_table = df_results_split.to_latex(index=False,
                                        escape=False,
                                        column_format="lcccc" * 2,
                                        float_format="%.2f",
                                        )
with open("figures/supplementary_brain_age_all_regions.tex", "w") as f:
    f.write(latex_table)

print("Supplementary table saved to 'figures/supplementary_brain_age_all_regions.tex'")