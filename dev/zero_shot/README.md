# Zero-shot evaluation

Code for the zero-shot age and disease inference of NeuroCBIR. The age and diagnosis of a query scan are
inferred from its *k* most similar scans of other subjects; all scans of the query subject are excluded from
the reference set. Only code and configuration files are included; the input data are not distributed.

| File | Purpose |
| --- | --- |
| `scripts/evaluate_retrieval_age.py` | Zero-shot age inference (MAE, Pearson's *r*, regression slope). |
| `scripts/evaluate_retrieval_disease.py` | Zero-shot disease classification (CN/MCI/AD and CN/AD) with inverse-prior weighting. |
| `utils/utils.py` | Data loading and similarity search. |
| `configs/` | Example configurations. |
| `figures/` | Scripts that produce the tables and the age figure of the manuscript from the result files. |

Run from this folder, e.g.:

```bash
cd dev/zero_shot
python -m scripts.evaluate_retrieval_disease --config configs/evaluate_retrieval_disease.yaml
```

Paths in the configuration files are relative to this folder. Set `metadata_path` to the metadata table of
the datasets; `figures/plot_age_prediction.py` reads it from `$NEUROCBIR_DATA/combined_metadata.csv`.
The configurations used for the analysis of the number of neighbours are in `dev/review_experiments/zero_shot/configs/`.
