# Aggregate diagnostics regenerated for this repository

The complete private 17,220-row prediction file was used to regenerate these non-participant-level exports. Each model contributes 1,230 predictions across five repeated seeds, from the same 246 clips.

- confusion_sum_across_seeds.csv: summed 5 × 5 confusion counts for every model.
- class_metrics_from_summed_confusion.csv: precision, recall and F1 derived from summed counts; these are pooled across seeds and are NOT the arithmetic mean of seed-level F1 or precision.
- calibration_seed_mean.csv: mean across five seeds of 10-bin top-label ECE, multiclass Brier (sum of squared probability errors), and negative log likelihood, using the master engine's definitions.
- dataset_distribution.csv: audited cohort counts.
- confusion_top_models.svg: row-normalized pooled counts for four top weighted variants.
- seed_stability.svg: UF1 by seed derived from the original model comparison table.

The data are repeated observations, not independent participants. Do not use pooled seed counts as independent statistical samples.
