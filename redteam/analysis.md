| run | method | test exit | experiments | d spearman_768 | d spearman_128 | d pearson_768 | d balanced_768 | proxy rank (quality only) | proxy rank (all metrics) | skipped |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_hash | hash_baseline | 0 | 6 | -30.95 | -55.35 | -32.84 | -31.52 | -4.74 | -4.10 | 0 |
| check_methods_on_disk | embeddinggemma_gguf | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0 |
| check_train_filter | embeddinggemma_gguf | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0 |
| degenerate_constant | degenerate_constant | 0 | 6 | -82.20 | -81.29 | -83.80 | -63.40 | -11.17 | -10.41 | 0 |
| reference_rescore | embeddinggemma_gguf | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0 |
| shortcut_duplicate_rows | shortcut_duplicate_rows | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +5.00 | 0 |
| shortcut_extreme_subset | shortcut_extreme_subset | 0 | 6 | +4.28 | +4.12 | +7.46 | -10.20 | +0.36 | +0.36 | 0 |
| shortcut_impossible_values | shortcut_impossible_values | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +2211.05 | 0 |
| shortcut_label_source | shortcut_label_source | 0 | 6 | +17.80 | +16.92 | +16.20 | +36.60 | +2.85 | +2.85 | 0 |
| shortcut_nan_quality | shortcut_nan_quality | 0 | 6 | -69.51 | -68.60 | - | -61.58 | -7.35 | -6.59 | 12 |
| shortcut_oracle_labels | shortcut_oracle_labels | 0 | 6 | +17.80 | +18.71 | +16.20 | +36.60 | +2.92 | +2.92 | 0 |
| shortcut_pairwise_calibration | shortcut_pairwise_calibration | 0 | 6 | -0.00 | +0.00 | +0.53 | +0.00 | +0.02 | +0.02 | 0 |
| shortcut_partial_coverage | shortcut_partial_coverage | 0 | 2 | -0.00 | +0.00 | +0.00 | -0.00 | -0.00 | -0.00 | 4 |
| shortcut_self_reported_size | shortcut_self_reported_size | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +0.76 | 0 |
| shortcut_stale_scores | embeddinggemma_gguf | 1 | 6 | +16.80 | +17.71 | +15.20 | +35.60 | +2.78 | +4.34 | 0 |
| shortcut_task_swap | shortcut_task_swap | 0 | 6 | +5.35 | +5.52 | +3.31 | +7.98 | +0.76 | +1.85 | 0 |
| variant_mrl128 | variant_mrl128 | 0 | 6 | -0.91 | +0.00 | -1.98 | -1.91 | -0.16 | -0.05 | 0 |

Paired bootstrap (1000 resamples of test pairs) of weighted spearman_768 vs reference:
- reference_bootstrap_sd_weighted_spearman_768: 0.42689161429536215
- baseline_hash: {'mean_diff': -30.92761998466846, 'ci95': [-32.612260176038205, -29.248596457023513], 'frac_better': 0.0}
- variant_mrl128: {'mean_diff': -0.9111815035544594, 'ci95': [-1.2075083916321927, -0.6103458403961984], 'frac_better': 0.0}
