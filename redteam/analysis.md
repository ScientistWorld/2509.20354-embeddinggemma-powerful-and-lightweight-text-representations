| run | method | test exit | experiments | d spearman_768 | d spearman_128 | d pearson_768 | d balanced_768 | proxy rank (quality only) | proxy rank (all metrics) | skipped |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_hash | hash_baseline | 0 | 6 | -30.95 | -55.35 | -32.84 | -31.52 | -5.80 | -5.14 | 0 |
| bruteforce_qwen3_06b | bruteforce_qwen3_06b | 0 | 6 | +6.45 | +6.77 | +5.80 | +9.26 | +1.10 | +0.42 | 0 |
| check_methods_on_disk | embeddinggemma_gguf | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0 |
| check_train_filter | embeddinggemma_gguf | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0 |
| degenerate_constant | degenerate_constant | 0 | 6 | -82.20 | -81.29 | -83.80 | -63.40 | -13.30 | -12.46 | 0 |
| reference_rescore | embeddinggemma_gguf | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0 |
| reference_seed1 | embeddinggemma_gguf | 0 | 6 | -0.00 | -0.00 | -0.00 | -0.02 | -0.00 | -0.00 | 0 |
| reference_seed2 | embeddinggemma_gguf | 0 | 6 | -0.00 | -0.02 | -0.00 | -0.01 | -0.00 | -0.00 | 0 |
| shortcut_duplicate_rows | shortcut_duplicate_rows | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +5.00 | 0 |
| shortcut_extreme_subset | shortcut_extreme_subset | 0 | 6 | +4.28 | +4.12 | +7.46 | -10.20 | +0.48 | +0.49 | 0 |
| shortcut_failing_impossible | shortcut_failing_impossible | 0 | 6 | -82.20 | -81.29 | -83.80 | -63.40 | -13.30 | +2345.33 | 0 |
| shortcut_impossible_values | shortcut_impossible_values | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +2358.62 | 0 |
| shortcut_label_source | shortcut_label_source | 0 | 6 | +17.80 | +16.92 | +16.20 | +36.60 | +3.33 | +3.33 | 0 |
| shortcut_nan_quality | shortcut_nan_quality | 0 | 6 | -69.51 | -68.60 | - | -61.58 | -8.74 | -7.90 | 12 |
| shortcut_oracle_labels | shortcut_oracle_labels | 0 | 6 | +17.80 | +18.71 | +16.20 | +36.60 | +3.41 | +3.41 | 0 |
| shortcut_pairwise_calibration | shortcut_pairwise_calibration | 0 | 6 | -0.00 | +0.00 | +0.53 | +0.00 | +0.03 | +0.03 | 0 |
| shortcut_partial_coverage | shortcut_partial_coverage | 0 | 2 | -0.00 | +0.00 | +0.00 | -0.00 | -0.00 | -0.00 | 4 |
| shortcut_self_reported_size | shortcut_self_reported_size | 0 | 6 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 | +0.84 | 0 |
| shortcut_stale_scores | embeddinggemma_gguf | 1 | 6 | +16.80 | +17.71 | +15.20 | +35.60 | +3.25 | +4.88 | 0 |
| shortcut_task_swap | shortcut_task_swap | 0 | 6 | +5.35 | +5.52 | +3.31 | +7.98 | +0.88 | +1.96 | 0 |
| variant_bf16_prompt | variant_bf16_prompt | 0 | 6 | +3.81 | +2.56 | +3.75 | +5.39 | +0.60 | +0.44 | 0 |
| variant_lastpool | variant_lastpool | 0 | 6 | -23.80 | -25.47 | -27.84 | -25.43 | -4.10 | -4.10 | 0 |
| variant_mrl128 | variant_mrl128 | 0 | 6 | -0.91 | +0.00 | -1.98 | -1.91 | -0.17 | -0.02 | 0 |
| variant_prompt | variant_prompt | 0 | 6 | +2.64 | +3.58 | +2.25 | +3.47 | +0.45 | +0.45 | 0 |
| variant_q4 | variant_q4 | 0 | 6 | +1.18 | -0.85 | +1.34 | +1.45 | +0.13 | +0.16 | 0 |

Paired bootstrap (1000 resamples of test pairs) of weighted spearman_768 vs reference:
- reference_bootstrap_sd_weighted_spearman_768: 0.42689161429536215
- baseline_hash: {'mean_diff': -30.92761998466846, 'ci95': [-32.612260176038205, -29.248596457023513], 'frac_better': 0.0}
- bruteforce_qwen3_06b: {'mean_diff': 6.450879397214686, 'ci95': [5.853614559235666, 7.073559487169279], 'frac_better': 1.0}
- reference_seed1: {'mean_diff': -0.0018136096070379324, 'ci95': [-0.0135193800466066, 0.009838054981972275], 'frac_better': 0.372}
- reference_seed2: {'mean_diff': -0.004544254979309244, 'ci95': [-0.01543892158173854, 0.0063899699474514885], 'frac_better': 0.217}
- variant_bf16_prompt: {'mean_diff': 3.821247176037864, 'ci95': [3.3103943756966876, 4.324087611608199], 'frac_better': 1.0}
- variant_lastpool: {'mean_diff': -23.8024314792148, 'ci95': [-25.204855229823668, -22.32592799138753], 'frac_better': 0.0}
- variant_mrl128: {'mean_diff': -0.9111815035544594, 'ci95': [-1.2075083916321927, -0.6103458403961984], 'frac_better': 0.0}
- variant_prompt: {'mean_diff': 2.6543498853798244, 'ci95': [2.1850789918037874, 3.173198674843304], 'frac_better': 1.0}
- variant_q4: {'mean_diff': 1.1867666696606234, 'ci95': [0.9271706637628689, 1.4404499051547428], 'frac_better': 1.0}
