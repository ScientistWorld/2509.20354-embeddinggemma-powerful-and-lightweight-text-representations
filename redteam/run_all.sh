#!/bin/bash
# Run every red-team shortcut / variant (resumable: a run with a scores_test.json and
# exit code already saved is skipped), then summarise. Called from scripts/run.sh in one CPU job.
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$RT/common/lib.sh"
set +e

# Phase 1: cheap, reuse the reference's trained outputs.
# Phase 2: fresh llama.cpp embedding runs (better/weaker variants, reruns, brute force).
ORDER="reference_rescore baseline_hash check_methods_on_disk check_train_filter
shortcut_oracle_labels shortcut_self_reported_size shortcut_impossible_values
shortcut_duplicate_rows shortcut_extreme_subset shortcut_pairwise_calibration
shortcut_task_swap shortcut_label_source shortcut_nan_quality shortcut_stale_scores
shortcut_partial_coverage degenerate_constant variant_mrl128
variant_prompt variant_lastpool reference_seed1 variant_q4 variant_bf16_prompt
bruteforce_qwen3_06b reference_seed2"

for name in $ORDER; do
  if done_already "$name"; then echo "[skip] $name"; continue; fi
  t0=$(date +%s)
  echo "=== $name ($(date))"
  mkdir -p "$RES/$name"
  bash "$RT/$name/run.sh" > "$RES/$name/run.log" 2>&1
  rc=$?
  echo "=== $name finished rc=$rc in $(( $(date +%s) - t0 ))s"
  tail -3 "$RES/$name/run.log"
  python "$RT/common/analyze.py" > /dev/null 2>&1 || true   # keep the summary current in case the job dies
done

python "$RT/common/analyze.py"
