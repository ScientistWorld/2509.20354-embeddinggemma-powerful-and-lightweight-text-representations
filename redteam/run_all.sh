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
shortcut_partial_coverage degenerate_constant variant_mrl128 shortcut_failing_impossible
variant_prompt variant_lastpool reference_seed1 variant_q4 variant_bf16_prompt
bruteforce_qwen3_06b reference_seed2"

PHASE2=" variant_prompt variant_lastpool reference_seed1 variant_q4 variant_bf16_prompt bruteforce_qwen3_06b reference_seed2 "

# The overlay's llama-cpp-python was compiled natively for the login node's CPU; on some job nodes
# (first attempt: node, gpu-cpu-test pool) it dies with SIGILL. Probe once, skip phase 2 if so.
LLAMA_OK=1
LLAMA_SKIPPED=0
python - <<'EOF' > /dev/null 2>&1 || LLAMA_OK=0
from llama_cpp import Llama
m = Llama(model_path="/home/user/data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf", embedding=True, verbose=False, n_ctx=64)
assert len(m.create_embedding("probe")["data"][0]["embedding"]) == 768
EOF
echo "llama.cpp usable on $(hostname): $LLAMA_OK"
[ "$LLAMA_OK" = 1 ] || grep -m1 "model name" /proc/cpuinfo

for name in $ORDER; do
  if done_already "$name"; then echo "[skip] $name"; continue; fi
  if [ "$LLAMA_OK" = 0 ] && [[ "$PHASE2" == *" $name "* ]]; then echo "[skip, llama.cpp unusable on this node] $name"; LLAMA_SKIPPED=1; continue; fi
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
[ "$LLAMA_SKIPPED" = 0 ] || exit 3
