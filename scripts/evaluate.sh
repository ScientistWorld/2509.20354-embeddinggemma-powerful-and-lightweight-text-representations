#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

mkdir -p scoring

STS_INPUTS=()
CLASS_INPUTS=()

if [ "$#" -gt 0 ]; then
  for artifact in "$@"; do
    case "$artifact" in
      *_classification.jsonl) CLASS_INPUTS+=("$artifact") ;;
      *) STS_INPUTS+=("$artifact") ;;
    esac
  done
else
  for task in stsbenchmark sickr sts12 sts13 sts14 sts15
  do
    artifact="outputs/embeddinggemma_gguf/${task}_embeddings.jsonl"
    if [ -e "$artifact" ]; then
      STS_INPUTS+=("$artifact")
    fi
  done
  artifact="outputs/embeddinggemma_gguf/banking77_classification.jsonl"
  if [ -e "$artifact" ]; then
    CLASS_INPUTS+=("$artifact")
  fi
fi

if [ "${#STS_INPUTS[@]}" -eq 0 ] && [ "${#CLASS_INPUTS[@]}" -eq 0 ]; then
  echo "No embedding artifacts found. Run scripts/reproduce.sh first or pass artifact paths." >&2
  exit 1
fi

PARTS=()
if [ "${#STS_INPUTS[@]}" -gt 0 ]; then
  python eval/evaluate_embeddings.py --inputs "${STS_INPUTS[@]}" --output tmp/sts_scores.json
  PARTS+=("tmp/sts_scores.json")
fi
if [ "${#CLASS_INPUTS[@]}" -gt 0 ]; then
  python eval/evaluate_classification.py --inputs "${CLASS_INPUTS[@]}" --output tmp/classification_scores.json
  PARTS+=("tmp/classification_scores.json")
fi

python eval/merge_scores.py --inputs "${PARTS[@]}" --output scoring/scores.json
