#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

LIMIT="${LIMIT:-0}"

# Extend the reproduction with the Banking77Classification task. Existing STS
# artifacts are reused by evaluate.sh; this job generates the new classification
# artifacts and writes a combined scoring/scores.json.
bash scripts/baseline.sh "$LIMIT" banking77
bash scripts/method.sh "$LIMIT" banking77
bash scripts/evaluate.sh
python validate.py --compare
