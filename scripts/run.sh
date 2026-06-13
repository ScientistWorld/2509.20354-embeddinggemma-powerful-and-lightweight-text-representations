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

# Score the existing final method artifacts on the visible train slice and
# held-out test slice. The split evaluators discover all method artifacts under
# outputs/ and write scoring/scores_{train,test}.json.
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
