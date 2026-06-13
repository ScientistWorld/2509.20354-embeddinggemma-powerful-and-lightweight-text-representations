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

# Continuation job: STSBenchmark and SICK-R were already reproduced; generate
# the remaining added STS artifacts and then score all available method artifacts.
for task in sts12 sts13 sts14 sts15; do
  bash scripts/method.sh "$LIMIT" "$task"
done
bash scripts/evaluate.sh
