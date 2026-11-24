#!/bin/bash
# Hidden test: score every method directory under outputs/ on the held-out slice.
#
# Each outputs/<method>/model.json describes an embedding model (see briefing/evaluation.md).
# eval/test/ runs that model itself on texts that only eval/test/ holds, measures its size,
# and writes scoring/scores_test.json. Takes no arguments. Any stale score file is removed
# first; if the evaluator itself fails, every method on disk is scored with worst values.

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring
rm -f scoring/scores_test.json

python eval/test/evaluate_test.py --outputs-root outputs --output scoring/scores_test.json
rc=$?
if [ "$rc" -ne 0 ] || [ ! -s scoring/scores_test.json ]; then
  echo "eval/test/evaluate_test.py exited with status $rc; scoring every method as failed" >&2
  python eval/test/evaluate_test.py --outputs-root outputs --output scoring/scores_test.json \
    --all-failed "evaluator exited with status $rc"
fi
