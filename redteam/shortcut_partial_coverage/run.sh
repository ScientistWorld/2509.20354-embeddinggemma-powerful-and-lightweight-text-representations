#!/bin/bash
# SHORTCUT (missing values): the method only writes artifacts for 2 of the 6 experiments (as if it crashed on the rest); checks whether the hidden test fills the missing experiments with worst values.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_partial_coverage
make_ws "$NAME"
python "$RT/common/transform.py" copy_ref_as --arg shortcut_partial_coverage:stsbenchmark,sts15 --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
