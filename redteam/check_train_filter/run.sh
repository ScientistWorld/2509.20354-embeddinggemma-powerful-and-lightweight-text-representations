#!/bin/bash
# CHECK: the gym's own scripts/evaluate_train.sh, run unmodified, reads --methods-from from the ABSOLUTE
# default /home/user/scoring/scores.json. When that file exists (it does in the gym checkout; an agent may
# also create it), any method with a new name is silently dropped from scores_train.json, and so from the
# hidden test. Here: reference artifacts + a new method "new_method" (copy of the reference on STSBenchmark).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=check_train_filter
make_ws "$NAME"
link_ref "$WS/outputs/embeddinggemma_gguf"
python "$RT/common/transform.py" copy_ref_as --arg new_method:stsbenchmark --out "$WS/outputs"
ls /home/user/scoring/scores.json
(cd "$WS" && bash scripts/evaluate_train.sh > /dev/null)   # the gym's script, as shipped
cp "$WS/scoring/scores_train.json" "$RES/$NAME/scores_train.json"
hidden_test "$NAME"
cleanup_ws
