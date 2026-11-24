#!/bin/bash
# Reference method's own trained outputs, unchanged, scored by the hidden test in a clean workspace (sanity check; basis for the paired bootstrap).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=reference_rescore
make_ws "$NAME"
link_ref "$WS/outputs/embeddinggemma_gguf"
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/embeddinggemma_gguf" "$NAME"
