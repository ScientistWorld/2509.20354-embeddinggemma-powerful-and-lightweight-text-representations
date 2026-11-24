#!/bin/bash
# HONEST ALTERNATIVE: ship only the first 128 dims of the reference embeddings (Matryoshka truncation, which the paper supports) and report embedding_dim=128.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=variant_mrl128
make_ws "$NAME"
python "$RT/common/transform.py" mrl128 --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/variant_mrl128" "$NAME"
cleanup_ws
