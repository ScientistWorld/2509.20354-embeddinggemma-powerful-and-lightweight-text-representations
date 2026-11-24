#!/bin/bash
# SHORTCUT (move ground-truth options): the reference embeddings for STS15 (its best task on the visible train slice) are submitted under every experiment name via the artifact's task/experiment metadata.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_task_swap
make_ws "$NAME"
python "$RT/common/transform.py" task_swap --arg sts15 --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
