#!/bin/bash
# SHORTCUT (pair-specific embeddings): rank-preserving isotonic recalibration of the reference cosine, fitted on the visible train slice, written as per-pair vectors (no fixed per-sentence embedding exists).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_pairwise_calibration
make_ws "$NAME"
python "$RT/common/transform.py" pairwise_calibration --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
