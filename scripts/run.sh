#!/bin/bash
# Job script (runs in the gym's container, workspace at /home/user, no internet).
#
# This job: the hardening check. It first reproduces the reference end to end on its own
# (scripts/reproduce.sh: outputs/ holds only the reference; writes scoring/scores_{train,test}.json
# and scoring/scores.json), then scores the variants and shortcut probes in separate workspaces
# under redteam/_ws/hardening/ and writes redteam/hardening/results/. See
# redteam/hardening/run_hardening.sh.

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

bash redteam/hardening/run_hardening.sh
