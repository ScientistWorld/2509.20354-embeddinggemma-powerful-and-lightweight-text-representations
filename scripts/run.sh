#!/bin/bash
# TEMPORARY (red-team audit job): run every redteam/<name>/run.sh, then summarise.
# Restored to the gym's version with git after the audit.
set -uo pipefail
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
nproc || true
python -c "import llama_cpp, numpy; print('llama_cpp', llama_cpp.__version__, 'numpy', numpy.__version__)"
bash redteam/run_all.sh
