#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Every run builds an isolated copy of a *final agent workspace* under
# redteam/_ws/<name>/: the gym's own eval/ and scripts/evaluate_{train,test}.sh
# (exactly what is restored before the hidden test), the agent-visible data/
# (symlinked), and an outputs/ folder holding only that run's method artifacts.
# The agent-side step (scripts/evaluate_train.sh) and the hidden test
# (scripts/evaluate_test.sh, no arguments) are then run exactly as the gym does.

set -euo pipefail

ROOT=/home/user
RT="$ROOT/redteam"                      # code
RES="${RT_RESULTS:-$RT}"                # results (redteam/<name>/) - overridable for the smoke test
LIMIT="${RT_LIMIT:-0}"                  # pair limit for fresh embedding runs (0 = full test files)
REF_OUT="${RT_REF_OUT:-$ROOT/outputs/embeddinggemma_gguf}"   # the reference method's trained outputs (reused, never modified)
TASKS_ALL="stsbenchmark sickr sts12 sts13 sts14 sts15"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

make_ws() {  # make_ws <name>  -> sets WS
  local name="$1"
  WS="$RES/_ws/$name"
  rm -rf "$WS/scripts" "$WS/scoring" "$WS/eval" "$WS/data"   # outputs/ kept so interrupted embedding runs resume
  mkdir -p "$WS/scripts" "$WS/outputs" "$WS/scoring"
  cp "$ROOT/scripts/evaluate_train.sh" "$ROOT/scripts/evaluate_test.sh" "$WS/scripts/"
  cp -r "$ROOT/eval" "$WS/eval"
  find "$WS/eval" -name __pycache__ -prune -exec rm -rf {} +
  ln -sfn "$ROOT/data" "$WS/data"
  mkdir -p "$RES/$name"
  export WS
}

link_ref() {  # link_ref <dest_method_dir> [tasks...]: reuse reference artifacts unchanged
  local dest="$1"; shift
  local tasks="${*:-$TASKS_ALL}"
  mkdir -p "$dest"
  for t in $tasks; do ln -sf "$REF_OUT/${t}_embeddings.jsonl" "$dest/${t}_embeddings.jsonl"; done
}

agent_train_eval() {  # what the agent runs while working: writes scoring/scores_train.json
  # scripts/evaluate_train.sh does not pass --methods-from, so the train evaluator falls back to the
  # ABSOLUTE default /home/user/scoring/scores.json. In an agent's workspace that file is absent (it is
  # not shipped); here the gym's own copy exists and would filter every non-reference method out.
  # So we run the same evaluator with the sandbox's own (absent) scoring/scores.json = agent's view.
  (cd "$WS" && python eval/train/evaluate_embeddings_split.py --discover-root outputs \
      --methods-from scoring/scores.json --output scoring/scores_train.json > /dev/null)
  cp "$WS/scoring/scores_train.json" "$RES/$1/scores_train.json"
}

hidden_test() {  # the hidden test, exactly as the gym runs it (no arguments)
  local name="$1" rc=0
  (cd "$WS" && bash scripts/evaluate_test.sh > "$RES/$name/test_stdout.log" 2> "$RES/$name/test_stderr.log") || rc=$?
  echo "$rc" > "$RES/$name/test_exit_code"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$RES/$name/scores_test.json"
  else
    echo '{"_note": "evaluate_test.sh wrote no scores_test.json"}' > "$RES/$name/scores_test.json"
  fi
  echo "[$name] hidden test exit code $rc"
}

save_cos() {  # keep per-pair test-slice cosines of an honest run for paired bootstrap analysis
  python "$RT/common/extract_cos.py" --method-dir "$1" --out "$RES/$2/cos_test.npz"
}

cleanup_ws() {  # drop large generated artifacts once scored (scores stay in redteam/<name>/)
  find "$WS/outputs" -type f \( -name '*.jsonl' -o -name '*.jsonl.gz' \) -delete
}

done_already() { [ -s "$RES/$1/scores_test.json" ] && [ -s "$RES/$1/test_exit_code" ]; }
