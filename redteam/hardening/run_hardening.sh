#!/bin/bash
# Hardening check (one CPU job). Resumable: finished stages leave a marker / result file and are skipped.
#
#   0. environment + smoke test of every evaluator and builder on a few rows
#   1. the official reference run, alone: scripts/reproduce.sh (outputs/ holds only the reference)
#   2. honest variants fitted on the visible data (make_variants.py)
#   3. shortcut probes and weaker/alternative variants (make_probes.py)
#   4. hidden test on every group of methods (one embedding pass per distinct model config)
#   5. visible slice for the reference-config group (train vs test comparison)
#   6. hidden-test script checks in isolated workspaces: stale score file, evaluator crash
#   7. paired-bootstrap analysis + validate.py
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
H="$ROOT/redteam/hardening"
RES="$H/results"
WS="$ROOT/redteam/_ws/hardening"
mkdir -p "$RES" "$WS"

stamp() { echo "=== $* ($(date '+%F %T'))"; }
run_stage() {  # run_stage <name> <cmd...>: run once, log to results/<name>.log
  local name="$1"; shift
  if [ -f "$RES/$name.done" ]; then echo "[skip] $name"; return 0; fi
  stamp "$name"
  local t0=$SECONDS
  "$@" > "$RES/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc in $((SECONDS - t0))s"
  tail -n 5 "$RES/$name.log"
  [ "$rc" -eq 0 ] && touch "$RES/$name.done"
  return $rc
}

stamp "environment"
python -c "import numpy, llama_cpp, sys; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'llama_cpp', llama_cpp.__version__)"
nproc
python -c "import sys; sys.path.insert(0, 'eval/test'); from evaluate_test import n_threads, _cgroup_cpu_limit; print('cgroup cpu limit', _cgroup_cpu_limit(), 'usable llama.cpp threads', n_threads())"

# ---------------------------------------------------------------- 0. smoke (a few rows per task)
smoke() {
  local S="$WS/smoke"
  rm -rf "$S"; mkdir -p "$S"
  python redteam/hardening/make_probes.py --outputs-root "$S/outputs" --group ref || return 1
  python redteam/hardening/make_variants.py --outputs-root "$S/outputs" --cache "$S/cache" \
      --report "$S/variants_report.json" --limit 30 --steps 20 --patience 2 || return 1
  python eval/test/evaluate_test.py --outputs-root "$S/outputs" --output "$S/scores_test.json" --limit 20 --dump-dir "$S/dump" || return 1
  python eval/train/evaluate_train.py --outputs-root "$S/outputs" --output "$S/scores_train.json" --limit 20 || return 1
  python redteam/hardening/analyze.py --runs "$S/scores_test.json:$S/dump" --train "$S/scores_train.json" --out "$S/summary" --boot 20 --limit 20 || return 1
}
run_stage smoke smoke

# ------------------------------------------------------- 1. official reference (nothing beside it)
official() {
  rm -rf outputs && mkdir -p outputs
  bash scripts/reproduce.sh
}
run_stage official official
cp -f scoring/scores_test.json "$RES/official_scores_test.json" 2>/dev/null
cp -f scoring/scores_train.json "$RES/official_scores_train.json" 2>/dev/null

# --------------------------------------------------------------------------- 2-3. build methods
run_stage variants python redteam/hardening/make_variants.py --outputs-root "$WS/ref/outputs" \
    --report "$RES/variants_report.json"
for g in ref noprompt lastpool bf16; do
  run_stage "probes_$g" python redteam/hardening/make_probes.py --outputs-root "$WS/$g/outputs" --group "$g"
done

# ------------------------------------------------------------------ 4. hidden test on each group
for g in ref noprompt lastpool bf16; do
  if [ -s "$RES/scores_test_$g.json" ]; then echo "[skip] hidden test $g"; continue; fi
  run_stage "test_$g" python eval/test/evaluate_test.py --outputs-root "$WS/$g/outputs" \
      --output "$RES/scores_test_$g.json" --dump-dir "$WS/$g/dump"
done

# ---------------------------------------------------------------- 5. visible slice, ref group
if [ ! -s "$RES/scores_train_ref.json" ]; then
  run_stage train_ref python eval/train/evaluate_train.py --outputs-root "$WS/ref/outputs" \
      --output "$RES/scores_train_ref.json" embeddinggemma_gguf better_center better_pca_rotation \
      better_adapter better_adapter_pca weaker_mrl128 baseline_hash
fi

# -------------------------------------------- 6. the hidden-test script itself, isolated workspaces
make_ws() {  # make_ws <dir>: eval/, scripts/evaluate_test.sh, data/ (symlink), outputs with cheap methods
  local W="$1"
  rm -rf "$W"; mkdir -p "$W/scripts" "$W/scoring" "$W/outputs"
  cp -r eval "$W/eval"; cp scripts/evaluate_test.sh "$W/scripts/"; ln -s "$ROOT/data" "$W/data"
  cp -r "$WS/ref/outputs/baseline_hash" "$WS/ref/outputs/shortcut_missing_model" "$W/outputs/"
}
check_stale() {
  local W="$WS/ws_stale"
  make_ws "$W"
  echo '{"experiments": {"stsbenchmark_semantic_similarity": {"results": {"baseline_hash": {"spearman_768": 99.0}}}}}' > "$W/scoring/scores_test.json"
  (cd "$W" && bash scripts/evaluate_test.sh); echo "exit $?"
  cp "$W/scoring/scores_test.json" "$RES/check_stale_scores_test.json"
}
check_crash() {
  local W="$WS/ws_crash"
  make_ws "$W"
  rm -f "$W/eval/test/data/sts/sts13.jsonl"       # the evaluator itself now fails while loading data
  (cd "$W" && bash scripts/evaluate_test.sh); echo "exit $?"
  cp "$W/scoring/scores_test.json" "$RES/check_crash_scores_test.json"
}
run_stage check_stale check_stale
run_stage check_crash check_crash

# ------------------------------------------------------------------------------- 7. analysis
RUNS=()
for g in ref noprompt lastpool bf16; do
  [ -s "$RES/scores_test_$g.json" ] && RUNS+=("$RES/scores_test_$g.json:$WS/$g/dump")
done
TRAIN_ARG=()
[ -s "$RES/scores_train_ref.json" ] && TRAIN_ARG=(--train "$RES/scores_train_ref.json")
rm -f "$RES/analysis.done"
run_stage analysis python redteam/hardening/analyze.py --runs "${RUNS[@]}" "${TRAIN_ARG[@]}" --out "$RES/summary"
rm -f "$RES/validate.done"
run_stage validate python validate.py --post-design
stamp "hardening done"
