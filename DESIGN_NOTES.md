# Design Notes (current gym, after the final hardening iteration)

See `HARDENING.md` for the full account and evidence; this is the short version.

- **Submission contract.** `outputs/<name>/model.json` describes a GGUF embedding model (+ pooling,
  two task prompts, optional linear projection). The evaluators run the model themselves with llama.cpp;
  they never read numbers, labels or vectors written by the method, and never import `method/`.
- **Slices.** Visible: `data/sts/*.jsonl` (~40% of each MTEB STS test set) and
  `data/banking77/train.jsonl` (public train split, `probe`/`dev` parts). Hidden: `eval/test/data/`
  (~60% of the STS pairs, component-disjoint from the visible slice across *all* tasks; Banking77 public
  test split). `eval/test/build_data.py` rebuilds both from pinned public revisions.
- **Scored metrics.** Per experiment, quality on the full vector and on its first 128 dims
  (Spearman for 6 English STS tasks + STS17's 11 language pairs; MTEB few-shot probe accuracy for Banking77).
- **Enforced constraints (fail = worst value everywhere).** ≤ 500M parameters, ≤ 1 GB model files,
  output dim in [128, 768], finite vectors, valid spec.
- **Scripts.** `scripts/evaluate_test.sh` (no args) deletes stale scores, scores every method under
  `outputs/`, writes worst values for all methods if the evaluator crashes. `scripts/evaluate_train.sh`
  and `scripts/evaluate.sh` score the visible slice. `scripts/reproduce.sh` produces the reference.
- **Determinism.** Pinned llama-cpp-python 0.3.28 / numpy 2.4.6; vectors are thread-count invariant
  (verified); thread count follows usable CPUs (spinning llama.cpp threads stall on oversubscribed CPUs);
  evaluator scratch lives on the workspace disk (container `/tmp` is a small tmpfs).
- **Hardening tooling.** `redteam/hardening/` (variants, probes, analysis, the job script) and its
  results in `redteam/hardening/results/`.
