# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

### [2026-06-13 06:13] - secondary_claims
- Final verification removed an unrun Banking77 extension from scripts, scoring, and documentation so the gym only exposes completed experiments.
- Verified all download URLs return HTTP 200, no committed code references `shared/`, and `eval/` remains independent from `method/`.
- `python validate.py --compare`, shell syntax checks, and Python bytecode compilation all pass; milestone remains `secondary_claims`.

### [2026-11-26] - secondary_claims (final hardening)
- The hidden test now runs the submitted model itself on held-out texts (component-disjoint across all STS
  tasks), enforces the 500M-parameter / 1 GB / 768-dim budget, and scores only quality (full and 128-d).
- Reference restored to the paper's evaluation protocol (model-card prompts): hidden-test Spearman
  STSB 87.93, SICK-R 82.68, STS12 79.28, STS13 84.28, STS14 84.19, STS15 87.84, STS17 86.08, Banking77
  accuracy 91.50 (paper 88.16 / 81.37 / 79.32 / 86.42 / 83.67 / 89.35 / 84.42 / 91.45).
- A visible-data linear adapter beats the reference by +1.94 [+1.72, +2.17] (composite); ablations and
  shortcuts score lower or fail. Details in `HARDENING.md`.
