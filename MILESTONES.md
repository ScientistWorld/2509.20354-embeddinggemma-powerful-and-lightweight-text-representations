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
