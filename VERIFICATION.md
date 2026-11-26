> **Superseded.** This report describes an earlier version of the gym (per-pair JSONL artifacts, six English STS tasks). The current contract, experiments and verification are in `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace was a working `secondary_claims` reproduction for EmbeddingGemma-style compact text embeddings on six paper-reported English STS-family tasks. The completed artifacts and validation supported the claimed milestone, but an unrun Banking77 extension had been partially added to scripts, scoring, and documentation and `action.yaml` still pointed at that unfinished job.

## Issues Found

- **Critical**: `action.yaml` would have submitted an unexecuted Banking77 job, while no Banking77 artifact or score existed.
- **Critical**: `scoring/reference.json`, scripts, and docs exposed the unrun Banking77 experiment, creating a phantom scoring target.
- **Minor**: `briefing/evaluation.md` and `scoring/DIRECTION.md` contained avoidable method-specific wording in files intended for method-agnostic or method-safe use.
- **Minor**: URL portability needed direct verification.

## Fixes Applied

- Removed the incomplete Banking77 code paths, data loader, evaluator, baseline, script branches, scoring entry, and documentation references.
- Restored `reference.json` to the six completed STS-family experiments and normalized weights over those experiments.
- Kept the train/test calibration metrics in `reference.json` because `scores_train.json` and `scores_test.json` legitimately score them.
- Reworded method-agnostic documentation to describe the embedding task and artifact contract without naming the reproduced method.
- Verified all seven download URLs return HTTP 200, no committed code references `shared/`, `eval/` does not import from `method/`, and the hidden train/test scripts discover methods rather than hardcoding one.
- Ran `python validate.py --compare`, shell syntax checks, and Python bytecode compilation successfully.

## Final Judgment

The workspace is ready to serve as a research gym for compact text embedding improvements. From-scratch agents can use the method-agnostic problem, data, and evaluator without seeing method internals; improve-mode agents can build on the reproduced method and compare against the six completed STS-family scores.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: the reproduction uses the public GGUF Q8 checkpoint because the official bf16 safetensors checkpoint is gated.
