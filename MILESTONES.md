# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.
