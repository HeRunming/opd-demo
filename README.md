# GOC-OPD — Gradient-aware Optimal Coupling for On-Policy Distillation

A pre-registered go/no-go feasibility sprint for reducing gradient variance in
On-Policy Distillation (OPD) by **negatively-correlated / exact-marginal coupling**
of within-prompt rollouts, instead of IID sampling.

## Idea in one line
In OPD a student samples B rollouts per prompt and averages their (reverse-KL vs
teacher) gradients. If those rollouts are **coupled** with exact marginals (a
Hungarian/OT permutation), the batch-gradient average has lower variance while the
estimator stays unbiased. The aggressive version does this as token-level sequential
OT during autoregressive generation.

## Why a gated sprint
The full method is expensive and easy to fool. So we answer four cheaper questions
first, each with a pre-registered stop line. **Gains multiply:**
`R_total ≈ C_within(Gate0) × R_oracle(Gate1) × Recovery(Gate2)`, and must beat the
system overhead `h_max = R_total/(1−R_total)` (Gate3).

| Gate | Question | Status |
|---|---|---|
| 0 | How much batch-grad variance is *within-prompt* (the coupling ceiling)? | ✅ **GO** — `C_within`≈0.81 @B=8 |
| 1 | How much of that ceiling can an exact-marginal oracle reach, above a cheap generic baseline? | 🛑 **No-Go for OT** — see `RESULTS_GATE1.md` |
| 2 | How much is recoverable from *online-observable* info? | skipped (oracle already fails) |
| 3 | Does the gain pay for the coupled-generation overhead? | skipped |

## Bottom line
**Gate 0 passes** (problem exists: ~97% of gradient variance is within-prompt), **but
Gate 1 kills the full OT direction.** The gradient-aware oracle — the theoretical ceiling
— beats a nearly-free rank-1 scalar antithetic by only ~4 within-prompt points (below the
pre-registered 5-pt bar), on a low-rank (~3–4 dim) geometry that lacks the antithetic
symmetry OT would exploit. Sketch fidelity verified (Spearman 0.96; sketch if anything
*over*-states the oracle). At most a weak "Conditional Go" for an almost-free scalar
antithetic sampler (~7% total reduction at B=8, shrinking as the student distills).

## Key files
- `GO_NOGO_PLAN.md` — corrected 4-gate plan (product formula, de-biasing, real B, bias/var split, baselines-on, checkpoint axis; QuasiMoTTo demoted to a defined Sobol-antithetic baseline).
- `gate0_variance_decomp.py` — real OPD per-rollout gradient dump + debiased law-of-total-variance → `C_within`.
- `RESULTS.md` — Gate 0 result.
- `init.md` — original proposal.

## Gate 0 headline (2026-07-18)
student Qwen2.5-0.5B+LoRA, teacher Qwen2.5-1.5B-Instruct, 64 GSM8K prompts × 32 rollouts.
**~97% of gradient variance is within-prompt.** `C_within` = 0.94 (B=2) / 0.81 (B=8) /
0.67 (B=16) — clears the 30% go-line at every B. The problem exists; risk now shifts to
Gate 1's *incremental-over-generic* test.
