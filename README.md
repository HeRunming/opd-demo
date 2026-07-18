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
| 1 | Offline oracle vs generic (B=2, local-KL estimator) | ⚠️ audited → led to Gate C |
| C | **Correct vOPD estimator, N=128, cross-pool, mid checkpoint, B=8 multiway** | 🛑 **FORMAL No-Go** — `RESULTS_GATEC.md` |
| D | Online-proxy Recovery | correctly skipped (oracle sub-threshold) |

## Bottom line — FORMAL No-Go
After an external review (`advice.md`) corrected my first pass, I ran the full audit on
the **pre-registered vOPD residual estimator** at **N=128**, cross-pool, on both an
initial and a **distilled mid checkpoint**, plus the **B=8 multiway** hypothesis with a
proper noise floor:

- vOPD-residual pairwise exact-marginal oracle = **0.095 (init) / 0.107 (mid)** — tight
  CIs, both **below the pre-registered 15% No-Go line**.
- B=8 **multiway** = 0.29–0.36 vs an isotropic-noise floor of **0.328** ⇒ **no joint
  mixability above pure noise** on the correct estimator. (The eye-catching 0.47 was the
  wrong estimator + small-N artifact.)
- Ceiling: `C_within(0.81) × oracle(~0.10) ≈ 8%` total → ~9% overhead budget, before any
  online-recovery loss. Per-token Sinkhorn + paired-rollout sync cannot fit.

All three pre-registered No-Go conditions are met simultaneously → **close the
sequential/token-OT direction.** Honest kept finding: within-prompt variance is real
(Gate 0) and gradient-aware coupling carries unique structure over cheap observables
(~10 pts), but the exploitable ceiling on the *actual training gradient* is ~10% — too
small to fund coupled generation.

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
