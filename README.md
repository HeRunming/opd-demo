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
| C | N=128, cross-pool, mid checkpoint, full-return + RLOO estimators | 🛑 pairwise oracle ~10% |
| E | **Correct causal estimators: return-to-go + value baseline** | 🛑 **Strong empirical No-Go** — `RESULTS_ESTIMATOR_AUDIT.md` |

## Bottom line — Strong empirical No-Go (engineering No-Go for token-OT)
Two rounds of external review (`advice.md`) corrected real errors in my earlier passes
(the "cheap" top-PC baseline was actually an offline gradient oracle; an invalid
isotropic-null subtraction; a crude full-return REINFORCE estimator; a Gaussian
mis-labeled as a noise floor; a heuristic multiway lower-bound over-claimed as an oracle).
After fixing all of them:

- Pairwise exact-marginal coupling oracle is **stable at ~10–14%** (weighted, cross-pool,
  tight CIs) across **all tested estimators** — local semi-grad, full-return REINFORCE,
  **causal return-to-go**, and **RTG + cross-fit value baseline** — and across an initial
  and a distilled checkpoint. Fixing the estimator did **not** lift the ceiling.
- That ceiling upper-bounds any online method and is too low to fund coupled generation
  (per-token scoring + paired-rollout sync + Sinkhorn).

**Verdict:** *Strong empirical No-Go for pairwise trajectory coupling under all tested OPD
policy-gradient estimators on GSM8K / Qwen2.5-0.5B→1.5B; engineering No-Go for per-token
sequential OT.* Not claimed: a universal No-Go for every estimator, or for multiway with a
provably-optimal solver (only a heuristic lower bound was computed and is excluded from the
verdict). Honest kept finding: within-prompt variance is real (Gate 0) and gradient-aware
coupling carries unique structure over cheap observables (~8–16 pts), but the exploitable
trajectory ceiling on the actual training gradient is ~10–14%.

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

## Follow-up direction: resource allocation (prompt / rollout / horizon)
After the coupling No-Go, the project pivoted (`new_goal.md`) to budget-constrained
allocation: does distributing rollouts across prompts / horizons beat uniform OPD?

| Gate | Question | Status |
|---|---|---|
| P | Prompt-level rollout allocation (`n_j∝√(V_j/c_j)`) | 🛑 likely weak No-Go — `RESULTS_GATEP.md` |
| M | Multilevel (MLMC) horizon estimator | ⚠️ **critical region E_comp≈0.84–1.0 — undecided** (`RESULTS_HORIZON.md`) |
| H | Horizon truncation | ⚠️ high fidelity-E_comp but not a training criterion — needs real training |

- **Prompt allocation:** measured empirical oracle ~4–10% (depends on ckpt/estimator),
  feasible cost-aware often *worse* than uniform, proxy recovery mostly negative → likely
  weak No-Go (a flat-baseline + multi-split tightening is still pending).
- **Multilevel OPD:** after fixing a **factor-P²** normalization bug (which had wrongly
  produced "E_comp≈0.1, clean No-Go" — **retracted**), plus using the correct full-horizon
  cost model and exclusive-future RTG, independent-level MLMC lands at **E_comp≈0.84 (init)
  / 1.00 (mid)** — a critical region, neither Go nor clean No-Go. A correctly-derived
  nested-continuation estimator is not yet modeled.
- **Horizon truncation** scores high fidelity-E_comp (~6–7) but only measures closeness to
  the *full-horizon* gradient, which may itself be a poor target — decidable only by real
  short-training accuracy (POPD/TOPD/Prune-OPD territory).
