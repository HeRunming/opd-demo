# Gate 0 Results — Within-Prompt Variance Ceiling (C_within)

**Run:** 2026-07-18. Script `gate0_variance_decomp.py`. Real OPD gradients.
**Setup:** student Qwen2.5-0.5B(base)+LoRA r16 · teacher Qwen2.5-1.5B-Instruct(frozen) ·
64 GSM8K prompts × 32 on-policy rollouts · reverse-KL OPD gradient · CountSketch d=512 ·
debiased law-of-total-variance · 1000× prompt-level hierarchical bootstrap.
Student overall GSM8K acc = 12.1% (expected for 0.5B base; irrelevant to the variance question).

## Headline

| B (rollouts/prompt) | C_within | 95% CI |
|---:|---:|---|
| 1 | 0.971 | — |
| **2** | **0.943** | **[0.925, 0.959]** |
| 4 | 0.892 | — |
| **8** | **0.809** | **[0.758, 0.853]** |
| 16 | 0.674 | — |

Between-prompt (debiased) vs within-per-rollout trace ratio = **0.030**. i.e. **~97% of
the raw gradient-variance pool is within-prompt**, only ~3% is between-prompt.

Per stratum (B=8): hard prompts (n=58) C_within=0.81, mid (n=6) C_within=0.80 — **the
ceiling is NOT concentrated in mid-difficulty prompts; it is uniformly high.** (No easy
prompts at this student's skill level.)

Figure: `gate0_out/fig1_variance_decomp.png`.

## Verdict: **GO — clears the Gate 0 bar with large margin, at every realistic B.**

Even at B=16 the coupling ceiling (67%) is more than 2× the 30% "go" line, and the CI
lower bound at B=8 (76%) is far above it. Within-prompt rollout noise is overwhelmingly
the dominant term in the OPD batch gradient. **The problem this project targets genuinely
exists.** Proceed to Gate 1.

## Why the number is this high (and what it does NOT yet prove)

This large `C_within` is expected and believable for this regime, but read it carefully:

1. **Undistilled student, temp=1, top-p=1, top-k off.** Maximum-entropy sampling on a
   weak 0.5B base ⇒ rollouts for one prompt are very diverse ⇒ within-prompt variance is
   near its ceiling. As the student distills and sharpens, within-prompt variance shrinks
   and `C_within` **will fall** (the B=16 → 67% drop already shows this sensitivity).
   → **Re-run Gate 0 at a mid-training checkpoint** (Fix 6). If it stays >30% there, the
   GO is durable; if it collapses, coupling only helps early training.

2. **`C_within` is a CEILING, not an achievable gain.** It says "if a perfect coupling
   drove within-prompt covariance to zero, batch-gradient variance would drop by up to
   94% (B=2) / 81% (B=8)." Gate 1 (`R_oracle`) then measures how much of that ceiling an
   *exact-marginal* coupling can actually reach, and Gate 2 how much is recoverable
   *online*. Recall the product: `R_total ≈ C_within × R_oracle × Recovery`. A high
   ceiling is necessary, not sufficient.

3. **The generic-baseline bar just got more important.** With 97% of variance
   within-prompt, even trivial antithetic sampling will capture *some* of it. So Gate 1's
   decisive metric is the **incremental** gain of the gradient-aware oracle over a cheap
   generic antithetic/copula baseline (`R_oracle − R_best_generic ≥ 10 pts`), not the raw
   oracle. If a scrambled-Sobol antithetic already grabs most of the 94%, the
   gradient-aware machinery is unjustified and the landing is "Conditional Go."

4. **Sketch caveat.** d=512 CountSketch preserves traces in expectation; Gate 1 must run
   the sketch-fidelity check (Spearman ≥ 0.9 on pairwise inner products vs full LoRA
   gradients) before trusting oracle-assignment numbers.

## Bottom line for the sprint
Gate 0 passes decisively → the direction is **not** dead on arrival. But the very high
ceiling shifts all the risk onto **Gate 1's incremental-over-generic test** and **Gate
2's online recoverability** — which is exactly where the "full token-OT vs cheap copula"
question gets decided. Next cheapest decisive step: **Gate 1 offline oracle + the
generic-antithetic baseline**, run at B=8 and at a distilled checkpoint.
