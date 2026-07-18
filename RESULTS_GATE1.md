# Gate 1 — CORRECTED after review (advice.md)

**This supersedes the earlier "decisive No-Go" framing.** An external review
(`advice.md`) caught two real analysis errors of mine plus several
under-specifications. I accept them. Corrected status:

> **Engineering: No-Go on full per-token / sequential Sinkhorn.**
> **Scientific: PROVISIONAL No-Go** — pending the actual-vOPD-estimator + N=128 +
> mid-checkpoint audit (steps C/D below). Not yet a formal kill of the whole
> gradient-coupling / MMOT idea.

Audit script: `gate1_audit.py` (CPU, raw exact-marginal, no isotropic subtraction,
macro + variance-weighted, 50× repeated subsampling, cross-pool matching, B=8 multiway
with nulls). Sketch fidelity still holds (`sketch_fidelity.json`, Spearman 0.96).

---

## What I got WRONG (accepted)

1. **top-PC is NOT a "nearly-free online baseline."** It does SVD on the *realized*
   rollout gradients and pairs by the 1st-PC projection — information unavailable before
   generation. It is a **rank-1 offline gradient oracle**. So "oracle beats cheap baseline
   by only 4 pts" was wrong. Against a *genuinely observable* baseline (rollout length),
   the full oracle leads by **~10 pts** (weighted N=32: 0.114 vs 0.062), not 4.

2. **The isotropic-null subtraction is mathematically invalid.** For X~N(0,Σ), Y=−X is a
   legal exact-marginal coupling with (X+Y)/2=0 ⇒ population pairwise reduction is 100%,
   not 0. The small empirical null reduction is slow finite-sample convergence, not a
   "spurious floor" to subtract. `R_oracle_debiased` is dropped. (My headline 0.128 used
   raw extrapolation, not this subtraction, so the negative signal survives — but the
   "multiple mutually-confirming evidence, hard conclusion" wording does not.)

3. **I measured the wrong estimator.** The code computes a sampled-prefix,
   full-vocabulary **local reverse-KL semi-gradient** (next-token KL summed exactly over
   vocab), not the pre-registered **vOPD residual gradient** (nor vanilla sampled-token
   OPD). It has already integrated out next-token sampling noise and omits the
   prefix-visitation score-function term. So this cannot be stated as "vOPD is
   un-couplable."

4. **Only B=2 tested; macro-average instead of variance-weighted; single subsample per N;
   no CI; eff-dim (3–4) grows with N so is finite-sample-biased downward.** All fixed
   below except N>32 (needs new GPU data).

---

## Corrected numbers (raw exact-marginal, within-prompt, B=2)

Cross-pool Hungarian (splits N into two disjoint pools → removes the diagonal-forbidden
without-replacement artifact). 50× repeated subsampling. Variance-weighted is primary.

| N | full oracle (crosspool) weighted [95% CI] | rank-1 grad-oracle (topPC, offline) | observable: length | observable: correctness |
|---:|---|---:|---:|---:|
| 8  | 0.206 [0.189, 0.228] | 0.201 | 0.169 | 0.146 |
| 16 | 0.144 [0.126, 0.171] | 0.133 | 0.096 | 0.065 |
| 24 | 0.123 [0.103, 0.149] | 0.109 | 0.073 | 0.044 |
| 32 | 0.114 [0.093, 0.144] | 0.099 | 0.062 | 0.032 |

- Full oracle (weighted) declines with N and sits at **~11%** at N=32, CI straddling the
  pre-registered 15% line. The cross-pool value is slightly below the old self-pool 0.12
  (the artifact was real but small).
- **Full oracle − observable-generic ≈ 5–10 pts** across N. This is the honest incremental
  (both differenced at equal N). It is *not* below the 5-pt bar the way I claimed — the
  observable baselines here are weak (only length/correctness were stored; log-prob, KL,
  entropy, embedding were not computed — a genuine gap in the experiment).

## B=8 multiway — the review's key hypothesis, tested honestly

| quantity (weighted R, B=8) | value |
|---|---:|
| multiway coordinate-descent, N=32 | **0.470** [0.429, 0.531] |
| four independent pairs, N=32 | 0.077 |
| multiway vs N=12/16/24/32 | 0.736 / 0.671 / 0.527 / 0.470 |
| **multiway N→∞ extrapolation** | **0.312** |
| multiway ISOTROPIC null (pure noise, N=32) | **0.397** |
| multiway covariance-matched Gaussian null | 0.941 |

**Interpretation — the 0.47 is mostly a finite-sample balancing artifact, not real
joint mixability:** with 8 permutations optimized over only 32 samples, even *pure
isotropic noise* balances to R=0.40. Real gradients reach 0.47, only ~7 pts above the
pure-noise floor, and the real value decays monotonically with N (→0.31 extrapolated)
while the null decays too. So the striking "0.47 ≫ pairwise 0.08" gap is dominated by
degrees-of-freedom overfitting in the small pool.

**But** (holding to the same discipline that broke my first conclusion): this is *not* a
clean kill of multiway either. Extrapolated 0.31 with a shrinking-but-nonzero gap over
the null means multiway *could* retain real value at large N. Only N=128 data settles it.

---

## Ceiling arithmetic (why engineering No-Go still holds)

Even taking the corrected pairwise oracle at face value and combining with Gate 0 via the
product rule:

```
C_within(B=8) 0.81  ×  pairwise oracle 0.11–0.13  ≈  9–10.5%   total batch-grad reduction
```

× any online proxy recovery (<1) ⇒ leaves ~5% budget for coupled-generation overhead.
Per-token scoring + paired-rollout sync + Sinkhorn cannot fit in ~5%. **The full-OT
engineering path is not economically viable**, independent of the multiway question.

---

## Minimal remaining audit before a FORMAL scientific verdict (from advice.md)

Done here (A+B, CPU): drop isotropic subtraction ✓, weighted R ✓, repeated subsampling+CI ✓,
cross-pool ✓, baseline renaming ✓, B=8 multiway + nulls + N-scaling ✓.

Still needed (C+D, ~1–3 GPU-days) before formally ending the project:
- **C.** New dump: 16–32 anchor prompts × **128 rollouts** × 2 checkpoints (init + mid-OPD),
  storing THREE gradients: (1) local full-KL (current), (2) vanilla sampled-token OPD,
  (3) vOPD residual. Cross-pool matching between two disjoint 64-pools; 20 splits + prompt
  bootstrap. This kills the small-N artifact and tests the *correct* estimator + a
  distilled checkpoint. Also gives multiway its N=128 test.
- **D.** Only if the oracle re-passes on the correct estimator/checkpoint: real
  online-observable proxies (global PC from *other* prompts, lagged-checkpoint PC, total
  KL, entropy, log-prob, embedding) and compute Recovery = (V_iid−V_proxy)/(V_iid−V_oracle).

## Pre-registered stop lines (from advice.md, adopted)
- **Formal No-Go** if, on the real vOPD estimator at a mid checkpoint:
  pairwise weighted R ≤ 15% (CI upper < 20%) AND B=8 multiway weighted R ≤ 20% AND
  C_within(B=8) × R_B8 < 15%.
- **Conditional-Go** (cheap scalar sampler only) if a global/lagged scalar score recovers
  ≥40% of oracle gain, total batch-var reduction ≥5–8%, gen overhead ≤2–3%, stable at mid
  checkpoint.
- **Re-Full-Go** if actual-vOPD B=8 weighted oracle ≥30%, incremental over observable
  generic ≥10 pts, stable at mid checkpoint, proxy Recovery ≥40%.

## Current recommendation
Stop building the token-level Sinkhorn system now (engineering No-Go). Run the small C+D
audit before formally closing the science. My prior remains negative — the ceiling
arithmetic is unforgiving and both pairwise and multiway signals decay with N — but the
earlier "decisive No-Go" was overstated, and the correct-estimator + N=128 + mid-checkpoint
checks are cheap enough to be worth doing before a formal kill.
