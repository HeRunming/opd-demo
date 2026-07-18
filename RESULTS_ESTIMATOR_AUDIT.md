# Estimator Audit (Gate E) — the correct causal PG estimators

**Run:** 2026-07-18. Final audit requested by `advice.md` (round 2): does the low
pairwise-coupling ceiling survive on a *correct* low-variance policy-gradient estimator,
rather than the crude full-return REINFORCE I used in Gate C?

Scripts: `c4_estimator_audit.py` (per-token dump + 4 estimators via retain_graph),
`c4_analyze.py`. Data: 16 prompts × (32 calibration + 32 eval) rollouts × {init, mid}.

## Accepted corrections from the review
1. **The old E2 = (Σc_t)·(Σ∇logπ) is a bad estimator** — full-return × total-score
   REINFORCE, which weights every token's score by the *whole* trajectory cost including
   past cost. Confirmed: its variance is ~4000× the local semi-grad. The correct causal
   estimator is **return-to-go**: `Σ_t G_t ∇logπ(y_t)`, `G_t=Σ_{k≥t}c_k`.
2. **Gaussian is not a "noise floor"** (it is maximally mixable via X↔−X). Dropped.
3. **multiway coordinate-descent is a heuristic lower bound, not an oracle** — cannot be a
   kill criterion. This audit reports **pairwise only**.
4. **E3 renamed RLOO-OPD**, not vOPD.
5. **Per-estimator consistent normalization**; value baseline **cross-fit** on a disjoint
   calibration split (no coupled-batch RLOO leakage).

## The four estimators (composed offline, sketch linearity)
- `E_local` = ∇Σ_t c_t (local reverse-KL semi-grad)
- `E_fullreturn` = E_local + C·Σ∇logπ (**the old bad E2**)
- `E_RTG` = E_local + Σ_t G_t ∇logπ(y_t) (**causal return-to-go — correct low-var PG**)
- `E_value` = E_local + Σ_t (G_t−V_t) ∇logπ(y_t) (RTG + cross-fit prefix value baseline)

Variance sanity (smoke): within-var RTG = 41% of E_fullreturn; value = 13%. So RTG/value
are genuinely the lower-variance estimators the review asked for.

## Results — pairwise cross-pool oracle (weighted within-prompt R, B=2)

| checkpoint | E_local | E_fullreturn (old E2) | **E_RTG (correct)** | **E_value (RTG+baseline)** |
|---|---:|---:|---:|---:|
| init | 0.197 | 0.103 | **0.117 [0.110, 0.123]** | **0.124 [0.112, 0.136]** |
| mid  | 0.146 | 0.120 | **0.140 [0.131, 0.148]** | **0.115 [0.104, 0.124]** |

Observable-length baseline stays ≤4% throughout; incremental oracle−observable ~8–16 pts.

## The decisive finding

**Fixing the estimator did NOT flip the verdict.** On the correct causal return-to-go
estimator — and on RTG plus a cross-fit value baseline — the pairwise exact-marginal
coupling oracle is **0.115–0.140, every CI upper bound below 0.15**. The correct RTG
estimator is if anything *marginally higher* than the crude full-return E2, not lower —
so the low ceiling was never an artifact of full-return score noise. The review's
pre-registered "reopen if 25–40%" did not trigger; its "accept stronger No-Go if RTG/value
still <15%" did.

This holds across the initial and the distilled (mid) checkpoint, with tight CIs.

## Verdict (adopting the review's exact framing)

> **Strong empirical No-Go for pairwise trajectory coupling under all tested OPD
> policy-gradient estimators (local, full-return, return-to-go, RTG+value), on GSM8K /
> Qwen2.5-0.5B→1.5B. Engineering No-Go for per-token sequential OT.**

The empirical pairwise oracle ceiling is stable at ~10–14% across estimators and
checkpoints — too low to fund the system cost of coupled generation (per-token scoring +
paired-rollout synchronization + Sinkhorn), whose break-even needs the reduction to
exceed the throughput loss.

**Not claimed:** a universal No-Go for *all* conceivable estimators, or for multiway
coupling with a proven optimal solver (only a heuristic lower bound was computed for
multiway; it is excluded from this verdict). Blockwise / prefix coupling on the causal
estimator remains formally untested, though the pairwise trajectory ceiling gives it
little room.

## What would still reopen it (pre-registered)
- A pairwise or *provably-optimal* multiway oracle ≥25% on the RTG/value estimator at a
  converged checkpoint.
- Evidence that blockwise/prefix coupling exceeds the trajectory-level pairwise ceiling.
Neither is suggested by the current data; the trajectory ceiling (~10–14%) upper-bounds
what any online method can recover.
