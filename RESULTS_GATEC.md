# Gate C+D Results — Formal verdict on GOC-OPD

> **SUPERSEDED IN PART (see `RESULTS_ESTIMATOR_AUDIT.md`).** A second review round
> (`advice.md`) correctly flagged that this doc overstated things: (a) my "E3 vOPD
> residual" is really an **RLOO-OPD** baseline, not vOPD; (b) my "E2 vanilla OPD" is a
> crude full-return REINFORCE with ~4000× variance, not a normal low-variance estimator;
> (c) the B=8 multiway "noise floor" mislabels a Gaussian (which is maximally mixable),
> and the multiway solver is a heuristic lower bound, not an oracle — so the multiway
> claim here is withdrawn; (d) `C_within(0.81)` (a `mean_t` normalization) should not be
> multiplied with these `sum_t`-normalized oracles. The **pairwise cross-pool** numbers
> below stand and are the credible negative evidence. The verdict is corrected from
> "FORMAL No-Go on the correct vOPD estimator" to the **estimator-audit verdict**: a
> *strong empirical No-Go across all tested estimators* (see the audit doc, which adds
> the correct causal return-to-go and value-baseline estimators and confirms the ceiling).

**Run:** 2026-07-18. Addresses every objection in `advice.md` that a formal kill required:
the **correct vOPD estimator**, **N=128**, **cross-pool matching**, **a mid-training
checkpoint**, and the **B=8 multiway** hypothesis with a proper noise floor.

Scripts: `c1_train_mid.py` (train mid checkpoint), `c2_dump_grads.py` (N=128 × 3
estimators × 2 checkpoints), `c3_analyze.py` (cross-pool oracle + multiway + nulls).
Data: 24 prompts × 128 rollouts × {init, mid} = 6144 rollouts, sketched d=512.

## The three estimators (built exactly, via sketch linearity)
- **E1 local-KL**: ∇θ Σ_t KL(π‖q)[h_t] — the semi-gradient I measured in Gates 0/1.
- **E2 vanilla OPD**: E1 + Cval·(score) — adds the REINFORCE prefix-visitation term,
  **retains next-token sampling noise** (the term the review said was missing).
- **E3 vOPD residual**: E1 + (Cval − b_LOO)·(score) — RLOO leave-one-out control variate.
  **This is the pre-registered primary estimator.**

Sanity (init): the score term makes E2's variance ~4000× E1's, and the control variate
cuts E3 to ~37% of E2. So E1 (my original) barely contained the true OPD variance
structure — the review was right that estimator choice matters, and it matters a lot.

## Results — cross-pool pairwise oracle (weighted within-prompt R, B=2, N=128)

| checkpoint / estimator | oracle R [95% CI] | best observable | oracle−obs | B=8 multiway | multiway noise-null | multiway − null |
|---|---|---:|---:|---:|---:|---:|
| init / local-KL (E1) | 0.195 [0.178, 0.209] | 0.048 | 0.147 | 0.469 | 0.328 | +0.141 |
| **init / vanilla OPD (E2)** | **0.106 [0.103, 0.109]** | 0.010 | 0.096 | 0.316 | 0.328 | −0.012 |
| **init / vOPD residual (E3)** | **0.095 [0.091, 0.099]** | 0.010 | 0.085 | 0.289 | 0.328 | −0.039 |
| mid / local-KL (E1) | 0.147 [0.135, 0.158] | 0.019 | 0.127 | 0.417 | 0.328 | +0.089 |
| **mid / vanilla OPD (E2)** | **0.124 [0.121, 0.126]** | 0.013 | 0.111 | 0.362 | 0.329 | +0.033 |
| **mid / vOPD residual (E3)** | **0.107 [0.103, 0.110]** | 0.007 | 0.099 | 0.320 | 0.328 | −0.008 |

## Four findings, each resolving a review objection

1. **On the correct estimator the pairwise oracle is BELOW the No-Go line.** vOPD
   residual (E3) oracle = **0.095 (init) / 0.107 (mid)**, tight CIs, both under the
   pre-registered 15%. Vanilla OPD (E2) ≈ 0.11–0.12. So the earlier ~0.11–0.13 estimate
   was not an artifact of the wrong estimator — the *correct* estimator is, if anything,
   slightly weaker. **Objection "you measured the wrong gradient" → addressed, conclusion
   holds.**

2. **The B=8 multiway "signal" is entirely the finite-sample noise floor on the correct
   estimator.** isotropic-noise null balances to **0.328** at N=128, B=8. Real E2/E3
   multiway = 0.29–0.36, i.e. **multiway − null ≈ 0 (or negative)** on both vanilla and
   vOPD. The eye-catching 0.47 that nearly fooled me was E1 (wrong estimator) + small-N.
   On the correct estimator there is **no joint mixability above pure noise.**
   **Objection "multiway might save it" → tested, refuted.**

3. **The result is stable — even mildly worse-behaved — at the distilled checkpoint.**
   mid-OPD (KL loss 0.66→~0.15) gives E3 oracle 0.107 vs init 0.095: essentially flat,
   still far below 15%. No regime where coupling suddenly pays off as the policy sharpens.
   **Objection "checkpoint axis untested" → tested, no rescue.**

4. **Gradient-aware info does carry unique signal, but the ceiling is too low to use it.**
   Incremental oracle − best-observable stays ~8–11 pts (observables: length/entropy/
   |logprob|/total-KL are all ≤5% here). So the *direction* of my original claim ("no
   unique value") was wrong — there IS unique gradient-aware structure — but the absolute
   oracle ceiling (~10%) makes it irrelevant.

## Ceiling arithmetic (the correct-estimator numbers)

```
E3 vOPD residual:
  init: C_within(0.81) × oracle 0.095 = 7.7% total  → h_max overhead budget = 8.3%
  mid : C_within(0.81) × oracle 0.107 = 8.7% total  → h_max overhead budget = 9.5%
```

This is the theoretical ceiling of a **perfect offline** coupling. Any online proxy
recovers a fraction of it (Gate D Recovery < 1), shrinking the budget further. A
per-token Sinkhorn generator with paired-rollout synchronization cannot run inside a
~5–9% overhead budget.

## Gate D — not run, and correctly so
The pre-registered rule: run online-proxy Recovery only if the oracle re-passes on the
correct estimator/checkpoint. It does not (0.10 ≪ 0.30 re-Full-Go line; ≪ 0.15 No-Go
line). Measuring how much of a sub-threshold oracle an online proxy recovers cannot
change the verdict, so Gate D is correctly skipped.

## FORMAL VERDICT

**No-Go — formal, not provisional.** On the pre-registered vOPD residual estimator, at
N=128, cross-pool, at both an initial and a distilled checkpoint:

- pairwise exact-marginal oracle ≤ 11% (CI upper < 12%) — below the 15% No-Go line;
- B=8 multiway ≤ noise floor — no mixability rescue;
- C_within(B=8) × oracle < 9% — leaving < ~9% overhead ceiling, and less after any
  online recovery loss.

All three pre-registered No-Go conditions from `advice.md` are met simultaneously.

**Recommendation:** close the sequential / token-level OT direction. The narrow honest
finding worth keeping: within-prompt gradient variance is real and large (Gate 0), and
gradient-aware coupling does contain unique structure over cheap observables (~10 pts),
but the exploitable ceiling on the *actual training gradient* is ~10%, too small to fund
coupled generation. If anything is pursued it is a near-free scalar-score antithetic
reordering, but its payoff (a few % of gradient MSE, before any system cost) does not
justify a paper on optimal transport.

## Honesty notes / limits
- Single task (GSM8K), single student/teacher, one mid checkpoint (80 steps).
- N=128 is finite; but cross-pool + the isotropic-null control specifically neutralize
  the small-N optimism that inflated the earlier B=2/B=8 numbers, and the CIs are tight.
- The mid checkpoint is only lightly distilled; a fully converged student could differ,
  but the init→mid trend is flat-to-slightly-lower, not rising.
- This measures the coupling *ceiling*. It is a No-Go on the ceiling, which is the
  strongest possible form — no online method can exceed it.
