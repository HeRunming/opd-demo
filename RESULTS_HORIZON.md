# Gate H/M — Horizon & Multilevel allocation (new direction, version B)

**Run:** 2026-07-19. Dumps: `c5_horizon_dump.py` (nested-horizon sketched RTG & local-KL
gradients, 24 prompts × 64 rollouts × {init,mid}, horizons {32,64,128,256,320}, exact
telescoping verified err=0). Analysis: `c6_horizon_analyze.py` (frontier + naive E_comp),
`c7_decisive.py` (the honest common-basis comparison).

## The honest result: Multilevel is a No-Go; truncation can't be judged here

All methods judged by **MSE-to-full-horizon-truth (= bias² + variance) at EQUAL compute**,
with cal/eval split for any data-dependent allocation (RTG estimator):

| method | MSE-to-truth (mid) | E_comp | unbiased? |
|---|---:|---:|---|
| uniform-full (ref) | 3.31e6 | 1.00 | ✓ |
| best single truncation (H=128) | 9.07e6 | 0.36 | ✗ biased |
| **multilevel (MLMC)** | 2.80e7 | **0.12** | ✓ |

(init: multilevel E_comp=0.09, truncation 0.34.) **Multilevel is ~10× worse than doing
nothing.**

### Why multilevel fails (a clean, publishable negative)
The full-horizon RTG gradient's variance is **tail-dominated: 96% of the summed
increment-variance sits in the last two levels (H≥256).** Multilevel must sample those
high-variance tail increments (to stay unbiased), and sampling a high-variance level even
a few times makes its `V_ℓ/n_ℓ` term explode. Truncation instead *discards* the tail,
paying a bias² (~8e7) that is far smaller than the tail-variance price multilevel pays to
remain unbiased (~3e8).

In OPD the trajectory tail is simultaneously **high-variance and low-information**
(small bias contribution). So "biased-drop-the-tail" beats "unbiased-but-sample-the-tail."
This is the mechanistic explanation of the ESR/Prune-OPD empirical finding that short
horizons train fine.

### Correction to an earlier over-claim
An intermediate script (`c6`) reported multilevel E_comp≈2.8, which was a normalization
bug (it compared multilevel and uniform-full on different variance bases / a factor-P
mismatch). The common-basis `c7` computation is the correct one. I flag this rather than
bury it — same discipline as the earlier coupling rounds.

## Gate verdicts
- **Gate M (multilevel E_comp ≥ 1.5): No-Go.** E_comp = 0.09–0.12.
- **Gate H (truncation): NOT decidable by gradient fidelity.** Under an MSE-to-full-horizon
  criterion truncation also scores E_comp<1 (it is biased *toward full*), but this is
  exactly the criterion `advice.md` §2 warns is invalid for horizon: if the full-horizon
  teacher signal is itself harmful (ESR/Prune-OPD), short-horizon training can be *better*
  despite lower gradient fidelity. **Truncation's value can only be measured by real
  short-training validation accuracy, not gradient MSE.**

## What remains (the only live sub-question)
The prompt axis (Gate P) is a ~5–7% ceiling (see `RESULTS_GATEP.md`). The multilevel
estimator is dead. The one thing gradient-space analysis **cannot** settle — and that the
literature suggests is the real win — is **horizon truncation as a training-objective
change**: does training with short-horizon OPD reach equal/better validation accuracy at
lower compute? That requires the Gate T real-training experiment, not oracles.

## Recommendation
- Multilevel OPD: drop it (clean negative — the tail is high-variance/low-bias, so
  unbiased tail-correction is strictly wasteful).
- Prompt allocation: drop it (CV ceiling ~5–7%).
- **Horizon truncation: the only survivor, but it is not novel as gradient-allocation —
  it is POPD/TOPD/Prune-OPD territory, and can only be validated by real training.**
  Recommend a small fixed-compute training run (uniform-full vs best-global-truncation vs
  prompt-alloc) if the team wants to pursue it, with the honest expectation that this
  reproduces existing truncation work rather than establishing a new joint-allocation
  method.
