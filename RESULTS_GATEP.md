# Gate P — Prompt-level rollout allocation (reconnaissance, reuses Gate E dumps)

**Run:** 2026-07-19. CPU, `gate_p_prompt_alloc.py`, on existing Gate E dumps
(16 prompts × 32 rollouts × {init,mid}, RTG & value estimators). Honest cal/eval split.

## Result: Gate P NOT passed (prompt axis is weak)

All methods compared at the SAME cost budget (Σ n_j c_j = 8·Σc_j; budget-check ≈1.0).
R = MSE reduction vs uniform. Oracle uses true eval-split V_j (upper bound).

| ckpt / estimator | V heterogeneity max/min | oracle R | cost_aware (feasible) R | best proxy recovery |
|---|---:|---:|---:|---:|
| init / RTG   | 12.3× | +0.093 | −0.050 | all negative |
| mid / RTG    | 11.7× | +0.103 | +0.089 | pilot4 +0.68 |
| init / value | 3.6×  | +0.048 | −0.040 | all negative |
| mid / value  | 3.6×  | +0.048 | −0.040 | all negative |

## Why — the analytic ceiling (does NOT depend on P=16)

Prompt allocation's max MSE reduction at equal cost is `1 − (E√V)² / E[V]`, a pure
function of the gradient-variance coefficient of variation CV:

| CV(V) | 0.4 | 0.6 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| max reduction | 3.6% | 7.3% | 15.6% | 24.8% | 32.0% |

Measured CV ≈ 0.4–0.6 → ceiling ~4–7%. To reach the 20% Gate-P line you'd need CV≳1.3.
The oracle's measured ~10% is consistent (slightly inflated by small-sample optimism).
**Large variance *ratio* (12×) ≠ large allocation gain** — a few outlier prompts don't
move `E√V/√E[V]` much.

Two further nails:
- Feasible `n∝√(V/c)` is often *worse* than uniform (R<0): cost (length) and V correlate,
  so √(V/c) partly cancels the signal and adds estimation noise.
- Proxy recovery is mostly negative: pilot-2/4, KL, length give V̂_j too noisy to allocate
  on — worse than uniform. Even a 10% oracle is unreachable online here.

## Verdict
Prompt-only allocation (DynaMO-style, applied to OPD) is a **weak No-Go** on GSM8K /
Qwen2.5-0.5B→1.5B: the variance-CV ceiling is ~5–7%, and it's not recoverable online.
Consistent with the coupling result — within-prompt structure (whether via coupling OR
prompt allocation) offers <~15%. **Decision: skip the prompt axis; pursue the
horizon / multilevel axis**, which is the genuinely novel part of the new direction and
does not depend on prompt heterogeneity.
