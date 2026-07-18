# Gate P — Prompt-level rollout allocation (reconnaissance, reuses Gate E dumps)

**Run:** 2026-07-19. CPU, `gate_p_prompt_alloc.py`, on existing Gate E dumps
(16 prompts × 32 rollouts × {init,mid}, RTG & value estimators). Honest cal/eval split.

## Result: Gate P NOT passed (prompt axis is weak)

All methods compared at the SAME cost budget (Σ n_j c_j = 8·Σc_j; budget-check ≈1.0).
R = MSE reduction vs uniform. Oracle uses true eval-split V_j (upper bound).
**Note (advice.md §5):** the "uniform" baseline here is `alloc_from_score(ones,cost,C)` which
gives `n_j∝1/√c_j`, not a flat `n_j=8`; so the oracle gain vs a truly-flat baseline may be
slightly understated. Numbers below are corrected to match `gateP_results.json` (an earlier
version transposed the init/RTG and init/value rows).

| ckpt / estimator | V heterogeneity max/min | CV | oracle R | cost_aware (feasible) R | best proxy recovery |
|---|---:|---:|---:|---:|---:|
| init / RTG   | 6.2×  | 0.49 | +0.037 | −0.050 | all negative |
| init / value | 12.3× | 0.60 | +0.093 | −0.040 | all negative |
| mid / RTG    | 11.7× | 0.61 | +0.103 | +0.089 | pilot4 +0.68 |
| mid / value  | 3.6×  | 0.40 | +0.048 | −0.040 | all negative |

## Why — the analytic ceiling

Prompt allocation's max MSE reduction at equal cost is the exact empirical
`R* = 1 − (E√V)² / E[V]`. This is **not a pure function of CV** (advice.md §5) — it depends
on the full shape of the V distribution. The table below assumes log-normal V and is only a
rough guide, not the operative number:

| CV(V), lognormal | 0.4 | 0.6 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| approx max reduction | 3.6% | 7.3% | 15.6% | 24.8% | 32.0% |

The **operative** numbers are the measured empirical oracles above: **~4–10%**, all well
below the 20% Gate-P line. `Large variance *ratio* (12×) ≠ large allocation gain` — a few
outlier prompts don't move `E√V/√E[V]` much.

Two further nails:
- Feasible `n∝√(V/c)` is often *worse* than uniform (R<0): cost (length) and V correlate,
  so √(V/c) partly cancels the signal and adds estimation noise.
- Proxy recovery is mostly negative: pilot-2/4, KL, length give V̂_j too noisy to allocate
  on — worse than uniform. Even a 10% oracle is unreachable online here.

**Caveat (not yet fixed here):** the reviewer notes the "uniform" baseline should be a flat
`n_j=8` and the oracle should be reported continuous (no rounding), over 50–100 cal/eval
splits, before a *formal* prompt No-Go. The current single-split numbers point to weak
No-Go but that last tightening is pending.

## Verdict
Prompt-only allocation (DynaMO-style, applied to OPD) is a **weak No-Go** on GSM8K /
Qwen2.5-0.5B→1.5B: the variance-CV ceiling is ~5–7%, and it's not recoverable online.
Consistent with the coupling result — within-prompt structure (whether via coupling OR
prompt allocation) offers <~15%. **Decision: skip the prompt axis; pursue the
horizon / multilevel axis**, which is the genuinely novel part of the new direction and
does not depend on prompt heterogeneity.
