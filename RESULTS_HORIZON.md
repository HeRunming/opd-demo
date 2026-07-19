# Gate H/M — Horizon & Multilevel (CORRECTED after advice.md round 3)

> **RETRACTION.** The previous version of this file claimed "Multilevel E_comp ≈ 0.09–0.12,
> ~10× worse than uniform, clean No-Go." **That was wrong** — it contained a factor-P
> normalization error (the MLMC MSE was divided by P instead of P²). The reviewer caught
> it. Corrected below. The honest MLMC result is a **critical-region ~1.0, neither Go nor
> No-Go**, and the earlier "clean negative" narrative is withdrawn.

**Runs:** `c5_horizon_dump.py` (now with **exclusive-future RTG**), `c8_corrected.py`.
24 prompts × 64 rollouts × {init,mid}, horizons {32,64,128,256,320}, telescoping exact.
Dumps in `gateH2_out/`.

## Three math errors fixed (all confirmed against the data)
1. **factor-P²**: `MSE(ĝ)=(1/P²)Σ_j Var(μ̂_j)`. The MLMC line divided by P, not P² →
   understated E_comp by P=24×. (This means my earlier claim "c6's 2.8 was the bug, c7 is
   right" was backwards — c6 used 1/P², c7 didn't.)
2. **independent-MLMC cost model**: an independent level-ℓ correction needs a trajectory
   generated to H_ℓ, so `c_ℓ ≈ E[min(T,H_ℓ)]` (full horizon), **not** the increment length
   `H_ℓ−H_{ℓ-1}`. Using increment length overstates efficiency.
3. **exclusive-future RTG**: `G_t⁺=Σ_{k>t}c_k` (y_t cannot affect c_t, fixed by prefix h_t).
   The old inclusive `Σ_{k≥t}` added a zero-mean but variance-inflating self term that
   exaggerated late-increment variance.

## Corrected results (exclusive RTG, factor-P² fixed)

| checkpoint | MLMC E_comp (full-horizon cost, **correct**) | MLMC E_comp (incremental cost) | tail frac (H≥256) of increment-var |
|---|---:|---:|---:|
| init | **0.84** | 2.40 | 0.82 |
| mid  | **1.00** | 2.87 | 0.96 |

**Correction to my own framing (advice.md round 4):** it is NOT rigorous to say "the truth
lies between 0.84 and 2.87." Those are **two different algorithms**, not a
conservative/optimistic bound on one:
- full-horizon cost = standard **independent-level MLMC** (each ΔG_ℓ sample needs its own
  trajectory to H_ℓ). These dumps implement this → **0.84 / 1.00**.
- incremental cost (2.4/2.9) needs a **nested-continuation estimator** (shared prefixes,
  randomized continuation, level covariance) that is **not yet built** — so 2.4–2.9 is not
  an upper bound on the real answer, only "potential IF prefix reuse were free."

Tail domination survives the exclusive-RTG fix at mid (0.96) but init barely changed
(0.82); the inclusive self-term was a smaller effect than feared.

### Hierarchy search settles independent-level MLMC (`c9_hierarchy_search.py`)
The 5-level grid is itself a design choice, and {320}-alone == uniform-full, so
`max_hierarchy E_comp ≥ 1` by construction — 0.84 only proved "all-5-levels is a bad
hierarchy." I enumerated **all 16 non-empty horizon subsets containing 320** on the existing
dumps (full upper-horizon prompt-specific cost, 50 cal/eval splits, bootstrap CI, integer
feasibility):

| checkpoint | best hierarchy | E_comp [95% CI] | {320}=uniform-full sanity |
|---|---|---|---|
| init | **{320}** (= uniform-full) | 1.01 [1.00, 1.03] | 1.01 |
| mid  | {64, 320} | 1.07 [1.06, 1.09] | **1.07** |

- **init: the best hierarchy IS {320}** — uniform-full; every multi-level subset ≤ 1.01.
- **mid: best {64,320}=1.07, but {320}-alone already reads 1.07** (it should be exactly 1.0;
  the 0.07 is cal/eval estimation noise → ~1.07 is this checkpoint's *noise floor*). Gain of
  the best multi-level over true uniform-full ≈ 0.
- No hierarchy's CI-lower exceeds 1.2; all means sit in 1.0–1.15 ("overhead will eat it").
- **Feasibility:** multi-level subsets give integer `n_min < 1` (mid {32,64,320}: 0.16), so
  many prompt×level cells get <1 rollout — not implementable as a fixed batch without
  cross-step scheduling, which erodes the ~0 gain further.

**Verdict on independent-level MLMC: No-Go — now a *clean* No-Go established by hierarchy
search, not the earlier factor-P artifact.** The optimal hierarchy is (statistically)
uniform-full itself. Nested-continuation MLMC (the 2.4–2.9 regime) remains a real un-modeled
estimator; costs here are token-only, so real wall-clock would only lower E_comp at these
~1.0 values.

## Truncation, on the correct batch-gradient basis
Putting truncation's bias on the batch basis `‖(1/P)Σ_j(μ_{j,H}−μ_{j,T})‖²` (not the mean
of per-prompt bias²) changes the picture: **batch bias² is only ~8–9% of per-prompt bias²**
(cross-prompt truncation biases largely cancel; bootstrap CI over prompts confirms this is
real, not finite-P noise). Result: best-truncation E_comp ≈ **7.3 (init) / 5.9 (mid)** on
the fidelity-to-full-horizon criterion.

**But this number must not be read as a training win.** It measures fidelity to the
*full-horizon* gradient, and the literature (ESR/Prune-OPD) argues the full-horizon teacher
signal may itself be a poor or harmful target. So a high fidelity-E_comp for truncation only
says "short horizons approximate the full-horizon batch gradient cheaply," not "short-horizon
training reaches better accuracy." Only real training (Gate T) settles that.

## Honest status (adopting the reviewer's table)

| direction | status |
|---|---|
| Prompt rollout allocation | likely weak No-Go — oracle ~4–10%, proxies negative (`RESULTS_GATEP.md`; doc numbers corrected) |
| Independent-level MLMC | **critical region E_comp≈0.84–1.0 — undecided, previous No-Go retracted** |
| Nested-continuation MLMC | not yet correctly modeled (needs level-covariance / nested sample counts; the `Σ V_ℓ/n_ℓ` formula does not apply) |
| Horizon truncation | high fidelity-E_comp but that is not a training criterion; existing POPD/TOPD/Prune-OPD territory; needs real training |
| Joint prompt × horizon | cannot be judged until MLMC + prompt are finalized |

## What actually remains
1. **Independent MLMC sits at ~1.0** — to move it off the fence would require either (a) a
   finer/optimized horizon grid where some level has genuinely high V/c, or (b) the
   correctly-derived **nested-continuation** estimator (share short prefixes, randomized
   continuation with importance weights, level covariance) — which is a real modeling task,
   not a re-analysis of these dumps.
2. **The only thing gradient analysis cannot decide is the one the literature says matters:
   horizon truncation as a training-objective change.** That is a Gate-T real-training
   question.

My corrected bottom line: I over-claimed a No-Go on MLMC due to a factor-P bug; the honest
answer is borderline. The direction is not dead, but on these dumps it is not a clear win
either. The decisive next step is real short-horizon training, not more oracle analysis.
