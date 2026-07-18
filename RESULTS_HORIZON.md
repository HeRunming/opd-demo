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

| checkpoint | MLMC E_comp (full-horizon cost, **correct**) | MLMC E_comp (incremental cost, optimistic bound) | tail frac (H≥256) of increment-var |
|---|---:|---:|---:|
| init | **0.84** | 2.40 | 0.82 |
| mid  | **1.00** | 2.87 | 0.96 |

**Independent-level MLMC is in the critical region ~1.0** — it does not beat uniform-full
at the correct cost accounting, but it is not 10× worse either. The truth sits between the
two cost models (optimistic incremental 2.4–2.9 vs correct full 0.84–1.0), exactly as the
reviewer predicted. **Verdict: MLMC is neutral/borderline, not a Go and not a clean No-Go.**

Note the tail domination survives the exclusive-RTG fix at mid (0.96) but drops at init
(0.82 vs 0.81 before — little change; the inclusive self-term was a smaller effect than
feared). So the mid-checkpoint tail-variance concentration is a real property, not purely
an RTG-noise artifact.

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
