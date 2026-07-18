# GOC-OPD — Pre-Registered Go/No-Go Plan (corrected)

*Gradient-aware Optimal Coupling for On-Policy Distillation.*
Companion to `init.md`. This file keeps the original 4-gate skeleton (which is sound)
and layers on the corrections that change the *decisions*, not just the prose.

---

## 0. The one idea the original plan under-stated: gains MULTIPLY

Each gate measures a fraction of a *different* variance pool. The real quantity
that must beat the system overhead is their **product**:

```
Total achievable batch-gradient variance reduction
   ≈  C_within   ×   R_oracle,vOPD   ×   Recovery_proxy
      (Gate 0)       (Gate 1)           (Gate 2)
```

and the deployment constraint (Gate 3) is:

```
achievable overhead  h_max = R_total / (1 - R_total),   R_total = the product above
```

Worked mid-case using the plan's own pass lines (30% × 40% × 50%):

```
R_total ≈ 0.06   →   h_max ≈ 6.4%
```

A per-token Sinkhorn / sequential-OT generator **cannot** run inside a 6% overhead
budget (it breaks continuous batching, forces paired-rollout sync, adds a scorer
every step). So the honest prior is:

> The most likely *positive* outcome is the plan's **"Conditional Go"** —
> a cheap trajectory-level copula or gradient-aware antithetic sampler —
> **not** full token-level OT.

This isn't a reason to skip the sprint. It's the reason to run it in the cheap
order below, because the sprint is designed to discover this for ~2 GPU-days
instead of after building a Sinkhorn generator.

**Put the product formula and this worked example at the top of the final decision table.**

---

## 1. Corrections to the gates (these change decisions)

### Fix 1 — De-bias the Gate 1 oracle before applying the 30% threshold
The Hungarian assignment minimises cost over *already-realised* gradients, so on
finite N it **systematically over-states** the achievable reduction (in-sample
optimism). The plan's N ∈ {32,64,128} stability check is necessary but not
sufficient: the *threshold* must be applied to the **N→∞ extrapolated / cross-fit
de-biased** `R_oracle`, not the raw in-sample number. Report `R_oracle(N)` as a
curve and extrapolate; gate on the extrapolate.

### Fix 2 — Measure the oracle at the REAL B, not just B=2
B=2 is the maximally-favourable case for coupling. Production OPD typically runs
B=8–16 (GRPO-style groups), and the within-prompt pool shrinks as `1/(PB)`. Run
Gate 1 at both B=2 **and** your real B. `C_within` is already computed at the
target (P,B) — keep the oracle consistent with it.

### Fix 3 — Keep "within-prompt R" and "total R" separate everywhere
Gate 1's `V_IID / V_oracle` and `B_eff = 2/(1-R)` are **within-prompt** quantities.
Total reduction = `C_within × R`. Label every reported R with its pool so nobody
reads a within-prompt 40% as a batch-level 40%.

### Fix 4 — Split the reference error into bias² + variance
The exact-marginal (permutation) argument guarantees unbiasedness only for a
*fixed* assignment on a *fixed* empirical set. Any *online* coupling that decides
partners from partial prefixes can leak selection bias into the marginals.
So report `‖ĝ − g_ref‖²` (vs the 256-rollout anchor mean) **decomposed into
bias² and variance** — confirm you are cutting variance without buying bias.

### Fix 5 — Gate 3 must compare against the PRODUCTION estimator (baselines ON)
Turning off group baseline / reward whitening / advantage norm during Gates 0–2
is correct — it isolates covariance. But coupling and control-variates are
partially substitutable variance reducers. In deployment both run together, so
the compute-adjusted `E_time` in Gate 3 must use the full production estimator
(baselines ON) as the denominator. Otherwise you credit coupling for variance a
baseline would have removed for free.

### Fix 6 — Treat checkpoint as a first-class axis
Variance structure drifts across training: early checkpoints have diffuse
rollouts (large within-prompt variance → coupling helps), late checkpoints
concentrate (coupling helps less). Report `C_within` and `R_oracle` **per
checkpoint**. If the gain lives only early, the deployment story becomes
"enable coupling for the first K steps," which is a different (and cheaper) paper.

### Fix 7 — Demote QuasiMoTTo from a hard gate line
QuasiMoTTo has **no verifiable public source** (confirmed by proxy search; the
original `init.md` also could not verify it). Do not gate on "beats QuasiMoTTo."
Use a **defined** generic baseline — scrambled-Sobol / inverse-CDF antithetic —
as the primary "strong generic" comparator. Re-introduce QuasiMoTTo only if a
reproducible implementation appears, and label any stand-in explicitly as
*approximate QMC*.

---

## 2. Execution order (cheap-kill first)

| Step | What | Cost | Kills/greenlights |
|------|------|------|-------------------|
| **0** | **Gate 0 `C_within`** — instrument existing OPD loop, dump per-rollout LoRA grads on 64 prompts × checkpoints, law-of-total-variance split | ~½ GPU-day, no OT code | the whole direction |
| 1 | Gate 1 offline oracle (Hungarian on sketched grads) + sketch validation + N-extrapolation de-bias + real B + per-checkpoint | ~1–2 GPU-days | is there *any* exploitable gap above generic baselines |
| 2 | Gate 2A proxy recovery + Gate 2B conditional-branching / `F_token` | ~2–3 GPU-days | can the gap be recovered *online*; token-OT vs copula |
| 3 | Gate 3 cheapest online prototype (scalar-score antithetic, NOT Sinkhorn), baselines ON | ~2 GPU-days | does it pay for itself |

**Do Step 0 before writing any coupling/OT code.** (This repo: done — see §3.)

---

## 3. Gate 0 — as actually implemented here

Script: `gate0_variance_decomp.py`. Real OPD, not a proxy:

- **student** Qwen2.5-0.5B (base) + LoRA r=16 on all attn+MLP projections (d≈8.8M)
- **teacher** Qwen2.5-1.5B-Instruct, frozen, same tokenizer/vocab
- 64 GSM8K prompts, 32 on-policy rollouts each (temp=1, top-p=1, top-k off), ≤320 new tokens
- per-rollout OPD gradient = ∇θ [ mean_t reverse-KL( student(·|y<t) ‖ teacher(·|y<t) ) ]
- gradients projected d_full → 512 via **CountSketch** (trace-preserving in expectation;
  Gate 0 only needs trace quantities)
- **debiased** decomposition:
  `tr Var(ĝ) = (1/P) tr Var_x(μ_x) + (1/(PB)) E_x tr Σ_x`,
  between-prompt term debiased by subtracting `E trΣ / B_gen` from the empirical
  variance-of-means
- `C_within(B) = (E trΣ / B) / (Var_x(μ_x) + E trΣ / B)`
- hierarchical bootstrap over **prompts** (1000×) for 95% CI at B∈{2,8}
- reported per difficulty stratum (by per-prompt accuracy) to check whether the
  ceiling is concentrated in mid-difficulty prompts

Decision line (unchanged from `init.md`, applied to the CI-lower-bound):

| `C_within` | decision |
|---:|---|
| < 15% | **No-Go** — noise isn't within-prompt |
| 15–30% | only ultra-cheap antithetic/copula; no token OT |
| > 30% | proceed to Gate 1 |
| > 50% | strong signal |

**Results: see `RESULTS.md` (filled after the run).**

---

## 4. Final pre-registered decision table (product-aware)

**Full Go** (→ conditional OT + small-scale OPD training) requires ALL:
- `C_within ≥ 30%` (CI lower bound, at real B, debiased)
- `R_oracle,vOPD ≥ 30%` (de-biased, CI lower bound ≥ 20%)
- `R_oracle − R_best_generic ≥ 10 pts`
- `Recovery_proxy ≥ 40%`
- conditional-branching held-out reduction ≥ 15% at high-info positions
- `E_time ≥ 1.2` (baselines ON)
- **and** the product `C_within × R_oracle × Recovery` large enough that
  `h_max = R_total/(1−R_total)` exceeds the measured token-OT overhead

**Conditional Go** (→ cheap gradient-aware antithetic / trajectory copula only):
- oracle 15–30%, or proxy recovery 20–40%, or gain concentrated in few
  prompts / early tokens, and Sinkhorn overhead ≫ `h_max` but scalar-ordering is cheap

**No-Go** — any one:
- `C_within < 15–20%`
- `R_oracle,vOPD < 15%`
- oracle beats strong generic by < 5 pts
- oracle gap unstable in N
- conditional token oracle reduction < 10%
- held-out proxy recovery < 20%
- tolerable overhead `h_max` < measured system overhead
- gain exists only in raw OPD and vanishes after the vOPD control-variate

---

## 5. Four deliverable figures
1. Batch-variance decomposition: between- vs within-prompt (Gate 0). — *produced: `gate0_out/fig1_variance_decomp.png`*
2. CDF of prompt-level variance reduction: IID / generic / (QMC) / gradient-oracle.
3. Proxy-recovery vs oracle-gap scatter, one point per prompt×checkpoint.
4. Compute frontier: throughput loss (x) vs gradient-MSE reduction (y), with the
   break-even curve `T_method/T_IID = 1/(1−R)`.
