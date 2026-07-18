# Gate 1 Results — Trajectory Oracle Coupling Gap (DECISIVE)

**Run:** 2026-07-18. `gate1_oracle_coupling.py` (offline, reuses `gate0_out/grads.npz`)
+ `gate1_sketch_fidelity.py` (full-gradient control on GPU).
All R are **within-prompt** variance reduction for B=2 exact-marginal coupling.

## Headline numbers (N→∞ extrapolated, 1/N linear fit)

| method (within-prompt R, B=2) | N=8 | N=16 | N=32 | N→∞ |
|---|---:|---:|---:|---:|
| **gradient oracle** (Hungarian, full geometry) | 0.265 | 0.200 | 0.161 | **0.128** |
| **top-PC scalar antithetic** (rank-1, ~free) | 0.231 | 0.157 | 0.121 | **0.084** |
| grad-norm antithetic | 0.165 | 0.102 | 0.073 | 0.042 |
| length antithetic (non-grad generic) | 0.161 | 0.090 | 0.057 | — |
| random permutation | ~0 | ~0 | ~0 | ~0 |
| isotropic-null oracle (finite-sample floor) | 0.200 | 0.138 | 0.118 | — |
| **incremental: oracle − top-PC** | 0.029 | 0.040 | 0.039 | **0.044** |

Effective dimension of the within-prompt gradient covariance (participation ratio):
**median ≈ 3–4.** The couplable geometry is essentially low-rank.

## Three findings that make this decisive

1. **The gradient-aware oracle beats a nearly-free rank-1 scalar antithetic by only ~4
   points** (within-prompt), and this incremental is stable across N=8/16/32. Because
   both methods absorb the same finite-sample optimism at equal N, the incremental is
   the finite-sample-*fair* quantity — and it sits **below the 5-point bar** that
   `init.md` pre-registered as the No-Go line ("gradient-aware info has no unique value").

2. **The geometry is low-rank (eff-dim ~3–4).** A single principal component captures
   most of the couplable variance, so the high-dimensional optimal-transport machinery
   has almost nothing extra to exploit over cheap scalar ordering. This is a mechanistic
   reason, not just a number.

3. **The covariance-matched Gaussian null reduces by ~0.67 — far MORE than the real
   oracle's 0.16.** Interpretation: a Gaussian is symmetric, so antithetic coupling
   (x ↔ −x) can nearly zero its variance. Real OPD gradients with the *same* covariance
   achieve only a quarter of that ⇒ **they lack the antithetic symmetry coupling needs.**
   The structure OT would exploit largely isn't there.

## Sketch fidelity — the one threat, ruled out
`gate1_sketch_fidelity.py` dumped **full** LoRA gradients (8 prompts × 32 rollouts) and
compared full-gradient oracle to sketched:

- Spearman(pairwise inner products, full vs d=512) = **0.96** (bar: ≥0.9). d=256: 0.93.
- Full-gradient oracle R = 0.141 vs sketched d=512 = 0.157 → **dR = −0.016**: the sketch
  slightly *over*-states the oracle. So the modest oracle gap is **not** a sketching
  artifact — the true gap is, if anything, marginally smaller. Conclusion holds.

## Verdict

**No-Go on the full sequential / token-level OT direction.**
The exact-marginal *gradient* oracle — the theoretical ceiling of any gradient-aware
coupling — beats a trivially cheap rank-1 scalar antithetic by only ~4 within-prompt
points, on a low-rank (~3-4 dim) geometry that lacks the symmetry OT exploits. There is
no unique, high-dimensional coupling signal worth an OT solver, a paired-generation
scheduler, or per-token Sinkhorn.

**At most a weak "Conditional Go" for an almost-free scalar antithetic sampler:**
top-PC / scalar-score ordering gives ~8% within-prompt reduction. Folding in Gate 0
(product rule) at B=8: total batch-gradient reduction ≈ `C_within(0.81) × 0.084 ≈ 7%`
→ tolerable overhead `h_max ≈ 7%`. Only viable if the method is essentially free
(reordering the sampling stream, no extra generation/scoring). Even then the payoff is
small and **shrinks as the student distills** (Gate 0's C_within falls from 0.94→0.67
as rollouts sharpen; a mid-training checkpoint will be worse).

## Honest caveats
- One task (GSM8K), one student (undistilled 0.5B), one teacher, B modeled analytically
  from B_gen=32. The *undistilled* checkpoint is the **most favorable** case for coupling
  (max rollout diversity); real training is worse, not better.
- N→∞ extrapolation is linear-in-1/N and imperfect (the isotropic-null intercept doesn't
  fully reach 0, indicating residual curvature) — but the **incremental-over-generic**
  metric, which drives the decision, is robust to this because it's differenced at equal N.
- This tests the *oracle* (offline, true gradients). Any *online* method (Gate 2) can only
  do worse. Since the oracle itself already fails the incremental bar, running Gate 2/3
  for the OT direction is not warranted.

## Recommendation
Stop the sequential-OT / token-coupling line. If pursuing anything, it's the near-free
scalar antithetic sampler — but validate it delivers real training speedup at a distilled
checkpoint before investing, since the ceiling is ~7% and falling. Gate 2/3 for OT: skip.
