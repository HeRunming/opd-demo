"""
Gate 1 — Trajectory-level exact-marginal oracle coupling gap.

Reuses gate0_out/grads.npz (P prompts x B_gen sketched OPD gradients, d).
No GPU needed.

For B=2 coupling, draw pair (i, sigma(i)) with i uniform and sigma a permutation
(=> both marginals uniform => exact-marginal, unbiased). With centered grads
a_i = z_i - zbar, the 2-average MSE is
    C_ij = || (a_i + a_j)/2 ||^2 = (1/4)(||a_i||^2 + ||a_j||^2 + 2 a_i . a_j).
  V_IID    = mean over i,j = (1/2) mean||a||^2      (variance of a 2-sample mean)
  V_oracle = min over permutations sigma (diagonal forbidden) of (1/N) sum_i C_{i,sigma(i)}
The oracle just pairs maximally anti-correlated gradients.

Baselines (ALL scored with the TRUE gradient cost C_ij):
  IID (analytic) | random perm (x200) | scalar antithetic on top-PC | on grad-norm
  | on rollout length (a non-gradient generic signal)
Debias:
  - isotropic null: rerun oracle on Gaussian noise with matched per-prompt trace
    => R_null = spurious reduction findable in pure noise. R_debiased = R_oracle - R_null.
  - N-extrapolation: R_oracle at N in {8,16,32}.
Decision metric: R_oracle (within-prompt), and INCREMENTAL over best cheap generic.
"""
import os, json, math
import numpy as np
from scipy.optimize import linear_sum_assignment

OUT = "/jizhicfs/karonhe/opd_demo_test/gate1_out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

d = np.load("/jizhicfs/karonhe/opd_demo_test/gate0_out/grads.npz")
Z = d["Z"].astype(np.float64)          # (P, Bg, d)
correct = d["correct"]; length = d["length"]
P, Bg, D = Z.shape
print(f"loaded Z {Z.shape}")

INF = 1e18

def cost_matrix(a):
    # C_ij = || (a_i+a_j)/2 ||^2 ; a: (N,d) centered
    nrm = (a*a).sum(1)                 # (N,)
    G = a @ a.T                        # (N,N) inner products
    C = 0.25*(nrm[:,None] + nrm[None,:] + 2*G)
    return C

def V_from_perm(C, perm):
    return C[np.arange(len(perm)), perm].mean()

def oracle_perm(C):
    Cf = C.copy(); np.fill_diagonal(Cf, INF)   # forbid self-pair
    r, c = linear_sum_assignment(Cf)
    return c  # perm: i -> c[i]

def scalar_antithetic_perm(score):
    # sort by score, pair k-th smallest with k-th largest
    order = np.argsort(score)
    N = len(score); perm = np.empty(N, dtype=int)
    for k in range(N):
        perm[order[k]] = order[N-1-k]
    return perm

def eff_dim(a):
    # participation ratio of within-prompt covariance
    C = np.cov(a.T)                    # (d,d) -- d small (512) ok
    ev = np.linalg.eigvalsh(C); ev = ev[ev>0]
    return (ev.sum()**2)/(ev*ev).sum() if len(ev) else 0.0

def analyze_prompt(z, Neff):
    idx = rng.choice(z.shape[0], Neff, replace=False)
    a = z[idx]; a = a - a.mean(0)
    C = cost_matrix(a)
    V_iid = 0.5*(a*a).sum(1).mean()
    if V_iid <= 0: return None
    # oracle
    V_or = V_from_perm(C, oracle_perm(C))
    # random perms
    Vr=[]
    for _ in range(200):
        p = rng.permutation(Neff)
        # ensure derangement-ish: if fixed points, cost includes C_ii (worst) -> fine, it's random
        Vr.append(V_from_perm(C,p))
    V_rand = np.mean(Vr)
    # scalar antithetic: top-PC
    a_c = a
    U,S,Vt = np.linalg.svd(a_c, full_matrices=False)
    pc = a_c @ Vt[0]
    V_pc = V_from_perm(C, scalar_antithetic_perm(pc))
    # grad-norm antithetic
    V_gn = V_from_perm(C, scalar_antithetic_perm((a*a).sum(1)))
    # isotropic null: same trace
    tr = (a*a).sum(1).mean()           # E||a||^2
    g = rng.standard_normal((Neff, D)) * math.sqrt(tr/D)
    g = g - g.mean(0)
    Cg = cost_matrix(g)
    Vg_iid = 0.5*(g*g).sum(1).mean()
    V_null = V_from_perm(Cg, oracle_perm(Cg))
    # anisotropic null: Gaussian matched to the ACTUAL within-prompt covariance
    # (same eigen-spectrum). Low eff-dim => finite-sample optimism is larger,
    # so this is the fair spurious floor. Sample via SVD directions of a.
    Uc,Sc,Vtc = np.linalg.svd(a, full_matrices=False)
    # per-direction std = Sc/sqrt(N-1); draw fresh gaussian coeffs
    coef = rng.standard_normal((Neff, len(Sc))) * (Sc/math.sqrt(max(Neff-1,1)))[None,:]
    ga = coef @ Vtc
    ga = ga - ga.mean(0)
    Cga = cost_matrix(ga); Vga_iid = 0.5*(ga*ga).sum(1).mean()
    V_null_aniso = V_from_perm(Cga, oracle_perm(Cga))
    R = lambda V: 1 - V/V_iid
    return dict(V_iid=V_iid, R_oracle=R(V_or), R_rand=R(V_rand),
                R_pc=R(V_pc), R_gn=R(V_gn),
                R_null=1 - V_null/Vg_iid,
                R_null_aniso=1 - V_null_aniso/Vga_iid if Vga_iid>0 else 0.0,
                peff=eff_dim(a))

# length antithetic uses stored length (generic non-gradient signal), full N
def length_antithetic_R(pi, Neff):
    z = Z[pi]; L = length[pi]
    idx = rng.choice(Bg, Neff, replace=False)
    a = z[idx]; a=a-a.mean(0); C=cost_matrix(a)
    V_iid = 0.5*(a*a).sum(1).mean()
    if V_iid<=0: return np.nan
    return 1 - V_from_perm(C, scalar_antithetic_perm(L[idx]))/V_iid

# ---- main sweep over N ----
results = {"P":P,"Bg":Bg,"d":D}
for Neff in [8,16,32]:
    rows=[analyze_prompt(Z[pi], Neff) for pi in range(P)]
    rows=[r for r in rows if r]
    Rlen=np.array([length_antithetic_R(pi,Neff) for pi in range(P)])
    agg={}
    for k in ["R_oracle","R_rand","R_pc","R_gn","R_null","R_null_aniso","peff"]:
        v=np.array([r[k] for r in rows])
        agg[k]=dict(mean=float(v.mean()), median=float(np.median(v)))
    agg["R_length"]=dict(mean=float(np.nanmean(Rlen)))
    # PRIMARY debias = N-extrapolation (done after the loop). Here also keep the
    # isotropic-null floor (spherical finite-sample optimism). The anisotropic
    # (covariance-matched Gaussian) is a REFERENCE, not a subtraction: Gaussians
    # are symmetric => maximally couplable; real grads achieving far less means
    # they lack the antithetic symmetry coupling exploits.
    Ror=np.array([r["R_oracle"] for r in rows]); Rnull=np.array([r["R_null"] for r in rows])
    Rdeb=Ror-Rnull
    agg["R_oracle_debiased"]=dict(mean=float(Rdeb.mean()), median=float(np.median(Rdeb)),
                                  frac_pos=float((Rdeb>0).mean()))
    # incremental over best cheap generic (pc / gn / length), on debiased-consistent basis
    Rpc=np.array([r["R_pc"] for r in rows]); Rgn=np.array([r["R_gn"] for r in rows])
    best_generic=np.maximum(Rpc,Rgn)
    agg["incremental_oracle_vs_bestgeneric"]=dict(
        mean=float((Ror-best_generic).mean()), median=float(np.median(Ror-best_generic)),
        frac_oracle_wins=float((Ror>best_generic+1e-9).mean()))
    # bootstrap CI on debiased oracle
    bs=[]
    for _ in range(2000):
        s=rng.integers(0,len(Rdeb),len(Rdeb)); bs.append(Rdeb[s].mean())
    agg["R_oracle_debiased"]["ci"]=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
    # B_eff from debiased within-prompt R at this N
    r=max(Rdeb.mean(),0); agg["B_eff_at_B2"]=float(2/(1-r)) if r<1 else float("inf")
    results[f"N={Neff}"]=agg
    print(f"\n=== N={Neff} ===")
    print(f"  R_oracle(raw)     mean={agg['R_oracle']['mean']:.3f}")
    print(f"  R_null isotropic={agg['R_null']['mean']:.3f}  anisotropic(cov-matched)={agg['R_null_aniso']['mean']:.3f}  <- fair spurious floor")
    print(f"  R_oracle_debiased mean={Rdeb.mean():.3f} CI{agg['R_oracle_debiased']['ci']} frac_pos={agg['R_oracle_debiased']['frac_pos']:.2f}")
    print(f"  R_topPC={agg['R_pc']['mean']:.3f}  R_gradnorm={agg['R_gn']['mean']:.3f}  R_length={agg['R_length']['mean']:.3f}  R_random={agg['R_rand']['mean']:.3f}")
    print(f"  incremental oracle vs best-generic mean={agg['incremental_oracle_vs_bestgeneric']['mean']:.3f} (oracle wins {agg['incremental_oracle_vs_bestgeneric']['frac_oracle_wins']*100:.0f}%)")
    print(f"  eff_dim(within-prompt cov) median={agg['peff']['median']:.1f}   B_eff@B2={agg['B_eff_at_B2']:.2f}")

json.dump(results, open(os.path.join(OUT,"gate1_results.json"),"w"), indent=2)

# ---- N-extrapolation: raw R_oracle and R_topPC vs 1/N -> intercept (N->inf) ----
Ns=np.array([8,16,32])
def extrap(key):
    y=np.array([results[f"N={n}"][key]["mean"] for n in Ns])
    # linear fit vs 1/N; intercept = population value
    A=np.vstack([1/Ns, np.ones_like(1/Ns)]).T
    slope,inter=np.linalg.lstsq(A,y,rcond=None)[0]
    return float(inter), y
inter_or, y_or = extrap("R_oracle")
inter_pc, y_pc = extrap("R_pc")
inter_gn, y_gn = extrap("R_gn")
inter_iso, y_iso = extrap("R_null")
results["N_extrapolation"]={
  "R_oracle_Ninf": inter_or, "R_topPC_Ninf": inter_pc, "R_gradnorm_Ninf": inter_gn,
  "R_isotropicnull_Ninf": inter_iso,
  "incremental_oracle_vs_topPC_Ninf": inter_or-inter_pc}
print(f"\n=== N->inf extrapolation (1/N linear fit) ===")
print(f"  R_oracle  {y_or.round(3)} -> {inter_or:.3f}")
print(f"  R_topPC   {y_pc.round(3)} -> {inter_pc:.3f}")
print(f"  R_gradnrm {y_gn.round(3)} -> {inter_gn:.3f}")
print(f"  isotropic null {y_iso.round(3)} -> {inter_iso:.3f}  (finite-sample floor -> ~0 at N->inf, as expected)")
print(f"  ==> population incremental oracle vs top-PC = {inter_or-inter_pc:.3f}")
json.dump(results, open(os.path.join(OUT,"gate1_results.json"),"w"), indent=2)
print(f"saved {OUT}/gate1_results.json")

# figure: CDF of prompt-level R for oracle/topPC/random/null at N=32
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Neff=32
    rows=[analyze_prompt(Z[pi],Neff) for pi in range(P)]; rows=[r for r in rows if r]
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    for k,lab,c in [("R_oracle","gradient oracle","#C44E52"),("R_pc","top-PC antithetic","#4C72B0"),
                    ("R_null","isotropic null (spurious)","#999999"),("R_rand","random perm","#55A868")]:
        v=np.sort([r[k] for r in rows])
        ax[0].plot(v, np.linspace(0,1,len(v)), label=lab, color=c)
    ax[0].axvline(0,ls=":",c="k"); ax[0].set_xlabel("within-prompt variance reduction R"); ax[0].set_ylabel("CDF over prompts")
    ax[0].set_title(f"Gate 1: prompt-level R (B=2, N={Neff})"); ax[0].legend(fontsize=8)
    # oracle debiased vs top-PC scatter
    Ror=np.array([r["R_oracle"]-r["R_null"] for r in rows]); Rpc=np.array([r["R_pc"] for r in rows])
    ax[1].scatter(Rpc,Ror,s=18,alpha=.6); lim=[min(Rpc.min(),Ror.min()),max(Rpc.max(),Ror.max())]
    ax[1].plot(lim,lim,"k--",lw=1); ax[1].set_xlabel("cheap top-PC antithetic R"); ax[1].set_ylabel("debiased oracle R")
    ax[1].set_title("Does full-geometry oracle beat rank-1 scalar?")
    plt.tight_layout(); plt.savefig(os.path.join(OUT,"fig2_gate1.png"),dpi=130); print("saved fig2")
except Exception as e:
    print("fig skip:",e)
