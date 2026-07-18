"""
Gate 1 AUDIT (CPU-only, reuses gate0_out/grads.npz).
Addresses the review (advice.md):
  A1. NO isotropic subtraction. Report RAW exact-marginal reduction only.
  A2. Report macro-average AND variance-weighted R (weighted = 1 - sumV_method/sumV_iid).
  A3. Repeated subsampling (50x) at N in {8,16,24,32}; prompt bootstrap CI.
  A4. Baselines correctly named:
        full-gradient oracle | rank-1 gradient oracle (top-PC, OFFLINE) |
        observable-generic (length; correctness) -- honestly limited by what gate0 stored.
  A5. CROSS-POOL Hungarian: split N -> two disjoint pools, match across.
        Kills the without-replacement / diagonal-forbidden small-N artifact.
  B.  B=8 MULTIWAY coordinate-descent exact-marginal coupling vs 4 independent
        pairwise-oracle pairs vs IID. Tests joint mixability beyond pairwise antithetic.
All R are WITHIN-PROMPT variance reduction of the B-sample gradient mean.
"""
import os, json, numpy as np
from scipy.optimize import linear_sum_assignment
rng = np.random.default_rng(0)
OUT="/jizhicfs/karonhe/opd_demo_test/gate1_out"; os.makedirs(OUT,exist_ok=True)
d=np.load("/jizhicfs/karonhe/opd_demo_test/gate0_out/grads.npz")
Z=d["Z"].astype(np.float64); correct=d["correct"].astype(float); length=d["length"].astype(float)
P,Bg,D=Z.shape; print(f"Z {Z.shape}")
INF=1e18

# ---------- pairwise cost & oracle ----------
def pair_cost(a,b=None):
    # cost of averaging one row of a with one row of b: ||(a_i+b_j)/2||^2
    if b is None: b=a
    na=(a*a).sum(1); nb=(b*b).sum(1); G=a@b.T
    return 0.25*(na[:,None]+nb[None,:]+2*G)

def crosspool_pairoracle_V(a):
    # split rows into two disjoint pools, Hungarian match across -> honest exact-marginal
    n=len(a); h=n//2
    idx=rng.permutation(n); A=a[idx[:h]]; Bp=a[idx[h:2*h]]
    C=pair_cost(A,Bp); r,c=linear_sum_assignment(C)
    return C[r,c].mean()             # mean ||pair-mean||^2  == V for B=2 coupled

def selfpool_pairoracle_V(a):
    C=pair_cost(a); np.fill_diagonal(C,INF); r,c=linear_sum_assignment(C)
    return C[np.arange(len(c)),c].mean()

def scalar_pair_V(a,score):
    n=len(a); order=np.argsort(score); perm=np.empty(n,int)
    for k in range(n): perm[order[k]]=order[n-1-k]
    C=pair_cost(a); return C[np.arange(n),perm].mean()

def V_iid_B(a,B):  # variance (tr) of an IID B-sample mean of centered grads
    return (a*a).sum(1).mean()/B

# ---------- B=8 multiway exact-marginal, coordinate descent ----------
def multiway_V(a,B,restarts=25,iters=6):
    n=len(a); best=INF
    for _ in range(restarts):
        perms=[np.arange(n)]+[rng.permutation(n) for _ in range(B-1)]
        for _ in range(iters):
            for b in range(1,B):
                others=np.zeros((n,a.shape[1]))
                for bb in range(B):
                    if bb!=b: others+=a[perms[bb]]
                # minimize sum_i || (others_i + a_{perm(i)}) ||^2  (drop /B^2 const)
                # cost_{i,j} = ||others_i + a_j||^2 = ||others_i||^2 + ||a_j||^2 + 2 others_i.a_j
                oa=others@a.T
                C=(others*others).sum(1)[:,None]+(a*a).sum(1)[None,:]+2*oa
                r,c=linear_sum_assignment(C); perms[b]=c
        S=np.zeros((n,a.shape[1]))
        for b in range(B): S+=a[perms[b]]
        V=((S/B)**2).sum(1).mean()
        best=min(best,V)
    return best

def fourpairs_V(a,B):
    # B=8 as 4 independent antithetic pairs (crosspool pairing), tuple mean of 8
    # build 4 pairings by repeatedly crosspool-matching disjoint halves
    n=len(a)
    # make B/2 pair-permutations, each a derangement pairing over all n via crosspool
    means=[]
    # simplest faithful proxy: form 4 crosspool matchings, concatenate pair-sums
    # Build one crosspool matching over all n (n even): gives n/2... need tuple of 8.
    # Instead: draw B rollouts as 4 antithetic pairs sampled from the pairwise-oracle joint.
    C=pair_cost(a); np.fill_diagonal(C,INF); r,c=linear_sum_assignment(C)  # i<->c[i]
    # tuple(i) = {i, c[i]} repeated across 4 independent pair-draws:
    # E over 4 iid antithetic pairs of ||mean_8||^2. Sample.
    vals=[]
    for _ in range(400):
        picks=rng.integers(0,n,B//2)
        g=np.zeros(a.shape[1])
        for p in picks: g+=a[p]+a[c[p]]
        vals.append(((g/B)**2).sum())
    return np.mean(vals)

# ---------------- run ----------------
def R(Vm,Vi): return 1-Vm/Vi
Ns=[8,16,24,32]; REP=50
res={"P":P,"Bg":Bg,"d":D,"note":"raw exact-marginal, no isotropic subtraction"}
for N in Ns:
    # accumulate per-prompt V's (mean over REP subsamples) for weighted R
    acc={k:np.zeros(P) for k in ["Vi","V_cross","V_self","V_pc","V_len","V_corr"]}
    for pi in range(P):
        z=Z[pi]
        tmp={k:[] for k in acc}
        for _ in range(REP):
            idx=rng.choice(Bg,N,replace=False); a=z[idx]; a=a-a.mean(0)
            tmp["Vi"].append(V_iid_B(a,2))
            tmp["V_cross"].append(crosspool_pairoracle_V(a))
            tmp["V_self"].append(selfpool_pairoracle_V(a))
            U,S,Vt=np.linalg.svd(a,full_matrices=False)
            tmp["V_pc"].append(scalar_pair_V(a,a@Vt[0]))
            tmp["V_len"].append(scalar_pair_V(a,length[pi][idx]))
            tmp["V_corr"].append(scalar_pair_V(a,correct[pi][idx]+rng.standard_normal(N)*1e-6))
        for k in acc: acc[k][pi]=np.mean(tmp[k])
    # macro R (per-prompt then average) and variance-weighted R
    def macro(Vk): return float(np.mean(1-acc[Vk]/acc["Vi"]))
    def weighted(Vk): return float(1-acc[Vk].sum()/acc["Vi"].sum())
    # prompt bootstrap CI on weighted cross-pool oracle
    bs=[]
    for _ in range(2000):
        s=rng.integers(0,P,P); bs.append(1-acc["V_cross"][s].sum()/acc["Vi"][s].sum())
    row={
      "full_oracle_crosspool":{"macro":macro("V_cross"),"weighted":weighted("V_cross"),
          "weighted_CI":[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]},
      "full_oracle_selfpool":{"macro":macro("V_self"),"weighted":weighted("V_self")},
      "rank1_gradoracle_topPC":{"macro":macro("V_pc"),"weighted":weighted("V_pc")},
      "observable_length":{"macro":macro("V_len"),"weighted":weighted("V_len")},
      "observable_correct":{"macro":macro("V_corr"),"weighted":weighted("V_corr")},
    }
    res[f"N={N}"]=row
    print(f"\n=== N={N} (B=2, RAW) ===")
    print(f"  full oracle CROSSPOOL  macro={row['full_oracle_crosspool']['macro']:.3f} weighted={row['full_oracle_crosspool']['weighted']:.3f} CI{row['full_oracle_crosspool']['weighted_CI']}")
    print(f"  full oracle selfpool   macro={row['full_oracle_selfpool']['macro']:.3f} weighted={row['full_oracle_selfpool']['weighted']:.3f}  (artifact-inflated)")
    print(f"  rank-1 grad oracle(PC) macro={row['rank1_gradoracle_topPC']['macro']:.3f} weighted={row['rank1_gradoracle_topPC']['weighted']:.3f}  [OFFLINE, not free]")
    print(f"  observable length      macro={row['observable_length']['macro']:.3f} weighted={row['observable_length']['weighted']:.3f}")
    print(f"  observable correctness macro={row['observable_correct']['macro']:.3f} weighted={row['observable_correct']['weighted']:.3f}")

# ---------- B=8 multiway (N-scaling + nulls to test finite-sample balancing) ----------
print("\n=== B=8 multiway feasibility + honesty controls ===")

def multiway_R_at_N(Nsub, use="real"):
    """weighted R for B=8 multiway at subsample size Nsub. use in {real,iso,covmatch}."""
    Vi=np.zeros(P); Vm=np.zeros(P)
    for pi in range(P):
        idx=rng.choice(Bg,Nsub,replace=False); a=Z[pi][idx]; a=a-a.mean(0)
        if use=="iso":
            tr=(a*a).sum(1).mean(); a=rng.standard_normal((Nsub,D))*np.sqrt(tr/D); a=a-a.mean(0)
        elif use=="covmatch":
            U,S,Vt=np.linalg.svd(a,full_matrices=False)
            coef=rng.standard_normal((Nsub,len(S)))*(S/np.sqrt(max(Nsub-1,1)))[None,:]
            a=coef@Vt; a=a-a.mean(0)
        Vi[pi]=V_iid_B(a,8); Vm[pi]=multiway_V(a,8,restarts=15,iters=6)
    return float(1-Vm.sum()/Vi.sum())

mw_scale={}
for Nsub in [12,16,24,32]:
    mw_scale[Nsub]=multiway_R_at_N(Nsub,"real")
    print(f"  N={Nsub}: multiway weighted_R(real)={mw_scale[Nsub]:.3f}")
# N->inf linear-in-1/N extrapolation
Nk=np.array(sorted(mw_scale)); yk=np.array([mw_scale[n] for n in Nk])
A=np.vstack([1/Nk,np.ones_like(1/Nk)]).T; slope,inter=np.linalg.lstsq(A,yk,rcond=None)[0]
iso32=multiway_R_at_N(32,"iso"); cov32=multiway_R_at_N(32,"covmatch")
print(f"  multiway real  N->inf extrapolation = {inter:.3f}")
print(f"  multiway NULL isotropic  (N=32,B=8) = {iso32:.3f}  <- pure-noise balancing floor")
print(f"  multiway NULL covmatched (N=32,B=8) = {cov32:.3f}  <- Gaussian w/ real cov (symmetric=maximally couplable)")

# original single-N=32 numbers (self-pool multiway vs 4 pairs)
Vi8=np.zeros(P); Vmw=np.zeros(P); Vfp=np.zeros(P)
for pi in range(P):
    a=Z[pi]-Z[pi].mean(0); Vi8[pi]=V_iid_B(a,8); Vmw[pi]=multiway_V(a,8); Vfp[pi]=fourpairs_V(a,8)
def wR(Vm): return float(1-Vm.sum()/Vi8.sum())
bs=[]
for _ in range(2000):
    s=rng.integers(0,P,P); bs.append(1-Vmw[s].sum()/Vi8[s].sum())
res["B8_multiway"]={
    "multiway_weighted_R_N32":wR(Vmw),"multiway_macro_R_N32":float(np.mean(1-Vmw/Vi8)),
    "multiway_weighted_CI_N32":[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],
    "fourpairs_weighted_R_N32":wR(Vfp),
    "multiway_R_vs_N":mw_scale,"multiway_R_Ninf_extrap":float(inter),
    "multiway_null_isotropic_N32":iso32,"multiway_null_covmatch_N32":cov32}
print(f"\n  B=8 multiway N32 weighted_R={wR(Vmw):.3f}  4-pairs={wR(Vfp):.3f}  gain={wR(Vmw)-wR(Vfp):.3f}")

json.dump(res,open(os.path.join(OUT,"gate1_audit.json"),"w"),indent=2)
print(f"\nsaved {OUT}/gate1_audit.json")
