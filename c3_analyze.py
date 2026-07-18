"""
C3 — Gate C analysis at N=128, cross-pool, per estimator, per checkpoint.

Composes 3 estimators offline from C2 dumps (linearity of sketch):
  E1 local-KL     : Zkl
  E2 vanilla OPD  : Zkl + Cval          * Zsf
  E3 vOPD residual: Zkl + (Cval-b_LOO)  * Zsf    (RLOO control variate)

For each (checkpoint, estimator):
  - CROSS-POOL pairwise oracle: split 128 rollouts into two disjoint 64-pools,
    Hungarian match across pools (no self-pairing, no diagonal-forbidden artifact),
    20 random splits, prompt bootstrap CI. Weighted R primary.
  - observable-generic baselines (length / entropy / |logprob| / kl_tot) scored with
    the TRUE gradient cost of that estimator.
  - B=8 multiway coordinate-descent + isotropic null (finite-sample balancing floor).
R = within-prompt variance reduction of the B-sample gradient MEAN, weighted =
  1 - sum_p V_method,p / sum_p V_iid,p.
"""
import os, json, glob, numpy as np
from scipy.optimize import linear_sum_assignment
rng=np.random.default_rng(0)
OUT="/jizhicfs/karonhe/opd_demo_test/gateC_out"
INF=1e18

def load(tag):
    fs=sorted(glob.glob(os.path.join(OUT,f"grad_{tag}_p*.npz")), key=lambda s:int(s.split("_p")[-1].split(".")[0]))
    return fs

def estimator(d, which):
    Zkl=d["Zkl"].astype(np.float64); Zsf=d["Zsf"].astype(np.float64); C=d["Cval"].astype(np.float64)
    m=(C!=0)&(np.abs(Zkl).sum(1)>0)
    Zkl,Zsf,C=Zkl[m],Zsf[m],C[m]; n=len(C)
    if n<8: return None,None,m
    if which=="E1": E=Zkl
    elif which=="E2": E=Zkl + C[:,None]*Zsf
    elif which=="E3":
        bloo=(C.sum()-C)/(n-1); E=Zkl + (C-bloo)[:,None]*Zsf
    aux=dict(length=d["length"][m],entropy=d["entropy"][m],logprob=np.abs(d["logprob"][m]),kl=d["kl_tot"][m])
    return E, aux, m

def pair_cost(a,b):
    na=(a*a).sum(1); nb=(b*b).sum(1); return 0.25*(na[:,None]+nb[None,:]+2*(a@b.T))
def crosspool_V(a):
    n=len(a); h=n//2; idx=rng.permutation(n); A=a[idx[:h]]; B=a[idx[h:2*h]]
    C=pair_cost(A,B); r,c=linear_sum_assignment(C); return C[r,c].mean()
def scalar_V(a,score):
    n=len(a); o=np.argsort(score); perm=np.empty(n,int)
    for k in range(n): perm[o[k]]=o[n-1-k]
    C=pair_cost(a,a); return C[np.arange(n),perm].mean()
def Viid(a,B): return (a*a).sum(1).mean()/B
def multiway_V(a,B,restarts=15,iters=6):
    n=len(a); best=INF
    for _ in range(restarts):
        perms=[np.arange(n)]+[rng.permutation(n) for _ in range(B-1)]
        for _ in range(iters):
            for b in range(1,B):
                others=np.zeros((n,a.shape[1]))
                for bb in range(B):
                    if bb!=b: others+=a[perms[bb]]
                C=(others*others).sum(1)[:,None]+(a*a).sum(1)[None,:]+2*(others@a.T)
                _,c=linear_sum_assignment(C); perms[b]=c
        Ssum=np.zeros((n,a.shape[1]))
        for b in range(B): Ssum+=a[perms[b]]
        best=min(best,((Ssum/B)**2).sum(1).mean())
    return best

def analyze(tag, which, NSPLITS=20):
    fs=load(tag); per=[]
    for f in fs:
        d=np.load(f); E,aux,_=estimator(d,which)
        if E is None: continue
        E=E-E.mean(0)
        vi=Viid(E,2)
        # cross-pool oracle: average over splits
        vc=np.mean([crosspool_V(E) for _ in range(NSPLITS)])
        vlen=scalar_V(E,aux["length"]); vent=scalar_V(E,aux["entropy"])
        vlp=scalar_V(E,aux["logprob"]); vkl=scalar_V(E,aux["kl"])
        # multiway B=8 + isotropic null
        vi8=Viid(E,8); vmw=multiway_V(E,8)
        tr=(E*E).sum(1).mean(); gn=rng.standard_normal(E.shape)*np.sqrt(tr/E.shape[1]); gn=gn-gn.mean(0)
        vnull=multiway_V(gn,8); vi8n=Viid(gn,8)
        per.append(dict(vi=vi,vc=vc,vlen=vlen,vent=vent,vlp=vlp,vkl=vkl,
                        vi8=vi8,vmw=vmw,vnull=vnull,vi8n=vi8n))
    def w(num,den):
        s1=sum(p[num] for p in per); s0=sum(p[den] for p in per); return float(1-s1/s0)
    def macro(num,den): return float(np.mean([1-p[num]/p[den] for p in per]))
    # bootstrap weighted cross-pool
    arr_vc=np.array([p["vc"] for p in per]); arr_vi=np.array([p["vi"] for p in per])
    bs=[1-arr_vc[s].sum()/arr_vi[s].sum() for s in (rng.integers(0,len(per),len(per)) for _ in range(2000))]
    best_obs=max(w("vlen","vi"),w("vent","vi"),w("vlp","vi"),w("vkl","vi"))
    return dict(
        n_prompts=len(per),
        oracle_crosspool_weighted=w("vc","vi"), oracle_crosspool_macro=macro("vc","vi"),
        oracle_crosspool_CI=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],
        obs_length=w("vlen","vi"), obs_entropy=w("vent","vi"), obs_logprob=w("vlp","vi"), obs_kl=w("vkl","vi"),
        best_observable=best_obs, incremental_oracle_vs_obs=w("vc","vi")-best_obs,
        B8_multiway_weighted=w("vmw","vi8"), B8_multiway_null_isotropic=w("vnull","vi8n"),
        B8_multiway_over_null=w("vmw","vi8")-w("vnull","vi8n"))

results={}
for tag in ["init","mid"]:
    if not load(tag): print(f"skip {tag} (no data)"); continue
    for which in ["E1","E2","E3"]:
        r=analyze(tag,which); results[f"{tag}_{which}"]=r
        print(f"\n=== {tag} / {which} ({'local-KL' if which=='E1' else 'vanilla OPD' if which=='E2' else 'vOPD residual'}) n={r['n_prompts']} ===")
        print(f"  oracle crosspool weighted R = {r['oracle_crosspool_weighted']:.3f}  CI{r['oracle_crosspool_CI']}  (macro {r['oracle_crosspool_macro']:.3f})")
        print(f"  best observable-generic R   = {r['best_observable']:.3f}  (len {r['obs_length']:.3f} ent {r['obs_entropy']:.3f} logp {r['obs_logprob']:.3f} kl {r['obs_kl']:.3f})")
        print(f"  incremental oracle - obs    = {r['incremental_oracle_vs_obs']:.3f}")
        print(f"  B=8 multiway R={r['B8_multiway_weighted']:.3f}  isotropic-null={r['B8_multiway_null_isotropic']:.3f}  real-over-null={r['B8_multiway_over_null']:.3f}")

json.dump(results,open(os.path.join(OUT,"gateC_results.json"),"w"),indent=2)
print(f"\nsaved {OUT}/gateC_results.json")
