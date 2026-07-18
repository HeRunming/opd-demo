"""
Analyze estimator audit: pairwise cross-pool oracle per estimator, per checkpoint.
Estimators composed offline (sketch linearity):
  E_local      = loc
  E_fullreturn = loc + Cval * unit         (the old bad E2)
  E_RTG        = loc + rtg                  (causal return-to-go PG -- correct)
  E_value      = loc + val                  (RTG + cross-fit prefix value baseline)
Metrics: weighted within-prompt R (B=2) via cross-pool Hungarian (10 splits),
per-estimator between/within decomposition (so product w/ Gate0 is consistent),
observable-length baseline. Prompt bootstrap CI.
"""
import os, json, glob, numpy as np
from scipy.optimize import linear_sum_assignment
rng=np.random.default_rng(0); OUT="/jizhicfs/karonhe/opd_demo_test/gateE_out"

def compose(d, which):
    loc=d["loc"].astype(np.float64); unit=d["unit"].astype(np.float64)
    rtg=d["rtg"].astype(np.float64); val=d["val"].astype(np.float64); C=d["Cval"].astype(np.float64)
    m=(np.abs(loc).sum(1)>0)
    if which=="local": E=loc
    elif which=="fullreturn": E=loc+C[:,None]*unit
    elif which=="rtg": E=loc+rtg
    elif which=="value": E=loc+val
    return E[m], d["length"][m]

def pair_cost(a,b):
    na=(a*a).sum(1); nb=(b*b).sum(1); return 0.25*(na[:,None]+nb[None,:]+2*(a@b.T))
def crosspool_V(a):
    n=len(a); h=n//2; idx=rng.permutation(n); A=a[idx[:h]]; B=a[idx[h:2*h]]
    C=pair_cost(A,B); r,c=linear_sum_assignment(C); return C[r,c].mean()
def scalar_V(a,score):
    n=len(a); o=np.argsort(score); perm=np.empty(n,int)
    for k in range(n): perm[o[k]]=o[n-1-k]
    return pair_cost(a,a)[np.arange(n),perm].mean()
def Viid(a): return (a*a).sum(1).mean()/2

def analyze(tag,which,SPLITS=10):
    fs=sorted(glob.glob(os.path.join(OUT,f"est_{tag}_p*.npz")))
    per=[]
    for f in fs:
        d=np.load(f); E,ln=compose(d,which)
        if len(E)<8: continue
        E=E-E.mean(0)
        vi=Viid(E); vc=np.mean([crosspool_V(E) for _ in range(SPLITS)]); vl=scalar_V(E,ln)
        # between/within for this estimator (B=2 basis): within-per-rollout = mean||E||^2
        within=(E*E).sum(1).mean()
        per.append(dict(vi=vi,vc=vc,vl=vl,within=within))
    def w(k): return float(1-sum(p[k] for p in per)/sum(p["vi"] for p in per))
    arr_vc=np.array([p["vc"] for p in per]); arr_vi=np.array([p["vi"] for p in per])
    bs=[1-arr_vc[s].sum()/arr_vi[s].sum() for s in (rng.integers(0,len(per),len(per)) for _ in range(2000))]
    return dict(n=len(per), oracle_weighted=w("vc"),
                oracle_CI=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],
                obs_length=w("vl"), incr=w("vc")-w("vl"),
                mean_within=float(np.mean([p["within"] for p in per])))

names={"local":"E_local (semi-grad)","fullreturn":"E_fullreturn (old bad E2)",
       "rtg":"E_RTG (causal, correct)","value":"E_value (RTG+baseline)"}
res={}
for tag in ["init","mid"]:
    if not glob.glob(os.path.join(OUT,f"est_{tag}_p*.npz")): print("skip",tag); continue
    for which in ["local","fullreturn","rtg","value"]:
        r=analyze(tag,which); res[f"{tag}_{which}"]=r
        print(f"{tag:4} {names[which]:28} oracle_R={r['oracle_weighted']:.3f} CI[{r['oracle_CI'][0]:.3f},{r['oracle_CI'][1]:.3f}] len_base={r['obs_length']:.3f} incr={r['incr']:.3f} (n={r['n']})")
json.dump(res,open(os.path.join(OUT,"gateE_results.json"),"w"),indent=2)
print(f"\nsaved {OUT}/gateE_results.json")
# verdict helper
print("\n--- CORRECT-ESTIMATOR VERDICT (RTG / value, the causal low-var PG) ---")
for tag in ["init","mid"]:
    if f"{tag}_rtg" in res:
        rtg=res[f"{tag}_rtg"]["oracle_weighted"]; val=res[f"{tag}_value"]["oracle_weighted"]
        print(f"  {tag}: RTG oracle={rtg:.3f}  value oracle={val:.3f}  (No-Go if <0.15, reopen if >0.25)")
