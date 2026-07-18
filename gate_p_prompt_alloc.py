"""
Gate P — Prompt-level rollout allocation oracle (reuses Gate E dumps, CPU-only).

Question: are per-prompt OPD gradient variances heterogeneous enough that a
budget-constrained allocation n_j (instead of uniform) meaningfully cuts the
batch-gradient MSE? Pure resource allocation, no coupling.

Objective (advice.md sec 1): with per-prompt-mean equal weighting,
  Var(ghat) = (1/P^2) sum_j V_j / n_j,   V_j = tr Cov[G_{j,r}],
  budget sum_j n_j c_j <= C  =>  optimal  n_j* ∝ sqrt(V_j / c_j).

Honest protocol: split each prompt's 32 eval rollouts into
  16 CALIBRATION (estimate V_j^cal used by feasible rules) + 16 EVAL (true V_j^eval
  used to SCORE every rule). Oracle uses V_j^eval for allocation (upper bound).
Estimators: RTG = loc+rtg, value = loc+val (the validated causal estimators).
Cost c_j = mean rollout length (token cost). Report init + mid.
"""
import os, json, glob, numpy as np
rng=np.random.default_rng(0)
OUT="/jizhicfs/karonhe/opd_demo_test/gateE_out"
NMIN, NMAX = 1, 64      # integer clip on per-prompt rollout count

def estim(d, which):
    loc=d["loc"].astype(np.float64)
    if which=="rtg": return loc+d["rtg"].astype(np.float64)
    if which=="value": return loc+d["val"].astype(np.float64)
    return loc

def var_of(Z):  # tr Cov of a set of sketched grads
    if len(Z)<2: return np.nan
    return ((Z-Z.mean(0))**2).sum(1).mean()

def alloc_from_score(score, cost, C, nmin=NMIN, nmax=NMAX):
    # n_j ∝ sqrt(score_j / cost_j), scaled so the COST budget sum_j n_j c_j = C.
    # (All methods use the SAME cost budget C so comparisons are apples-to-apples.)
    s=np.sqrt(np.maximum(score,1e-12)/np.maximum(cost,1e-12))
    n = C * s / (s*cost).sum()
    n = np.clip(np.round(n), nmin, nmax)
    # re-scale after clipping to restore the cost budget as closely as integers allow
    scale = C / max((n*cost).sum(), 1e-9)
    n = np.clip(np.round(n*scale), nmin, nmax)
    return n

def J(Veval, n):  # true objective = sum V_j^eval / n_j  (∝ MSE, P^2 const drops in ratios)
    return float((Veval/np.maximum(n,1e-9)).sum())

def run(tag, which):
    fs=sorted(glob.glob(os.path.join(OUT,f"est_{tag}_p*.npz")))
    P=len(fs)
    Vcal=np.zeros(P); Veval=np.zeros(P); cost=np.zeros(P)
    Vpilot2=np.zeros(P); Vpilot4=np.zeros(P); kl=np.zeros(P); length=np.zeros(P)
    for i,f in enumerate(fs):
        d=np.load(f); Z=estim(d,which); ln=d["length"]; C=d["Cval"]
        m=(np.abs(Z).sum(1)>0); Z=Z[m]; ln=ln[m]; C=C[m]
        idx=rng.permutation(len(Z)); cal=idx[:len(Z)//2]; ev=idx[len(Z)//2:]
        Vcal[i]=var_of(Z[cal]); Veval[i]=var_of(Z[ev])
        cost[i]=ln[cal].mean()
        Vpilot2[i]=var_of(Z[cal[:2]]); Vpilot4[i]=var_of(Z[cal[:4]])
        kl[i]=C[cal].mean(); length[i]=ln[cal].mean()
    ok=~np.isnan(Veval)&~np.isnan(Vcal); Vcal,Veval,cost=Vcal[ok],Veval[ok],cost[ok]
    Vpilot2,Vpilot4,kl,length=Vpilot2[ok],Vpilot4[ok],kl[ok],length[ok]
    P=ok.sum()
    C_base=8.0*cost.sum()   # budget = uniform n=8

    allocs={
      "uniform":       alloc_from_score(np.ones(P), cost, C_base),     # n_j equal-ish under cost budget
      "variance_only": alloc_from_score(Vcal**2, cost, C_base),        # n∝V/... i.e. sqrt(V^2/c): heavier on high-V, same budget
      "cost_aware":    alloc_from_score(Vcal, cost, C_base),           # n∝√(V/c)  [feasible, theory-optimal form]
      "oracle":        alloc_from_score(Veval, cost, C_base),          # n∝√(Veval/c) [upper bound]
      "proxy_pilot2":  alloc_from_score(Vpilot2, cost, C_base),
      "proxy_pilot4":  alloc_from_score(Vpilot4, cost, C_base),
      "proxy_kl":      alloc_from_score(kl, cost, C_base),
      "proxy_length":  alloc_from_score(length, cost, C_base),
    }
    Js={k:J(Veval,n) for k,n in allocs.items()}
    budget_check={k:float((n*cost).sum()/C_base) for k,n in allocs.items()}  # should all ≈1.0
    Ju=Js["uniform"]; Jo=Js["oracle"]
    R={k: 1-Js[k]/Ju for k in Js}
    def recov(k): return (Ju-Js[k])/(Ju-Jo) if (Ju-Jo)>1e-12 else float("nan")
    out=dict(P=int(P), C_base=C_base, budget_check=budget_check,
             R=R, recovery={k:recov(k) for k in ["cost_aware","proxy_pilot2","proxy_pilot4","proxy_kl","proxy_length"]},
             V_heterogeneity=dict(cv=float(np.std(Veval)/np.mean(Veval)),
                                  ratio_max_min=float(Veval.max()/max(Veval.min(),1e-12))))
    return out

res={}
for tag in ["init","mid"]:
    for which in ["rtg","value"]:
        r=run(tag,which); res[f"{tag}_{which}"]=r
        print(f"\n=== {tag} / {which} (P={r['P']}) ===")
        bc=r['budget_check']; print(f"  budget check (all ≈1.0): "+" ".join(f"{k}={v:.2f}" for k,v in bc.items()))
        print(f"  V heterogeneity: CV={r['V_heterogeneity']['cv']:.2f}  max/min={r['V_heterogeneity']['ratio_max_min']:.1f}")
        print(f"  R (MSE reduction vs uniform, SAME cost budget):")
        for k in ["variance_only","cost_aware","oracle"]:
            print(f"     {k:14} R={r['R'][k]:+.3f}")
        print(f"  proxies (R / recovery-of-oracle-gain):")
        for k in ["proxy_pilot2","proxy_pilot4","proxy_kl","proxy_length"]:
            print(f"     {k:14} R={r['R'][k]:+.3f}  recovery={r['recovery'][k]:+.2f}")
        print(f"  cost_aware recovery = {r['recovery']['cost_aware']:+.2f}")

json.dump(res,open(os.path.join(OUT,"gateP_results.json"),"w"),indent=2)
print(f"\nsaved {OUT}/gateP_results.json")
print("\nGate P line: oracle R>=0.20 to proceed; proxy recovery>=0.50 for online viability.")
