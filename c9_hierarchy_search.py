"""
c9 — Hierarchy search for independent-level MLMC (advice.md round 4).
Enumerate all 16 non-empty horizon subsets containing 320 (the top level). For each:
  - increments Delta_m = G_{H_m} - G_{H_{m-1}} between SELECTED horizons
  - cost of a level-m correction = full upper horizon E[min(T, H_m)] (must generate to H_m),
    PROMPT-SPECIFIC (from 'reached')
  - optimal n_{j,m} ∝ sqrt(V_{j,m}/c_{j,m}), budget = uniform-full cost
  - MSE = (1/P^2) sum_{j,m} V_{j,m}/n_{j,m}   (factor-P^2 correct)
  - E_comp = (MSE_full*C_full)/(MSE_ml*C_ml)
Honest: estimate V on CAL split, evaluate on EVAL split, 50 repeats. Bootstrap CI over
prompts. Report integer-allocation sample-count min/median/max (feasibility).
Subset {320} == uniform-full == E_comp 1.0 by construction (sanity check).
"""
import numpy as np, glob, json, itertools
rng=np.random.default_rng(0)
HG=np.array([32,64,128,256,320]); Lfull=len(HG)

def load(tag):
    out=[]
    for f in sorted(glob.glob(f"/jizhicfs/karonhe/opd_demo_test/gateH2_out/hz_{tag}_p*.npz")):
        d=np.load(f); Z=d["Zrtg"].astype(np.float64); r=d["reached"].astype(np.float64)
        m=np.abs(Z[:,-1]).sum(1)>0; Z=Z[m]; r=r[m]
        if len(Z)>=8: out.append((Z,r))
    return out

def eval_subset(allP, levels, n0=8, reps=50):
    # levels: sorted indices into HG, must include last (4). Build increments across selected.
    Lm=len(levels); P=len(allP)
    # prompt-specific cost of correction m = reached at that selected upper horizon
    cost=np.array([[r[:,levels[m]].mean() for m in range(Lm)] for _,r in allP])  # (P,Lm)
    C_full=n0*np.array([r[:,-1].mean() for _,r in allP]).sum()   # uniform-full: n0 to T per prompt
    VfullE_list=[];
    ecomps=[]; nmins=[]; nmeds=[]; nmaxs=[]
    for rep in range(reps):
        Vcal=np.zeros((P,Lm)); Vev=np.zeros((P,Lm)); VfullE=np.zeros(P)
        for j,(Z,_) in enumerate(allP):
            idx=rng.permutation(len(Z)); cal=idx[:len(Z)//2]; ev=idx[len(Z)//2:]
            # increments between selected levels (prepend 0 => first selected is G_{H_sel0})
            Zc=Z[cal][:,levels]; Ze=Z[ev][:,levels]
            dC=np.diff(Zc,axis=1,prepend=0*Zc[:,:1]); dE=np.diff(Ze,axis=1,prepend=0*Ze[:,:1])
            Vcal[j]=[((dC[:,m]-dC[:,m].mean(0))**2).sum(1).mean() for m in range(Lm)]
            Vev[j]=[((dE[:,m]-dE[:,m].mean(0))**2).sum(1).mean() for m in range(Lm)]
            VfullE[j]=((Z[ev][:,-1]-Z[ev][:,-1].mean(0))**2).sum(1).mean()
        MSE_full=(VfullE/n0).sum()/P**2
        s=np.sqrt(np.maximum(Vcal,1e-12)/np.maximum(cost,1.0))
        njl=C_full*s/(s*np.maximum(cost,1.0)).sum()
        MSE_ml=(Vev/np.maximum(njl,1e-9)).sum()/P**2
        C_ml=(njl*cost).sum()
        ecomps.append((MSE_full*C_full)/(MSE_ml*C_ml))
        ni=njl.flatten(); nmins.append(ni.min()); nmeds.append(np.median(ni)); nmaxs.append(ni.max())
    ecomps=np.array(ecomps)
    return dict(levels=[int(HG[l]) for l in levels], E_comp_mean=float(ecomps.mean()),
                E_comp_CI=[float(np.percentile(ecomps,2.5)),float(np.percentile(ecomps,97.5))],
                n_min=float(np.mean(nmins)), n_med=float(np.mean(nmeds)), n_max=float(np.mean(nmaxs)))

res={}
for tag in ["init","mid"]:
    allP=load(tag)
    if not allP: continue
    rows=[]
    others=[0,1,2,3]  # levels below 320
    for k in range(0,5):
        for combo in itertools.combinations(others,k):
            levels=sorted(list(combo)+[4])
            rows.append(eval_subset(allP,levels))
    rows.sort(key=lambda r:-r["E_comp_mean"])
    res[tag]=rows
    print(f"\n=== {tag} (P={len(allP)}) — top hierarchies by E_comp ===")
    for r in rows[:6]:
        print(f"  H={str(r['levels']):24} E_comp={r['E_comp_mean']:.3f} CI[{r['E_comp_CI'][0]:.2f},{r['E_comp_CI'][1]:.2f}]  n(min/med/max)={r['n_min']:.2f}/{r['n_med']:.1f}/{r['n_max']:.0f}")
    # sanity: {320} alone
    solo=[r for r in rows if r["levels"]==[320]][0]
    print(f"  [sanity] H=[320] (==uniform-full) E_comp={solo['E_comp_mean']:.3f}")
    best=rows[0]
    print(f"  >>> BEST: H={best['levels']} E_comp={best['E_comp_mean']:.3f} CI{best['E_comp_CI']}")

json.dump(res,open("/jizhicfs/karonhe/opd_demo_test/gateH2_out/hierarchy_search.json","w"),indent=2)
print("\nDecision: best-hierarchy CI-lower >1.2 => worth pursuing; mean 1.0-1.15 => system overhead eats it; best=={320} => MLMC No-Go.")
