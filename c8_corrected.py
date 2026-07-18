"""
c8 — CORRECTED horizon/MLMC analysis (advice.md round 3). Uses exclusive-RTG dumps
in gateH2_out. Fixes:
 (1) factor-P^2: MSE(ghat)=(1/P^2) sum_j Var(mu_j)  for ALL methods.
 (2) independent-level MLMC cost = FULL horizon c_l ~ E[min(T,H_l)] (must gen to H_l),
     reported ALSO with incremental cost as an optimistic bound.
 (3) exclusive-future RTG already in the dump.
 (4) truncation on the SAME batch-gradient basis:
       bias^2 = || (1/P) sum_j (mu_{j,H}-mu_{j,T}) ||^2   (batch bias, not mean of per-prompt)
       var    = (1/P^2) sum_j V_{j,H}/n_H
 (5) honest cal/eval split for allocation; continuous (no rounding) oracle.
E_comp = (MSE_full * C_full) / (MSE_method * C_method), all at matched compute.
"""
import numpy as np, glob, json
rng=np.random.default_rng(0); L=5; hg=np.array([32,64,128,256,320]).astype(float)

def load(tag):
    fs=sorted(glob.glob(f"/jizhicfs/karonhe/opd_demo_test/gateH2_out/hz_{tag}_p*.npz"))
    allP=[]
    for f in fs:
        d=np.load(f); Z=d["Zrtg"].astype(np.float64); reached=d["reached"]
        m=np.abs(Z[:,-1]).sum(1)>0; Z=Z[m]; reached=reached[m]
        if len(Z)>=8: allP.append((Z,reached))
    return allP

res={}
for tag in ["init","mid"]:
    allP=load(tag)
    if not allP: print("skip",tag); continue
    P=len(allP); n0=8
    # actual per-level realized horizon cost (mean tokens reached), per prompt
    cH=np.array([r.mean(0) for _,r in allP])               # (P,L) cost to reach H_l
    cH_glob=cH.mean(0)
    C_full=n0*P*cH_glob[-1]
    mu_true=[Z[:,-1].mean(0) for Z,_ in allP]

    # uniform-full: MSE=(1/P^2) sum_j V_jT/n0
    VfullE=np.array([((Z[len(Z)//2:,-1]-Z[len(Z)//2:,-1].mean(0))**2).sum(1).mean() for Z,_ in allP])
    MSE_full=(VfullE/n0).sum()/P**2

    # ---- increments, cal/eval ----
    Vcal=np.zeros((P,L)); Vev=np.zeros((P,L))
    for j,(Z,_) in enumerate(allP):
        nH=len(Z); c=Z[:nH//2]; e=Z[nH//2:]
        dc=np.diff(c,axis=1,prepend=0*c[:,:1]); de=np.diff(e,axis=1,prepend=0*e[:,:1])
        Vcal[j]=[((dc[:,l]-dc[:,l].mean(0))**2).sum(1).mean() for l in range(L)]
        Vev[j] =[((de[:,l]-de[:,l].mean(0))**2).sum(1).mean() for l in range(L)]

    def mlmc_ecomp(clev):
        clev=np.maximum(clev,1.0)
        s=np.sqrt(np.maximum(Vcal,1e-12)/clev[None,:]); njl=C_full*s/(s*clev[None,:]).sum()
        MSE_ml=(Vev/np.maximum(njl,1e-9)).sum()/P**2       # FIXED factor P^2
        C_ml=(njl*clev[None,:]).sum()
        return float((MSE_full*C_full)/(MSE_ml*C_ml)), float(MSE_ml)
    # cost models: full-horizon (correct for independent MLMC) vs incremental (optimistic bound)
    ec_full,mse_full_ml = mlmc_ecomp(cH_glob)                        # c_l = E[min(T,H_l)]
    ec_incr,_           = mlmc_ecomp(np.diff(cH_glob,prepend=0.0))   # optimistic

    # ---- truncation on batch-gradient basis ----
    trunc=[]
    for l in range(L):
        n_l=C_full/(P*cH_glob[l])
        batch_bias=np.zeros_like(mu_true[0])
        var=0.0
        for j,(Z,_) in enumerate(allP):
            mu_l=Z[:,l].mean(0); batch_bias += (mu_l-mu_true[j])/P
            Vl=((Z[:,l]-mu_l)**2).sum(1).mean(); var += Vl/n_l/P**2
        mse=(batch_bias**2).sum()+var
        trunc.append(mse)
    trunc=np.array(trunc); best_l=int(np.argmin(trunc))
    ec_trunc=float((MSE_full*C_full)/(trunc[best_l]*C_full))

    # tail domination on exclusive RTG
    dZall=[np.diff(Z,axis=1,prepend=0*Z[:,:1]) for Z,_ in allP]
    tailfrac=np.mean([ (sum(((dZ[:,l]-dZ[:,l].mean(0))**2).sum(1).mean() for l in [3,4])) /
                       (sum(((dZ[:,l]-dZ[:,l].mean(0))**2).sum(1).mean() for l in range(L))) for dZ in dZall])

    res[tag]=dict(P=P, MSE_full=float(MSE_full),
        MLMC_E_comp_fullcost=ec_full, MLMC_E_comp_incrcost=ec_incr,
        best_trunc_H=int(hg[best_l]), trunc_E_comp=ec_trunc,
        tail_frac_exclusiveRTG=float(tailfrac))
    r=res[tag]
    print(f"=== {tag} (P={P}) exclusive-RTG, factor-P^2 fixed ===")
    print(f"  MLMC E_comp  [full-horizon cost, CORRECT] = {ec_full:.3f}")
    print(f"  MLMC E_comp  [incremental cost, optimistic bound] = {ec_incr:.3f}")
    print(f"  best truncation H={hg[best_l]:.0f}  E_comp(batch-basis)={ec_trunc:.3f}")
    print(f"  tail(H>=256) frac of increment-var (exclusive RTG) = {tailfrac:.3f}")

json.dump(res,open("/jizhicfs/karonhe/opd_demo_test/gateH2_out/gateH2_results.json","w"),indent=2)
print("\nGate M: independent-MLMC uses FULL-horizon cost. E_comp>=1.5 strong / >=1.3 useful / ~1 neutral.")
