"""
Decisive Gate H/J check: multilevel (UNBIASED) vs best single truncation (BIASED)
vs uniform-full, all judged by MSE-to-full-horizon-truth = bias^2 + variance, at EQUAL
compute budget. Honest cal/eval split for any data-dependent allocation.
E_comp = (MSE_full * C_full) / (MSE_method * C_method).  Compute C_method = C_full for all.
"""
import numpy as np, glob, json
rng=np.random.default_rng(0); L=5; hg=np.array([32,64,128,256,320]); cost=hg.astype(float)
res={}
for tag in ["init","mid"]:
    fs=sorted(glob.glob(f"/jizhicfs/karonhe/opd_demo_test/gateH_out/hz_{tag}_p*.npz"))
    allP=[]
    for f in fs:
        d=np.load(f); Z=d["Zrtg"].astype(np.float64)
        m=np.abs(Z[:,-1]).sum(1)>0; Z=Z[m]
        if len(Z)>=8: allP.append(Z)
    P=len(allP); n0=8; C_full=n0*P*hg[-1]
    mu_true=[Z[:,-1].mean(0) for Z in allP]     # full-horizon truth per prompt (all rollouts)

    # uniform-full: n0 rollouts to T. MSE = mean_j V_full_j / n0  (unbiased, bias=0)
    mse_full=np.mean([((Z[:,-1]-mu_true[j])**2).sum(1).mean()/n0 for j,Z in enumerate(allP)])/P

    # best single truncation (BIASED): all rollouts to H_l, n_l=C_full/(P cost_l)
    trunc=[]
    for l in range(L):
        n_l=C_full/(P*cost[l]); tot=0
        for j,Z in enumerate(allP):
            mu_l=Z[:,l].mean(0); bias2=((mu_l-mu_true[j])**2).sum()
            Vl=((Z[:,l]-mu_l)**2).sum(1).mean(); tot+=bias2+Vl/n_l
        trunc.append(tot/P**2 if False else tot/P)  # per-prompt-mean averaging: /P (P^2 in ratio cancels)
    trunc=np.array(trunc); best_l=int(np.argmin(trunc)); mse_trunc=trunc[best_l]

    # multilevel (UNBIASED): cal/eval split, n_{j,l} ∝ sqrt(V_{j,l}/c_l), independent per level
    clev=np.mean([np.diff(np.minimum(hg,hg[-1]).astype(float),prepend=0.0) for _ in allP],axis=0)
    clev=np.maximum(clev,1.0)
    Vjl_cal=np.zeros((P,L)); Vjl_ev=np.zeros((P,L))
    for j,Z in enumerate(allP):
        nH=len(Z); cal=Z[:nH//2]; ev=Z[nH//2:]
        dcal=np.diff(cal,axis=1,prepend=0*cal[:,:1]); dev=np.diff(ev,axis=1,prepend=0*ev[:,:1])
        Vjl_cal[j]=[((dcal[:,l]-dcal[:,l].mean(0))**2).sum(1).mean() for l in range(L)]
        Vjl_ev[j]=[((dev[:,l]-dev[:,l].mean(0))**2).sum(1).mean() for l in range(L)]
    s=np.sqrt(np.maximum(Vjl_cal,1e-12)/clev[None,:]); njl=C_full*s/(s*clev[None,:]).sum()
    mse_ml=(Vjl_ev/np.maximum(njl,1e-9)).sum()/P   # unbiased (telescoping), per-prompt-mean /P

    Ec=lambda m: (mse_full*C_full)/(m*C_full)   # equal compute
    res[tag]=dict(P=P, mse_full=float(mse_full), best_trunc_H=int(hg[best_l]),
        mse_trunc=float(mse_trunc), mse_ml=float(mse_ml),
        E_comp_trunc=float(Ec(mse_trunc)), E_comp_multilevel=float(Ec(mse_ml)),
        multilevel_over_trunc=float(mse_trunc/mse_ml))
    r=res[tag]
    print(f"=== {tag} (P={P}) ===")
    print(f"  uniform-full        MSE={mse_full:.3e}  E_comp=1.00 (ref)")
    print(f"  best truncation H={hg[best_l]:<3} MSE={mse_trunc:.3e}  E_comp={r['E_comp_trunc']:.2f}  (BIASED)")
    print(f"  multilevel          MSE={mse_ml:.3e}  E_comp={r['E_comp_multilevel']:.2f}  (UNBIASED)")
    print(f"  multilevel / best-truncation MSE ratio = {r['multilevel_over_trunc']:.2f}  (<1 => ML better than best single trunc)")
json.dump(res,open("/jizhicfs/karonhe/opd_demo_test/gateH_out/gateHJ_decisive.json","w"),indent=2)
print("\nGate J: multilevel must beat BEST single-axis (truncation) by >=15% compute-eff to be a real contribution.")
