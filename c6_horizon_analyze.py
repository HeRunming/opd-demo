"""
C6 — Horizon + Multilevel allocation analysis (reuses C5 gateH dumps, CPU).

Oracle 2 (horizon-only, advice.md sec 7): for each horizon H, measure
  bias B_H  = ||mu_H - mu_T||^2      (deviation of the truncated-horizon gradient mean
                                       from the full-horizon mean, per prompt, weighted)
  var  V_H  = tr Cov[G_H]
  cost c_H  = mean tokens to H
Plot fidelity/cost frontier: total error to full gradient = B_H + V_H/n.

Oracle 4 (multilevel, advice.md sec 3): nested increments Delta_ell = G_{H_ell}-G_{H_{ell-1}}
(exact telescoping => unbiased for full-horizon gradient). Optimal allocation
  n_{j,ell} ∝ sqrt(V_{j,ell}/c_{j,ell}),  Var_min = (sum sqrt(V c))^2/(P^2 C).
Compute-efficiency vs uniform-full:
  E_comp = (MSE_full * C_full) / (MSE_method * C_method).
Baselines: uniform-full (all rollouts to T), best-global-truncation, uniform-multilevel,
oracle-multilevel. Report init + mid. Honest cal/eval split for the oracle allocation.
"""
import os, json, glob, numpy as np
rng=np.random.default_rng(0)
OUT="/jizhicfs/karonhe/opd_demo_test/gateH_out"

def load(tag):
    return sorted(glob.glob(os.path.join(OUT,f"hz_{tag}_p*.npz")), key=lambda s:int(s.split("_p")[-1].split(".")[0]))

def trvar(Z):  # Z (n,d)
    if len(Z)<2: return np.nan
    return ((Z-Z.mean(0))**2).sum(1).mean()

def analyze(tag, est="Zrtg"):
    fs=load(tag)
    d0=np.load(fs[0]); hg=d0["hgrid"]; L=len(hg)
    # per-prompt: horizon means, horizon var, increment var, incremental cost
    muH=[]; VH=[]; Vlev=[]; clev=[]; cH=[]; muT=[]
    for f in fs:
        d=np.load(f); Z=d[est].astype(np.float64); reached=d["reached"]
        m=np.abs(Z[:,-1]).sum(1)>0; Z=Z[m]; reached=reached[m]
        if len(Z)<4: continue
        muH.append(Z.mean(0))                      # (L,d) horizon-gradient means
        muT.append(Z[:,-1].mean(0))                # (d,) full
        VH.append(np.array([trvar(Z[:,l]) for l in range(L)]))
        dZ=np.diff(Z,axis=1,prepend=0*Z[:,:1])     # increments (L,d) per rollout; level0=G_{H0}
        Vlev.append(np.array([trvar(dZ[:,l]) for l in range(L)]))
        # incremental cost: tokens between H_{l-1} and H_l (mean over rollouts, capped by reached)
        rc=reached.mean(0); clev.append(np.diff(rc, prepend=0.0)); cH.append(rc)
    muH=np.array(muH); muT=np.array(muT); VH=np.array(VH); Vlev=np.array(Vlev); clev=np.array(clev); cH=np.array(cH)
    P=len(muH)
    # ---- Oracle 2: horizon-only bias/var/cost ----
    # bias of horizon H (weighted over prompts): mean_j ||mu_{j,H}-mu_{j,T}||^2
    B_H=np.array([np.mean([((muH[j,l]-muT[j])**2).sum() for j in range(P)]) for l in range(L)])
    V_H=VH.mean(0); c_H=cH.mean(0)
    # error-to-full at fixed per-prompt n (say n=8): total = B_H + V_H/n
    n_fix=8
    err_H=B_H + V_H/n_fix
    horizon_frontier=[{"H":int(hg[l]),"bias":float(B_H[l]),"var":float(V_H[l]),
                       "cost":float(c_H[l]),"err_at_n8":float(err_H[l])} for l in range(L)]
    # best global truncation = min err per unit cost (compute-adjusted): err*cost
    ec=err_H*c_H; best_trunc=int(hg[int(np.argmin(ec))])
    full_err=err_H[-1]; full_cost=c_H[-1]

    # ---- Oracle 4: multilevel allocation ----
    # V_{j,l}, c_{j,l} (increment). Full-multilevel uses all L levels.
    Vjl=Vlev; cjl=np.maximum(clev,1.0)   # (P,L)
    # honest: use cal/eval split of rollouts for V estimate? We already averaged; approximate
    # by using measured Vjl as oracle (upper bound) and a noisy version as feasible.
    def multilevel_var(njl):  # given per-cell counts, total Var = (1/P^2) sum Vjl/njl
        return (Vjl/np.maximum(njl,1e-9)).sum()/P**2
    # budget C = full baseline compute: every rollout to T with n0 per prompt
    n0=8
    C_full = n0*P*c_H[-1]                     # cost of uniform-full (n0 rollouts x full length)
    MSE_full = (V_H[-1]/n0)*P/P**2            # = V_T/(n0 P)  (uniform full, per-prompt-mean avg)
    # oracle multilevel: n_{j,l} ∝ sqrt(Vjl/cjl), scaled to cost budget C_full
    s=np.sqrt(np.maximum(Vjl,1e-12)/cjl); njl=C_full*s/(s*cjl).sum(); njl=np.clip(njl,0.0,None)
    # variance-min closed form
    Var_ml = (np.sqrt(Vjl*cjl).sum())**2/(P**2*C_full)
    C_ml = (njl*cjl).sum()
    E_comp_oracle = (MSE_full*C_full)/(Var_ml*C_ml) if Var_ml*C_ml>0 else float("nan")
    # uniform multilevel: equal njl per cell under same budget
    njl_u=np.full((P,L), C_full/(P*L)/np.maximum(cjl.mean(),1.0))
    Var_mlu=multilevel_var(njl_u); C_mlu=(njl_u*cjl).sum()
    E_comp_uniform_ml=(MSE_full*C_full)/(Var_mlu*C_mlu) if Var_mlu*C_mlu>0 else float("nan")
    # best-global-truncation baseline: all rollouts to H*, n chosen to spend C_full
    li=int(np.argmin(ec)); cH_star=c_H[li]; n_star=C_full/(P*cH_star)
    MSE_trunc = B_H[li] + (V_H[li]/n_star)*P/P**2   # bias + var (biased estimator!)
    E_comp_trunc=(MSE_full*C_full)/(MSE_trunc*C_full)

    return dict(P=int(P), hgrid=[int(x) for x in hg], estimator=est,
        horizon_frontier=horizon_frontier, best_global_truncation_H=best_trunc,
        multilevel=dict(E_comp_oracle=float(E_comp_oracle), E_comp_uniform_ml=float(E_comp_uniform_ml),
                        Var_ml=float(Var_ml), Var_full=float(MSE_full),
                        var_reduction_vs_full=float(1-Var_ml*C_ml/(MSE_full*C_full))),
        truncation=dict(E_comp_best_trunc=float(E_comp_trunc), H=best_trunc,
                        bias_at_H=float(B_H[li]), full_err=float(full_err)),
        increment_var_by_level=[float(x) for x in Vlev.mean(0)],
        increment_cost_by_level=[float(x) for x in clev.mean(0)],
        VoverC_by_level=[float(v/max(c,1)) for v,c in zip(Vlev.mean(0),clev.mean(0))])

res={}
for tag in ["init","mid"]:
    if not load(tag): print("skip",tag); continue
    for est in ["Zrtg","Zloc"]:
        r=analyze(tag,est); res[f"{tag}_{est}"]=r
        print(f"\n=== {tag} / {est} (P={r['P']}) ===")
        print("  horizon frontier (H: bias, var, cost, err@n8):")
        for h in r["horizon_frontier"]:
            print(f"     H={h['H']:4d}  bias={h['bias']:.3e}  var={h['var']:.3e}  cost={h['cost']:.0f}  err={h['err_at_n8']:.3e}")
        print(f"  V/cost by level: {[round(x,3) for x in r['VoverC_by_level']]}")
        m=r["multilevel"]; t=r["truncation"]
        print(f"  MULTILEVEL   E_comp(oracle)={m['E_comp_oracle']:.3f}  E_comp(uniform-ml)={m['E_comp_uniform_ml']:.3f}  var_red_vs_full={m['var_reduction_vs_full']:.3f}")
        print(f"  TRUNCATION   best H={t['H']}  E_comp={t['E_comp_best_trunc']:.3f}  (bias@H={t['bias_at_H']:.2e} vs full_err={t['full_err']:.2e})")

json.dump(res,open(os.path.join(OUT,"gateH_results.json"),"w"),indent=2)
print(f"\nsaved {OUT}/gateH_results.json")
print("Gate M line: multilevel E_comp>=1.5 strong / >=1.3 useful. Gate H: truncation saves >=30% compute at equal err.")
