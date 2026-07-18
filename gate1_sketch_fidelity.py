"""
Gate 1 sketch-fidelity check (the one real threat to a near-No-Go conclusion).

Dumps FULL LoRA OPD gradients for a few prompts x N rollouts, then compares:
  - Spearman corr of pairwise inner products  full vs sketch(d in 128/256/512)
  - oracle within-prompt R computed on full grads vs on sketch
If sketch (d=512) is faithful (Spearman>=0.9, |dR|<=~5pts), the Gate 1 null stands.
Concern direction: sketching injects ~isotropic noise -> would DILUTE the oracle gap
=> a faithful check protects against over-claiming No-Go.
"""
import os, json, math, time
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
dev="cuda"
STU="/jizhicfs/karonhe/models/Qwen/Qwen2___5-0___5B"; TEA="/jizhicfs/karonhe/models/Qwen/Qwen2.5-1.5B-Instruct"
DATA="/jizhicfs/karonhe/exp_reasoning/Qwen2.5-Math-eval/evaluation/data/gsm8k/train.jsonl"
NP=8; NB=32; MAXNEW=320
import random
rows=[json.loads(l) for l in open(DATA)][:2000]; random.Random(0).shuffle(rows); rows=rows[:NP]

tok=AutoTokenizer.from_pretrained(STU); tok.pad_token=tok.pad_token or tok.eos_token; tok.padding_side="left"
student=AutoModelForCausalLM.from_pretrained(STU,dtype=torch.bfloat16).to(dev)
student=get_peft_model(student,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
student.eval()
lp=[p for _,p in student.named_parameters() if p.requires_grad]; dfull=sum(p.numel() for p in lp)
teacher=AutoModelForCausalLM.from_pretrained(TEA,dtype=torch.bfloat16).to(dev); teacher.eval()
log(f"dfull={dfull}")

# sketches
class CS:
    def __init__(s,di,do,seed):
        g=torch.Generator().manual_seed(seed)
        s.h=torch.randint(0,do,(di,),generator=g).to(dev); s.s=(torch.randint(0,2,(di,),generator=g)*2-1).float().to(dev); s.do=do
    def __call__(s,v):
        o=torch.zeros(s.do,device=v.device); o.index_add_(0,s.h,v*s.s); return o
sk={d:CS(dfull,d,0) for d in [128,256,512]}

def chat(q):
    t=tok.apply_chat_template([{"role":"user","content":q+"\nPlease reason step by step, and put the final answer after '####'."}],add_generation_prompt=True,tokenize=False)
    return tok(t,return_tensors="pt").input_ids[0].to(dev)

def oracleR(G):  # G = (N,N) gram of centered grads; returns within-prompt R for B=2
    nrm=np.diag(G); C=0.25*(nrm[:,None]+nrm[None,:]+2*G); V_iid=0.5*nrm.mean()
    Cf=C.copy(); np.fill_diagonal(Cf,1e18); r,c=linear_sum_assignment(Cf)
    return 1 - C[np.arange(len(c)),c].mean()/V_iid

res={"per_prompt":[]}
for pi,row in enumerate(rows):
    q=row["question"]; pid=chat(q); plen=pid.shape[0]
    with torch.no_grad():
        out=student.generate(pid.unsqueeze(0).repeat(NB,1),attention_mask=torch.ones(NB,plen,device=dev),
            do_sample=True,temperature=1.0,top_p=1.0,top_k=0,max_new_tokens=MAXNEW,pad_token_id=tok.pad_token_id)
    fulls=[]; sks={d:[] for d in sk}
    for r in range(NB):
        gen=out[r,plen:]; eos=(gen==tok.eos_token_id).nonzero()
        if len(eos): gen=gen[:eos[0,0]+1]
        if gen.numel()==0: gen=out[r,plen:plen+1]
        seq=torch.cat([pid,gen]).unsqueeze(0)
        student.zero_grad(set_to_none=True)
        sl=student(seq).logits[0][plen-1:-1]
        with torch.no_grad(): tl=teacher(seq).logits[0][plen-1:-1]
        lps=F.log_softmax(sl.float(),-1); lpt=F.log_softmax(tl.float(),-1)
        kl=((lps.exp())*(lps-lpt)).sum(-1).mean(); kl.backward()
        gv=torch.cat([p.grad.reshape(-1).float() for p in lp])
        fulls.append(gv.cpu().numpy().astype(np.float32))
        for d in sk: sks[d].append(sk[d](gv).cpu().numpy())
    F_=np.stack(fulls); F_-=F_.mean(0)                 # (N, dfull) centered -- big but 8.8M*32*4=1.1GB ok transiently
    Gfull=F_@F_.T
    Rfull=oracleR(Gfull)
    row_res={"prompt":pi,"R_full":float(Rfull)}
    # off-diagonal inner products for spearman
    iu=np.triu_indices(NB,1); ipfull=Gfull[iu]
    for d in sk:
        S=np.stack(sks[d]); S-=S.mean(0); Gs=S@S.T
        row_res[f"R_d{d}"]=float(oracleR(Gs))
        row_res[f"spearman_d{d}"]=float(spearmanr(ipfull, Gs[iu]).statistic)
    res["per_prompt"].append(row_res)
    del F_, Gfull, fulls
    log(f"prompt {pi+1}/{NP} Rfull={Rfull:.3f} R512={row_res['R_d512']:.3f} spear512={row_res['spearman_d512']:.3f}")

# aggregate
agg={}
for k in ["R_full","R_d128","R_d256","R_d512","spearman_d128","spearman_d256","spearman_d512"]:
    v=np.array([r[k] for r in res["per_prompt"]]); agg[k]=dict(mean=float(v.mean()),median=float(np.median(v)))
agg["dR_full_minus_d512"]=float(np.mean([r["R_full"]-r["R_d512"] for r in res["per_prompt"]]))
res["aggregate"]=agg
json.dump(res,open("/jizhicfs/karonhe/opd_demo_test/gate1_out/sketch_fidelity.json","w"),indent=2)
log("=== sketch fidelity ===")
log(f"  R_full={agg['R_full']['mean']:.3f}  R_d512={agg['R_d512']['mean']:.3f}  R_d256={agg['R_d256']['mean']:.3f}  R_d128={agg['R_d128']['mean']:.3f}")
log(f"  dR(full - d512)={agg['dR_full_minus_d512']:.3f}  (positive => sketch UNDER-states oracle)")
log(f"  Spearman(pairwise IP) d512={agg['spearman_d512']['mean']:.3f} d256={agg['spearman_d256']['mean']:.3f} d128={agg['spearman_d128']['mean']:.3f}")
