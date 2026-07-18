"""
Estimator audit (per advice.md round 2).

The prior Gate C used E2 = (sum_t c_t)*(sum_t grad logpi) — a full-return x total-score
REINFORCE writing that injects past-cost noise (var ~4000x local). That is a poor
estimator and coupling is sensitive to estimator geometry, so it may have artificially
pushed toward No-Go. Here we build the CORRECT low-variance policy-gradient estimators
and re-test pairwise cross-pool coupling.

Per rollout, one forward + 4 backwards (retain_graph) on scalar losses:
  z_local = grad sum_t c_t                         (local reverse-KL semi-grad)
  z_unit  = grad sum_t logpi(y_t|h_t)              (unit score)
  z_rtg   = grad sum_t sg(G_t)  logpi(y_t|h_t)     (return-to-go score), G_t=sum_{k>=t} c_k
  z_val   = grad sum_t sg(G_t-V_t) logpi(y_t|h_t)  (value-baseline score), V_t cross-fit
Estimators (compose offline, sketch linearity):
  E_local       = z_local
  E_fullreturn  = z_local + C * z_unit             (the old bad E2)
  E_RTG         = z_local + z_rtg                  (correct causal PG)
  E_value       = z_local + z_val                  (RTG + prefix value baseline)
V_t is fit on a DISJOINT calibration split (rollouts [0:Ncal]); gradients+coupling done
on the eval split (rollouts [Ncal:Ncal+Neval]); cross-pool split within eval. No leakage.
Each estimator gets its OWN C_within-consistent normalization (all use sum_t, reported
per-estimator; we report within-prompt R only, and per-estimator between/within so the
product with Gate0 is estimator-consistent).
"""
import os, json, time, random, argparse
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
STU="/jizhicfs/karonhe/models/Qwen/Qwen2___5-0___5B"
TEA="/jizhicfs/karonhe/models/Qwen/Qwen2.5-1.5B-Instruct"
DATA="/jizhicfs/karonhe/exp_reasoning/Qwen2.5-Math-eval/evaluation/data/gsm8k/train.jsonl"

ap=argparse.ArgumentParser()
ap.add_argument("--ckpt", default=""); ap.add_argument("--tag", required=True)
ap.add_argument("--P", type=int, default=16)
ap.add_argument("--Ncal", type=int, default=32)   # calibration rollouts for V(t)
ap.add_argument("--Neval", type=int, default=32)  # eval rollouts (coupled)
ap.add_argument("--d_sketch", type=int, default=512)
ap.add_argument("--max_new", type=int, default=320)
ap.add_argument("--gen_bs", type=int, default=32)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--out", default="/jizhicfs/karonhe/opd_demo_test/gateE_out")
args=ap.parse_args(); dev="cuda"; os.makedirs(args.out, exist_ok=True)

tok=AutoTokenizer.from_pretrained(STU); tok.pad_token=tok.pad_token or tok.eos_token; tok.padding_side="left"
base=AutoModelForCausalLM.from_pretrained(STU,dtype=torch.bfloat16).to(dev)
if args.ckpt:
    student=PeftModel.from_pretrained(base,args.ckpt,is_trainable=True); log(f"loaded {args.ckpt}")
else:
    student=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
    log("init fresh LoRA")
student.eval()
lp=[p for _,p in student.named_parameters() if p.requires_grad]; dfull=sum(p.numel() for p in lp)
teacher=AutoModelForCausalLM.from_pretrained(TEA,dtype=torch.bfloat16).to(dev); teacher.eval()
g=torch.Generator().manual_seed(0)
H=torch.randint(0,args.d_sketch,(dfull,),generator=g).to(dev)
Ssgn=(torch.randint(0,2,(dfull,),generator=g)*2-1).float().to(dev)
def sketch(v):
    o=torch.zeros(args.d_sketch,device=v.device); o.index_add_(0,H,v*Ssgn); return o
def gvec(): return torch.cat([p.grad.reshape(-1).float() for p in lp])

rows=[json.loads(l) for l in open(DATA)][:2000]; random.Random(0).shuffle(rows); rows=rows[:args.P]
def chat_ids(q):
    t=tok.apply_chat_template([{"role":"user","content":q+"\nPlease reason step by step, and put the final answer after '####'."}],add_generation_prompt=True,tokenize=False)
    return tok(t,return_tensors="pt").input_ids[0].to(dev)

def rollout_costs(pid,plen,gg):
    """no-grad: return per-token cost c_t (T,) and cumulative return-to-go G_t (T,)."""
    seq=torch.cat([pid,gg]).unsqueeze(0)
    with torch.no_grad():
        sl=student(seq).logits[0][plen-1:-1]; tl=teacher(seq).logits[0][plen-1:-1]
        lps=F.log_softmax(sl.float(),-1); lpt=F.log_softmax(tl.float(),-1)
        ct=((lps.exp())*(lps-lpt)).sum(-1)          # (T,)
    return ct.cpu().numpy()

my=list(range(args.shard,args.P,args.nshard)); log(f"shard {args.shard}/{args.nshard} prompts {my}")
t0=time.time()
for pi in my:
    q=rows[pi]["question"]; pid=chat_ids(q); plen=pid.shape[0]
    Ntot=args.Ncal+args.Neval; rollouts=[]
    with torch.no_grad():
        for s in range(0,Ntot,args.gen_bs):
            n=min(args.gen_bs,Ntot-s)
            out=student.generate(pid.unsqueeze(0).repeat(n,1),attention_mask=torch.ones(n,plen,device=dev),
                do_sample=True,temperature=1.0,top_p=1.0,top_k=0,max_new_tokens=args.max_new,pad_token_id=tok.pad_token_id)
            for r in range(n):
                gg=out[r,plen:]; eos=(gg==tok.eos_token_id).nonzero()
                if len(eos): gg=gg[:eos[0,0]+1]
                rollouts.append(gg)
    # ---- calibration: position-indexed value V(t)=E[G_t] over calib rollouts ----
    maxT=args.max_new+2; Vsum=np.zeros(maxT); Vcnt=np.zeros(maxT)
    for r in range(args.Ncal):
        gg=rollouts[r]
        if gg.numel()==0: continue
        ct=rollout_costs(pid,plen,gg); G=np.cumsum(ct[::-1])[::-1]   # return-to-go
        for t in range(len(G)): Vsum[t]+=G[t]; Vcnt[t]+=1
    Vt=np.where(Vcnt>0, Vsum/np.maximum(Vcnt,1), 0.0)
    # ---- eval rollouts: 4 estimator sketches ----
    E={k:np.zeros((args.Neval,args.d_sketch),np.float32) for k in ["local","unit","rtg","val"]}
    Cval=np.zeros(args.Neval); ln=np.zeros(args.Neval)
    for j in range(args.Neval):
        gg=rollouts[args.Ncal+j]
        if gg.numel()==0: continue
        seq=torch.cat([pid,gg]).unsqueeze(0); T=gg.numel()
        sl=student(seq).logits[0][plen-1:-1]
        with torch.no_grad(): tl=teacher(seq).logits[0][plen-1:-1]
        lps=F.log_softmax(sl.float(),-1); lpt=F.log_softmax(tl.float(),-1)
        ct=((lps.exp())*(lps-lpt)).sum(-1)                       # (T,) carries grad
        logpi=lps.gather(-1,gg.unsqueeze(-1)).squeeze(-1)        # (T,) carries grad
        with torch.no_grad():
            ctd=ct.detach().cpu().numpy(); G=np.cumsum(ctd[::-1])[::-1].copy()
            Gt=torch.tensor(G,device=dev,dtype=torch.float32)
            Vt_r=torch.tensor(Vt[:T],device=dev,dtype=torch.float32)
        C=float(ctd.sum()); Cval[j]=C; ln[j]=T
        # b1 local
        student.zero_grad(set_to_none=True); ct.sum().backward(retain_graph=True); E["local"][j]=sketch(gvec()).cpu().numpy()
        # b2 unit score
        student.zero_grad(set_to_none=True); logpi.sum().backward(retain_graph=True); E["unit"][j]=sketch(gvec()).cpu().numpy()
        # b3 rtg score
        student.zero_grad(set_to_none=True); (Gt*logpi).sum().backward(retain_graph=True); E["rtg"][j]=sketch(gvec()).cpu().numpy()
        # b4 value score
        student.zero_grad(set_to_none=True); ((Gt-Vt_r)*logpi).sum().backward(); E["val"][j]=sketch(gvec()).cpu().numpy()
    np.savez(os.path.join(args.out,f"est_{args.tag}_p{pi}.npz"),
             loc=E["local"],unit=E["unit"],rtg=E["rtg"],val=E["val"],Cval=Cval,length=ln)
    log(f"[{args.tag}] p{pi} done meanC={Cval.mean():.2f} meanlen={ln[ln>0].mean() if (ln>0).any() else 0:.0f} eta={(time.time()-t0)/(my.index(pi)+1)*(len(my)-my.index(pi)-1)/60:.1f}m")
log(f"shard {args.shard} done")
