"""
C2 — Dump N=128 rollouts x multi-estimator sketched gradients, on 2 checkpoints.

Addresses the review's core objection: measure the ACTUAL vOPD estimator, not just
the local full-KL semi-gradient. Uses CountSketch LINEARITY to get 3 estimators from
2 backward passes per rollout:

  z_kl  = sketch( d/dtheta  sum_t KL(pi||q)[h_t] )      # local reverse-KL semi-grad (E1)
  z_sf  = sketch( d/dtheta  sum_t log pi(y_t|h_t) )     # unit score-function grad
  Cval  = sum_t c_t   where c_t = KL(pi(.|h_t)||q(.|h_t))  (per-token reverse-KL cost)

Then (linearity of sketch):
  E1 local-KL     :  z_kl
  E2 vanilla OPD  :  z_kl + (Cval)         * z_sf     # adds REINFORCE score term (keeps token-sampling noise)
  E3 vOPD residual:  z_kl + (Cval - b_LOO) * z_sf     # leave-one-out control variate over the group

b_LOO is the per-prompt leave-one-out mean of Cval (RLOO baseline) => unbiased, lower var.
We store z_kl, z_sf, Cval per rollout; estimators are composed offline in C3.

24 prompts x 128 rollouts x {init, mid} checkpoints. Sharded across GPUs by --shard/--nshard.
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
ap.add_argument("--ckpt", default="", help="LoRA adapter dir for mid checkpoint; empty=init(fresh LoRA)")
ap.add_argument("--tag", required=True)          # init | mid
ap.add_argument("--P", type=int, default=24)
ap.add_argument("--N", type=int, default=128)
ap.add_argument("--d_sketch", type=int, default=512)
ap.add_argument("--max_new", type=int, default=320)
ap.add_argument("--gen_bs", type=int, default=64)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--out", default="/jizhicfs/karonhe/opd_demo_test/gateC_out")
args=ap.parse_args()
dev="cuda"; os.makedirs(args.out, exist_ok=True)

tok=AutoTokenizer.from_pretrained(STU); tok.pad_token=tok.pad_token or tok.eos_token; tok.padding_side="left"
base=AutoModelForCausalLM.from_pretrained(STU,dtype=torch.bfloat16).to(dev)
if args.ckpt:
    student=PeftModel.from_pretrained(base, args.ckpt, is_trainable=True)
    log(f"loaded LoRA checkpoint {args.ckpt}")
else:
    student=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
    log("init: fresh LoRA (all-zero B => matches Gate0 init)")
student.eval()
lp=[p for _,p in student.named_parameters() if p.requires_grad]; dfull=sum(p.numel() for p in lp)
teacher=AutoModelForCausalLM.from_pretrained(TEA,dtype=torch.bfloat16).to(dev); teacher.eval()
log(f"dfull={dfull}")

# CountSketch (same seed as Gate0/1 for comparability)
g=torch.Generator().manual_seed(0)
H=torch.randint(0,args.d_sketch,(dfull,),generator=g).to(dev)
S=(torch.randint(0,2,(dfull,),generator=g)*2-1).float().to(dev)
def sketch(vec):
    o=torch.zeros(args.d_sketch,device=vec.device); o.index_add_(0,H,vec*S); return o

rows=[json.loads(l) for l in open(DATA)][:2000]; random.Random(0).shuffle(rows); rows=rows[:args.P]
def chat_ids(q):
    t=tok.apply_chat_template([{"role":"user","content":q+"\nPlease reason step by step, and put the final answer after '####'."}],add_generation_prompt=True,tokenize=False)
    return tok(t,return_tensors="pt").input_ids[0].to(dev)
def gold_of(a): return a.split("####")[-1].strip().replace(",","") if "####" in a else None

my=list(range(args.shard,args.P,args.nshard))
log(f"shard {args.shard}/{args.nshard} prompts {my}")
t0=time.time()
for pi in my:
    q=rows[pi]["question"]; gold=gold_of(rows[pi]["answer"])
    pid=chat_ids(q); plen=pid.shape[0]
    # generate N rollouts
    rollouts=[]
    with torch.no_grad():
        for s in range(0,args.N,args.gen_bs):
            n=min(args.gen_bs,args.N-s)
            out=student.generate(pid.unsqueeze(0).repeat(n,1),attention_mask=torch.ones(n,plen,device=dev),
                do_sample=True,temperature=1.0,top_p=1.0,top_k=0,max_new_tokens=args.max_new,pad_token_id=tok.pad_token_id)
            for r in range(n):
                gg=out[r,plen:]; eos=(gg==tok.eos_token_id).nonzero()
                if len(eos): gg=gg[:eos[0,0]+1]
                rollouts.append(gg)
    Zkl=np.zeros((args.N,args.d_sketch),dtype=np.float32)
    Zsf=np.zeros((args.N,args.d_sketch),dtype=np.float32)
    Cval=np.zeros(args.N,dtype=np.float64); corr=np.zeros(args.N); ln=np.zeros(args.N)
    ent=np.zeros(args.N); lp_sum=np.zeros(args.N); kl_tot=np.zeros(args.N)
    for ri,gg in enumerate(rollouts):
        if gg.numel()==0: continue
        seq=torch.cat([pid,gg]).unsqueeze(0); T=gg.numel()
        # pass 1: local KL semi-grad
        student.zero_grad(set_to_none=True)
        sl=student(seq).logits[0][plen-1:-1]
        with torch.no_grad(): tl=teacher(seq).logits[0][plen-1:-1]
        lps=F.log_softmax(sl.float(),-1); lpt=F.log_softmax(tl.float(),-1)
        ps=lps.exp()
        ct=(ps*(lps-lpt)).sum(-1)               # (T,) per-token reverse KL cost
        (ct.sum()).backward()
        Zkl[ri]=sketch(torch.cat([p.grad.reshape(-1).float() for p in lp])).cpu().numpy()
        Cval[ri]=float(ct.sum().detach())
        # observable diagnostics
        toklp=lps.gather(-1, gg.unsqueeze(-1)).squeeze(-1)   # log pi(y_t|h_t)
        lp_sum[ri]=float(toklp.sum().detach())
        ent[ri]=float((-(ps*lps).sum(-1)).mean().detach())
        kl_tot[ri]=float(ct.sum().detach())
        # pass 2: score-function grad  sum_t log pi(y_t|h_t)
        student.zero_grad(set_to_none=True)
        sl2=student(seq).logits[0][plen-1:-1]
        lps2=F.log_softmax(sl2.float(),-1)
        sf=lps2.gather(-1, gg.unsqueeze(-1)).squeeze(-1).sum()
        sf.backward()
        Zsf[ri]=sketch(torch.cat([p.grad.reshape(-1).float() for p in lp])).cpu().numpy()
        ln[ri]=T
        txt=tok.decode(gg,skip_special_tokens=True)
        import re; nums=re.findall(r"-?\d[\d,]*\.?\d*",txt.replace(",",""))
        pred=nums[-1] if nums else None; ok=0
        if gold is not None and pred is not None:
            try: ok=int(abs(float(pred)-float(gold))<1e-4)
            except: ok=0
        corr[ri]=ok
    np.savez(os.path.join(args.out,f"grad_{args.tag}_p{pi}.npz"),
             Zkl=Zkl,Zsf=Zsf,Cval=Cval,correct=corr,length=ln,entropy=ent,logprob=lp_sum,kl_tot=kl_tot)
    log(f"[{args.tag}] prompt {pi} done acc={corr.mean():.2f} meanC={Cval.mean():.3f} eta={(time.time()-t0)/(my.index(pi)+1)*(len(my)-my.index(pi)-1)/60:.1f}m")
log(f"shard {args.shard} done")
