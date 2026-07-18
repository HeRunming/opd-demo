"""
C5 — Horizon / Multilevel dump: nested-horizon sketched OPD gradients.

For each rollout (generated once to full length T), compute the sketched gradient at
several truncation horizons H in HGRID, on the SAME trajectory (nested), for the causal
RTG estimator:
    G_H = sum_{t<=H} grad c_t  +  sum_{t<=H} G_t^{(H)} grad logpi(y_t|h_t),
    G_t^{(H)} = sum_{t<=k<=H} c_k   (return-to-go truncated at H).
Also the local-KL estimator G_H^local = sum_{t<=H} grad c_t.

Stored per rollout: z[ell] = sketch(G_{H_ell})  for both estimators, plus:
  - per-horizon observable features: mean/last entropy, teacher-student KL, top-k overlap,
    student logprob sum, horizon length, actual token count reached.
  - horizon costs (token counts to that horizon) for the cost model.

Multilevel increments Delta z_ell = z[ell]-z[ell-1] are formed offline in the analyzer.
Because all horizons share ONE trajectory, the telescoping sum is exact => unbiased.

24 prompts x 64 rollouts x {init, mid}. Sharded by --shard/--nshard.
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
ap.add_argument("--P", type=int, default=24); ap.add_argument("--N", type=int, default=64)
ap.add_argument("--d_sketch", type=int, default=512); ap.add_argument("--max_new", type=int, default=320)
ap.add_argument("--gen_bs", type=int, default=32)
ap.add_argument("--hgrid", default="32,64,128,256,320")
ap.add_argument("--topk", type=int, default=20)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--out", default="/jizhicfs/karonhe/opd_demo_test/gateH_out")
args=ap.parse_args(); dev="cuda"; os.makedirs(args.out, exist_ok=True)
HGRID=[int(x) for x in args.hgrid.split(",")]; L=len(HGRID)

tok=AutoTokenizer.from_pretrained(STU); tok.pad_token=tok.pad_token or tok.eos_token; tok.padding_side="left"
bmodel=AutoModelForCausalLM.from_pretrained(STU,dtype=torch.bfloat16).to(dev)
if args.ckpt:
    student=PeftModel.from_pretrained(bmodel,args.ckpt,is_trainable=True); log(f"loaded {args.ckpt}")
else:
    student=get_peft_model(bmodel,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,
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

my=list(range(args.shard,args.P,args.nshard)); log(f"shard {args.shard}/{args.nshard} prompts {my} hgrid {HGRID}")
t0=time.time()
for pi in my:
    q=rows[pi]["question"]; pid=chat_ids(q); plen=pid.shape[0]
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
    Zrtg=np.zeros((args.N,L,args.d_sketch),np.float32)
    Zloc=np.zeros((args.N,L,args.d_sketch),np.float32)
    reached=np.zeros((args.N,L)); feat={k:np.zeros((args.N,L)) for k in ["ent_mean","ent_last","kl_mean","overlap","logprob","toklen"]}
    for j,gg in enumerate(rollouts):
        if gg.numel()==0: continue
        seq=torch.cat([pid,gg]).unsqueeze(0); T=gg.numel()
        sl=student(seq).logits[0][plen-1:-1]                       # (T,V) grad
        with torch.no_grad(): tl=teacher(seq).logits[0][plen-1:-1]
        lps=F.log_softmax(sl.float(),-1); lpt=F.log_softmax(tl.float(),-1)
        ps=lps.exp()
        ct=(ps*(lps-lpt)).sum(-1)                                  # (T,) grad-carrying reverse KL
        logpi=lps.gather(-1,gg.unsqueeze(-1)).squeeze(-1)          # (T,) grad-carrying
        with torch.no_grad():
            ent=(-(ps*lps).sum(-1))                                # (T,)
            klt=ct.detach()                                        # per-token KL (teacher-student)
            topk_s=torch.topk(lps,args.topk,-1).indices; topk_t=torch.topk(lpt,args.topk,-1).indices
            # top-k overlap per token
            ov=torch.zeros(T,device=dev)
            for t in range(T):
                ov[t]=len(np.intersect1d(topk_s[t].cpu().numpy(),topk_t[t].cpu().numpy()))/args.topk
        for li,Hh in enumerate(HGRID):
            h=min(Hh,T); reached[j,li]=h
            ct_h=ct[:h]; logpi_h=logpi[:h]
            with torch.no_grad():
                cd=ct_h.detach().cpu().numpy()
                # EXCLUSIVE-future return-to-go: G_t^+ = sum_{k>t} c_k (y_t cannot affect c_t,
                # which is fixed by prefix h_t). Removes a zero-mean variance-inflating self term.
                Gincl=np.cumsum(cd[::-1])[::-1]            # sum_{k>=t}
                Gplus=(Gincl - cd).copy()                 # sum_{k>t}
                Gt=torch.tensor(Gplus,device=dev,dtype=torch.float32)
            # local part: grad sum c_t
            student.zero_grad(set_to_none=True); ct_h.sum().backward(retain_graph=True)
            gloc=gvec(); Zloc[j,li]=sketch(gloc).cpu().numpy()
            # rtg score part
            student.zero_grad(set_to_none=True); (Gt*logpi_h).sum().backward(retain_graph=True)
            grtg_score=gvec()
            Zrtg[j,li]=sketch(gloc+grtg_score).cpu().numpy()
            # features at horizon h
            feat["ent_mean"][j,li]=float(ent[:h].mean()); feat["ent_last"][j,li]=float(ent[h-1])
            feat["kl_mean"][j,li]=float(klt[:h].mean()); feat["overlap"][j,li]=float(ov[:h].mean())
            feat["logprob"][j,li]=float(logpi_h.detach().sum()); feat["toklen"][j,li]=h
        del sl, lps, ct, logpi
    np.savez(os.path.join(args.out,f"hz_{args.tag}_p{pi}.npz"),
             Zrtg=Zrtg,Zloc=Zloc,reached=reached,hgrid=np.array(HGRID),**{f"feat_{k}":v for k,v in feat.items()})
    log(f"[{args.tag}] p{pi} done meanT={reached[:,-1].mean():.0f} eta={(time.time()-t0)/(my.index(pi)+1)*(len(my)-my.index(pi)-1)/60:.1f}m")
log(f"shard {args.shard} done")
