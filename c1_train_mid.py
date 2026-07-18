"""
C1 — Train a mid-OPD checkpoint.

Real on-policy distillation: student samples rollouts, teacher gives dense
per-token reverse-KL supervision, LoRA-update the student. Save a partially
distilled checkpoint so Gate C can test whether the coupling signal survives as
the policy sharpens (the review's checkpoint-axis requirement).

Loss (per rollout, on-policy prefixes): mean_t KL( student(.|h_t) || teacher(.|h_t) ).
This is the differentiable local objective; C2 will separately build the
sampled-token / vOPD-residual estimators for the *analysis*.
"""
import os, json, time, random, argparse
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
STU="/jizhicfs/karonhe/models/Qwen/Qwen2___5-0___5B"
TEA="/jizhicfs/karonhe/models/Qwen/Qwen2.5-1.5B-Instruct"
DATA="/jizhicfs/karonhe/exp_reasoning/Qwen2.5-Math-eval/evaluation/data/gsm8k/train.jsonl"

ap=argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--save_at", type=int, default=200)   # save mid checkpoint here
ap.add_argument("--group", type=int, default=8)       # rollouts per prompt per step (B)
ap.add_argument("--prompts_per_step", type=int, default=4)
ap.add_argument("--max_new", type=int, default=320)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--out", default="/jizhicfs/karonhe/opd_demo_test/ckpt_mid")
args=ap.parse_args()
dev="cuda"
os.makedirs(args.out, exist_ok=True)

tok=AutoTokenizer.from_pretrained(STU); tok.pad_token=tok.pad_token or tok.eos_token; tok.padding_side="left"
student=AutoModelForCausalLM.from_pretrained(STU,dtype=torch.bfloat16).to(dev)
student=get_peft_model(student,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
teacher=AutoModelForCausalLM.from_pretrained(TEA,dtype=torch.bfloat16).to(dev); teacher.eval()
for p in teacher.parameters(): p.requires_grad_(False)
opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr)

rows=[json.loads(l) for l in open(DATA)]; random.Random(1).shuffle(rows)
def chat_ids(q):
    t=tok.apply_chat_template([{"role":"user","content":q+"\nPlease reason step by step, and put the final answer after '####'."}],add_generation_prompt=True,tokenize=False)
    return tok(t,return_tensors="pt").input_ids[0].to(dev)

ptr=0; t0=time.time()
for step in range(1, args.steps+1):
    opt.zero_grad(set_to_none=True)
    step_loss=0.0; nseq=0
    for _ in range(args.prompts_per_step):
        q=rows[ptr%len(rows)]["question"]; ptr+=1
        pid=chat_ids(q); plen=pid.shape[0]
        student.eval()
        with torch.no_grad():
            gen=student.generate(pid.unsqueeze(0).repeat(args.group,1),
                attention_mask=torch.ones(args.group,plen,device=dev),
                do_sample=True,temperature=1.0,top_p=1.0,top_k=0,
                max_new_tokens=args.max_new,pad_token_id=tok.pad_token_id)
        student.train()
        for r in range(args.group):
            g=gen[r,plen:]; eos=(g==tok.eos_token_id).nonzero()
            if len(eos): g=g[:eos[0,0]+1]
            if g.numel()==0: continue
            seq=torch.cat([pid,g]).unsqueeze(0)
            sl=student(seq).logits[0][plen-1:-1]
            with torch.no_grad(): tl=teacher(seq).logits[0][plen-1:-1]
            lps=F.log_softmax(sl.float(),-1); lpt=F.log_softmax(tl.float(),-1)
            kl=((lps.exp())*(lps-lpt)).sum(-1).mean()
            (kl/(args.prompts_per_step*args.group)).backward()
            step_loss+=float(kl); nseq+=1
    torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],1.0)
    opt.step()
    if step%10==0 or step==1:
        log(f"step {step}/{args.steps} meanKL={step_loss/max(nseq,1):.4f} eta={(time.time()-t0)/step*(args.steps-step)/60:.1f}m")
    if step==args.save_at:
        student.save_pretrained(args.out); log(f"saved mid checkpoint -> {args.out}")

student.save_pretrained(args.out+"_final")
log(f"done, final -> {args.out}_final")
