"""
Gate 0 — Within-prompt variance ceiling for GOC-OPD.

Question answered: even if within-prompt rollout covariance were driven to zero
by a perfect coupling, how much of the REAL OPD batch-gradient variance could
that remove? That fraction is C_within, computed at the (P,B) you actually train
with. If C_within is small, the whole coupling direction is dead on arrival.

Method (faithful to OPD):
  - student = Qwen2.5-0.5B (base) + LoRA (rank 16)
  - teacher = Qwen2.5-1.5B-Instruct (frozen, same tokenizer)
  - for each of P prompts, sample B_gen on-policy rollouts from the student
  - per-rollout OPD gradient g_i = d/dtheta [ mean_t KL( student(.|y_<t) || teacher(.|y_<t) ) ]
    (reverse KL, on-policy prefixes — the differentiable distillation gradient)
  - sketch g_i -> z_i in R^d via CountSketch (trace-preserving in expectation)
  - decompose:  tr Var(ghat) = (1/P) tr Var_x(mu_x) + (1/(PB)) E_x tr Sigma_x
  - C_within(B) = [E tr Sigma / B] / [ Var_x(mu_x) + E tr Sigma / B ]   (debiased)

Outputs: JSON with C_within vs B (with hierarchical-bootstrap CI), per difficulty
stratum, plus a variance-decomposition figure.
"""
import os, json, math, time, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

torch.set_grad_enabled(True)

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

# ---------------- CountSketch (fixed, seeded) ----------------
class CountSketch:
    def __init__(self, d_in, d_out, seed=0, device="cpu"):
        g = torch.Generator().manual_seed(seed)
        self.h = torch.randint(0, d_out, (d_in,), generator=g)          # bucket
        self.s = (torch.randint(0, 2, (d_in,), generator=g) * 2 - 1).float()  # sign
        self.d_out = d_out
        self.h = self.h.to(device); self.s = self.s.to(device)
    def apply(self, vec):  # vec: (d_in,) on device
        out = torch.zeros(self.d_out, device=vec.device, dtype=vec.dtype)
        out.index_add_(0, self.h, vec * self.s)
        return out

def build_prompts(path, n):
    rows = [json.loads(l) for l in open(path)]
    rows = rows[:2000]
    random.Random(0).shuffle(rows)
    return rows[:n]

def gold_of(ans):
    # gsm8k gold after '####'
    if "####" in ans: return ans.split("####")[-1].strip().replace(",", "")
    return None

def extract_pred(text):
    import re
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
    return nums[-1] if nums else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="/jizhicfs/karonhe/models/Qwen/Qwen2___5-0___5B")
    ap.add_argument("--teacher", default="/jizhicfs/karonhe/models/Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="/jizhicfs/karonhe/exp_reasoning/Qwen2.5-Math-eval/evaluation/data/gsm8k/train.jsonl")
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--B_gen", type=int, default=32)
    ap.add_argument("--d_sketch", type=int, default=512)
    ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--gen_bs", type=int, default=32)
    ap.add_argument("--out", default="/jizhicfs/karonhe/opd_demo_test/gate0_out")
    ap.add_argument("--limit_prompts", type=int, default=0, help="quick smoke test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"

    log(f"loading student {args.student}")
    tok = AutoTokenizer.from_pretrained(args.student)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    student = AutoModelForCausalLM.from_pretrained(args.student, torch_dtype=torch.bfloat16).to(dev)
    lcfg = LoraConfig(r=args.lora_rank, lora_alpha=2*args.lora_rank, lora_dropout=0.0,
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
                      task_type="CAUSAL_LM")
    student = get_peft_model(student, lcfg)
    student.eval()  # deterministic dropout; grads still flow to LoRA
    lora_params = [p for n,p in student.named_parameters() if p.requires_grad]
    d_full = sum(p.numel() for p in lora_params)
    log(f"LoRA trainable params d_full={d_full}")

    log(f"loading teacher {args.teacher}")
    tok_t = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16).to(dev)
    teacher.eval()
    assert teacher.config.vocab_size == student.config.vocab_size, "vocab mismatch teacher/student"

    sketch = CountSketch(d_full, args.d_sketch, seed=0, device=dev)

    prompts = build_prompts(args.data, args.P)
    if args.limit_prompts: prompts = prompts[:args.limit_prompts]
    log(f"{len(prompts)} prompts, B_gen={args.B_gen}")

    def chat_ids(q):
        msgs=[{"role":"user","content": q + "\nPlease reason step by step, and put the final answer after '####'."}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return tok(text, return_tensors="pt").input_ids[0]

    all_Z = []          # (P, B_gen, d)
    all_correct = []    # (P, B_gen)
    all_len = []        # (P, B_gen)
    t0=time.time()
    for pi, row in enumerate(prompts):
        q = row["question"]; gold = gold_of(row["answer"])
        pid = chat_ids(q).to(dev)
        plen = pid.shape[0]
        # ---- generate B_gen rollouts (batched) ----
        rollouts=[]
        with torch.no_grad():
            bs = args.gen_bs
            for s in range(0, args.B_gen, bs):
                n = min(bs, args.B_gen - s)
                batch = pid.unsqueeze(0).repeat(n,1)
                amask = torch.ones_like(batch)
                out = student.generate(batch, attention_mask=amask, do_sample=True, temperature=1.0, top_p=1.0,
                                       top_k=0, max_new_tokens=args.max_new,
                                       pad_token_id=tok.pad_token_id)
                for r in range(n):
                    gen = out[r, plen:]
                    # trim at first eos
                    eos_pos = (gen==tok.eos_token_id).nonzero()
                    if len(eos_pos): gen = gen[:eos_pos[0,0]+1]
                    rollouts.append(gen)
        # ---- per-rollout OPD gradient -> sketch ----
        Z = torch.zeros(args.B_gen, args.d_sketch, device=dev)
        corr=[]; lens=[]
        for ri, gen in enumerate(rollouts):
            if gen.numel()==0:
                corr.append(0); lens.append(0); continue
            seq = torch.cat([pid, gen]).unsqueeze(0)  # (1, L)
            # student logits (with grad), teacher logits (no grad) over rollout positions
            student.zero_grad(set_to_none=True)
            s_out = student(seq).logits[0]            # (L, V)
            with torch.no_grad():
                t_out = teacher(seq).logits[0]
            # positions predicting rollout tokens: indices plen-1 .. L-2 predict tokens plen..L-1
            sl = s_out[plen-1:-1]                      # (T, V)
            tl = t_out[plen-1:-1]
            logp_s = F.log_softmax(sl.float(), -1)
            logp_t = F.log_softmax(tl.float(), -1)
            p_s = logp_s.exp()
            # reverse KL D(student||teacher) per position, mean over T
            kl = (p_s * (logp_s - logp_t)).sum(-1)     # (T,)
            loss = kl.mean()
            loss.backward()
            gvec = torch.cat([p.grad.reshape(-1).float() for p in lora_params])
            Z[ri] = sketch.apply(gvec)
            # correctness / length
            txt = tok.decode(gen, skip_special_tokens=True)
            pred = extract_pred(txt)
            ok = 0
            if gold is not None and pred is not None:
                try: ok = int(abs(float(pred)-float(gold))<1e-4)
                except: ok = int(pred==gold)
            corr.append(ok); lens.append(int(gen.numel()))
        all_Z.append(Z.detach().cpu().numpy())
        all_correct.append(corr + [0]*(args.B_gen-len(corr)))
        all_len.append(lens + [0]*(args.B_gen-len(lens)))
        acc = np.mean(all_correct[-1])
        eta = (time.time()-t0)/(pi+1)*(len(prompts)-pi-1)
        log(f"prompt {pi+1}/{len(prompts)} acc={acc:.2f} meanlen={np.mean([l for l in lens if l]) if any(lens) else 0:.0f} eta={eta/60:.1f}m")

    Z = np.stack(all_Z)                # (P, B_gen, d)
    C = np.array(all_correct)          # (P, B_gen)
    np.savez(os.path.join(args.out,"grads.npz"), Z=Z, correct=C, length=np.array(all_len))
    log(f"saved grads {Z.shape}")

    # ================= variance decomposition =================
    P, Bg, d = Z.shape
    def decomp(idx, Bg_eff):
        """debiased between/within on prompt subset idx, using all Bg_eff rollouts."""
        z = Z[idx][:, :Bg_eff, :]                      # (p, B, d)
        mu = z.mean(1)                                 # (p, d) per-prompt mean
        # unbiased per-prompt within-trace: (1/(B-1)) sum ||z-mu||^2
        within_tr = (((z - mu[:,None,:])**2).sum(-1)).sum(1) / (Bg_eff-1)  # (p,)
        E_trSigma = within_tr.mean()
        mubar = mu.mean(0)
        emp_var_means = ((mu - mubar)**2).sum(-1).mean()          # includes B-noise
        between_var = emp_var_means - E_trSigma / Bg_eff          # debias
        return float(E_trSigma), float(max(between_var, 0.0)), float(emp_var_means)

    def c_within(idx, B_target, Bg_eff=None):
        Bg_eff = Bg_eff or Bg
        E_trSigma, between_var, _ = decomp(idx, Bg_eff)
        w = E_trSigma / B_target
        return w / (between_var + w) if (between_var + w) > 0 else float("nan")

    allidx = np.arange(P)
    results = {"config": vars(args), "P": P, "B_gen": Bg, "d_sketch": d}
    # C_within vs B_target
    Bs = [1,2,4,8,16]
    E_trSigma, between_var, emp = decomp(allidx, Bg)
    results["E_trSigma"] = E_trSigma
    results["between_var_debiased"] = between_var
    results["C_within_vs_B"] = {B: c_within(allidx, B) for B in Bs}

    # hierarchical bootstrap over prompts, CI on C_within at B in {2,8}
    rng = np.random.default_rng(0)
    for Bt in [2,8]:
        vals=[]
        for _ in range(1000):
            bs_idx = rng.integers(0, P, P)
            vals.append(c_within(bs_idx, Bt))
        vals = np.array([v for v in vals if not math.isnan(v)])
        results.setdefault("C_within_CI",{})[Bt] = {
            "mean": float(np.mean(vals)),
            "lo": float(np.percentile(vals,2.5)),
            "hi": float(np.percentile(vals,97.5))}

    # per difficulty stratum (by per-prompt accuracy)
    acc = C[:, :Bg].mean(1)
    strata = {"easy(acc>=0.75)": acc>=0.75,
              "mid(0.25-0.75)": (acc>0.25)&(acc<0.75),
              "hard(acc<=0.25)": acc<=0.25}
    results["strata"]={}
    for name,mask in strata.items():
        idx=np.where(mask)[0]
        if len(idx)>=3:
            results["strata"][name]={"n":int(len(idx)),
                "C_within_B2": c_within(idx,2), "C_within_B8": c_within(idx,8),
                "mean_acc": float(acc[idx].mean())}
        else:
            results["strata"][name]={"n":int(len(idx)),"note":"too few"}

    results["overall_acc"]=float(acc.mean())
    json.dump(results, open(os.path.join(args.out,"gate0_results.json"),"w"), indent=2)
    log("=== C_within vs B ===")
    for B,v in results["C_within_vs_B"].items(): log(f"  B={B}: C_within={v:.3f}")
    log(f"=== CI ===: {results['C_within_CI']}")
    log(f"=== strata ===: {json.dumps(results['strata'],indent=2)}")

    # figure
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        Bt=2
        w=E_trSigma/Bt
        ax[0].bar(["between-prompt\nVar_x(mu_x)","within-prompt\nE trSigma /B"],
                  [between_var, w], color=["#4C72B0","#C44E52"])
        ax[0].set_title(f"Batch-grad variance decomposition (B={Bt})\nC_within={w/(between_var+w):.1%}")
        ax[0].set_ylabel("trace of variance (sketched grad)")
        ax[1].plot(Bs,[results["C_within_vs_B"][b] for b in Bs],"o-")
        ax[1].axhline(0.15,ls="--",c="gray"); ax[1].axhline(0.30,ls="--",c="green")
        ax[1].set_xlabel("B (rollouts per prompt)"); ax[1].set_ylabel("C_within (coupling ceiling)")
        ax[1].set_title("Coupling ceiling vs B\n(dashed: 15% no-go / 30% go)")
        ax[1].set_xscale("log",base=2)
        plt.tight_layout(); plt.savefig(os.path.join(args.out,"fig1_variance_decomp.png"),dpi=130)
        log("saved figure")
    except Exception as e:
        log(f"fig skipped: {e}")

if __name__=="__main__":
    main()
