"""No-update probe: is a rollout's saved `output.scores` already temperature-scaled?

transformers 4.57.6 stores `next_token_scores` (generation/utils.py:2810), i.e. the
logits *after* TemperatureLogitsWarper and top-p, so TRL's old_logprobs already
carry 1/T and dividing by temperature again in `ppo_trainer.py` would be a double
scaling.  Run this in float32 so the only remaining difference is the scaling.

Measured on Qwen2.5-1.5B-Instruct, one sequence, 12 new tokens:
  T=1.0, rep_pen=1.0  scores vs raw        -> 2e-6
  T=0.9, rep_pen=1.0  scores vs raw/0.9    -> 2e-6   (vs raw: 0.041)
  T=0.9, rep_pen=1.1  scores vs raw/0.9    -> 0.17   (repetition penalty leaks in)

The last line is the real PPO defect: Qwen's generation_config carries
repetition_penalty=1.1, which the sampling path applies and the teacher-forced
reference/new forward does not.  Fix the generation config, not the TRL source.
"""
import json, torchfrom transformers import AutoModelForCausalLM, AutoTokenizer
M="assets/Qwen2.5-1.5B-Instruct"
tok=AutoTokenizer.from_pretrained(M)
# float32: removes bf16 logit noise, so the only remaining difference is the temperature scaling
model=AutoModelForCausalLM.from_pretrained(M,dtype=torch.float32,attn_implementation="sdpa").cuda().eval()
row=json.loads(open("data/ppo-smoke.jsonl").readline())
text=tok.apply_chat_template([{"role":"user","content":row["messages"][-1]["content"]}],tokenize=False,add_generation_prompt=True)
ids=tok(text,return_tensors="pt").to("cuda"); P=ids["input_ids"].shape[1]
for temp, tp, rp in [(1.0,1.0,1.0),(0.9,1.0,1.0),(0.9,0.9,1.0),(0.9,1.0,1.1)]:
    torch.manual_seed(0)
    out=model.generate(**ids,max_new_tokens=12,do_sample=True,temperature=temp,top_p=tp,top_k=0,repetition_penalty=rp,
                       return_dict_in_generate=True,output_scores=True,pad_token_id=tok.eos_token_id)
    gen=out.sequences[:,P:]; scores=torch.stack(out.scores,1).float()
    raw=model(torch.cat([ids["input_ids"],gen],1)).logits[:,P-1:P-1+gen.shape[1]].float()
    picked=gen.unsqueeze(-1)
    ref=torch.log_softmax(scores,-1).gather(-1,picked).squeeze(-1)
    print(f"\n=== T={temp} top_p={tp} rep_pen={rp} ===")
    for name,cand in [("raw",raw),(f"raw/{temp}",raw/temp),(f"raw/{temp}^2",raw/temp**2)]:
        d=(torch.log_softmax(cand,-1).gather(-1,picked).squeeze(-1)-ref)
        print(f"  {name:14s} mean|dlogp|={d.abs().mean():.6f}  mean(d)={d.mean():+.6f}  max|d|={d.abs().max():.5f}")
