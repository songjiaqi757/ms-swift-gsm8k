"""Collect every V4 arm's dev/test metrics into results/v4.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_TEST = "runs/v4/base/test.greedy.jsonl"
S3_TEST = "runs/sft_v4_s3.test.jsonl"

ARMS = [
    ("base", "assets/Qwen2.5-1.5B-Instruct", "runs/v4/base/dev.greedy.jsonl", "runs/v4/base/test.greedy.jsonl"),
    ("sft_ref_3600", "runs/sft_v4_ref-merged", "runs/sft_v4_ref.dev.jsonl", "runs/sft_v4_ref.test.jsonl"),
    ("sft_selfrft_3429", "runs/sft_v4_s2-merged", "runs/sft_v4_s2.dev.jsonl", "runs/sft_v4_s2.test.jsonl"),
    ("sft_mixed_3600", "runs/sft_v4_s3-merged", "runs/sft_v4_s3.dev.jsonl", "runs/sft_v4_s3.test.jsonl"),
    ("grpo_g8_50", "runs/grpo_v4_g8-merged", "runs/grpo_v4_g8.dev.jsonl", "runs/grpo_v4_g8.test.jsonl"),
    ("grpo_dyn_50", "runs/grpo_v4_dyn-merged", "runs/grpo_v4_dyn.dev.jsonl", "runs/grpo_v4_dyn.test.jsonl"),
    ("sft_lr5e-6_3600", "runs/sft_v4_s4-merged", "runs/sft_v4_s4.dev.jsonl", "runs/sft_v4_s4.test.jsonl"),
    ("ppo_128", "runs/v4/ppo/model/checkpoint-32", "runs/v4/ppo/dev.jsonl", "runs/v4/ppo/test.jsonl"),
]

COMPARISONS = [
    ("sft_selfrft_3429", "base", "runs/sft_v4_s2.test.jsonl", BASE_TEST),
    ("sft_mixed_3600", "base", "runs/sft_v4_s3.test.jsonl", BASE_TEST),
    ("grpo_g8_50", "sft_mixed_3600", "runs/grpo_v4_g8.test.jsonl", S3_TEST),
    ("grpo_dyn_50", "sft_mixed_3600", "runs/grpo_v4_dyn.test.jsonl", S3_TEST),
    ("ppo_128", "sft_mixed_3600", "runs/v4/ppo/test.jsonl", S3_TEST),
    ("ppo_128", "base", "runs/v4/ppo/test.jsonl", BASE_TEST),
]


import metrics as M


def metrics(path, policy):
    if not Path(path).exists():
        return None
    try:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in M.summary(path, policy).items()}
    except SystemExit as exc:
        return {"error": str(exc)[:200]}


rows = []
for name, model, dev, test in ARMS:
    row = {"name": name, "model": model}
    for split, path in (("dev", dev), ("test", test)):
        for policy in ("lenient", "conservative"):
            row[f"{split}_{policy}"] = metrics(path, policy)
    rows.append(row)
    print(name, "dev_lenient", (row["dev_lenient"] or {}).get("overall"), "test_lenient", (row["test_lenient"] or {}).get("overall"))

paired = []
for name, ref, path, ref_path in COMPARISONS:
    entry = {"arm": name, "against": ref}
    for policy in ("lenient", "conservative"):
        try:
            n, delta, lo, hi = M.paired(ref_path, path, policy)
            entry[policy] = {"n": n, "delta_pp": round(delta * 100, 2),
                             "ci": [round(lo * 100, 2), round(hi * 100, 2)]}
        except SystemExit as exc:
            entry[policy] = {"error": str(exc)[:160]}
    paired.append(entry)
    print(name, "vs", ref, entry["lenient"])

Path("results/v4.json").write_text(json.dumps({"protocol": {
    "prompt": "step-by-step + final <answer>NUMBER</answer> line",
    "decoding": "greedy, max_new_tokens 512, repetition_penalty 1.0, top_k 0",
    "extractor": "verify.py tiers tag>boxed>cue>tail>(last=lenient only)",
    "splits": "data/v4/split_manifest.json",
}, "arms": rows, "paired": paired}, indent=1), encoding="utf-8")
print("wrote results/v4.json")
