import argparse
import json
from pathlib import Path

from prepare import read_jsonl, write_jsonl
from verify import inspect, numeric


def generate(rows, model_path, adapter, batch_size, samples, max_new_tokens, seed):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval().to("cuda")
    # Qwen2.5 ships generation_config defaults (temperature 0.7, top_p 0.8,
    # top_k 20, repetition_penalty 1.1) that generate() would otherwise inherit.
    # Every evaluation must run with an explicit, recorded configuration.
    generation = {
        "do_sample": samples > 1,
        "num_return_sequences": samples,
        "repetition_penalty": 1.0,
    }
    if samples > 1:
        generation.update(temperature=0.9, top_p=0.95, top_k=0)
    else:
        generation.update(temperature=1.0, top_p=1.0, top_k=0)
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
                for row in batch
            ]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            tokens = model.generate(
                **inputs, **generation, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id
            )[:, inputs.input_ids.shape[1] :].cpu()
            outputs = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            eos_ids = model.generation_config.eos_token_id
            eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or ())
            for index, row in enumerate(batch):
                offset = index * samples
                completions = []
                for i in range(offset, offset + samples):
                    first_eos = next((j for j, token in enumerate(tokens[i].tolist()) if token in eos_ids), None)
                    length = first_eos if first_eos is not None else len(tokens[i])
                    completions.append({
                        "text": outputs[i], "tokens": length, "reached_limit": first_eos is None,
                    })
                yield {
                    "id": row["id"], "messages": row["messages"], "solution": row["solution"],
                    "completions": completions,
                    "generation": dict(generation, max_new_tokens=max_new_tokens, seed=seed),
                }


def mine(rows):
    for row in rows:
        target = numeric(row["solution"])
        correct, incorrect = [], []
        for candidate in row["completions"]:
            value, strict, _ = inspect(candidate["text"])
            if not strict or value is None:
                continue
            bucket = correct if value == target else incorrect
            bucket.append(candidate)
        plausible_pairs = [
            (good, bad)
            for good in correct
            for bad in incorrect
            if min(good["tokens"], bad["tokens"]) >= 0.65 * max(good["tokens"], bad["tokens"])
        ]
        if not plausible_pairs:
            continue
        good, bad = min(plausible_pairs, key=lambda pair: abs(pair[0]["tokens"] - pair[1]["tokens"]))
        yield {
            "messages": row["messages"] + [{"role": "assistant", "content": good["text"]}],
            "rejected_response": bad["text"],
        }


def eval_summary(rows, max_new_tokens):
    count = len(rows)
    if not count or any(len(row["completions"]) != 1 for row in rows):
        raise ValueError("Evaluation requires exactly one completion per question")
    correct = strict = duplicate = total_tokens = at_cap = 0
    for row in rows:
        completion = row["completions"][0]
        value, has_format, has_duplicates = inspect(completion["text"])
        correct += value == numeric(row["solution"])
        strict += has_format
        duplicate += has_duplicates
        total_tokens += completion["tokens"]
        at_cap += completion["reached_limit"]
    return dict(
        n=count, numeric_accuracy=correct / count, strict_format_rate=strict / count,
        duplicate_answer_rate=duplicate / count, mean_new_tokens=total_tokens / count,
        generation_cap_rate=at_cap / count, max_new_tokens=max_new_tokens,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["eval", "mine"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = read_jsonl(args.input)[:args.limit]
    samples = args.samples if args.samples is not None else (4 if args.mode == "mine" else 1)
    if args.batch < 1 or args.tokens < 1 or (args.mode == "eval" and samples != 1):
        parser.error("Use a positive batch/token limit and exactly one sample in eval mode")
    if args.mode == "mine" and samples < 2:
        parser.error("Mining requires two or more samples per question")
    if not rows:
        parser.error("Input is empty")
    for path in (args.output, args.output.with_suffix(".rollouts.jsonl"), args.output.with_suffix(".metrics.json")):
        if path.exists():
            parser.error(f"Output exists: {path}")
    generations = list(generate(rows, args.model, args.adapter, args.batch, samples, args.tokens, args.seed))
    if args.mode == "mine":
        write_jsonl(args.output.with_suffix(".rollouts.jsonl"), generations)
        pairs = list(mine(generations))
        write_jsonl(args.output, pairs)
        print(f"{len(pairs)} preference pairs from {len(rows)} questions")
    else:
        write_jsonl(args.output, generations)
        metrics = eval_summary(generations, args.tokens)
        args.output.with_suffix(".metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
