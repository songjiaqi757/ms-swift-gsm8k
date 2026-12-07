"""Build GSM8K splits for SFT / GRPO / RM / evaluation.

Two profiles:

``v1``  the original paper split (SFT 1600, kept for reproducing the first runs)
``v2``  a larger SFT pool that *extends* v1's ranges instead of reshuffling, so
        dev/test/rollout/RM items keep their identity across experiments:

        sft      0     .. 1600    + 3800 .. 6200  (= 4000)   or .. 7200 (= 5000)
        sft_val  7200  .. 7473                                (273, never trained)
        rollout  1600  .. 2800
        rm_mine  2800  .. 3440
        rm_dev   3440  .. 3600
        dev      3600  .. 3800
        test     official 1319

``--calc`` controls what happens to GSM8K's calculator annotations
``<<16-3-4=9>>9``:

``strip``    delete the whole annotation (the original behaviour)
``restore``  keep the arithmetic and drop the duplicated result:
             ``16-3-4=9``; when the trailing result differs from the ``=``
             right-hand side, both are kept
"""
import hashlib
import json

import argparse
import re
from pathlib import Path

from verify import numeric

SYSTEM = "You solve grade school math word problems."
INSTRUCTION = (
    "\nShow your calculation briefly. On the last line put exactly "
    "<answer>NUMBER</answer>, with no unit."
)
COT_INSTRUCTION = (
    "\nSolve the problem step by step, then on the last line put exactly "
    "<answer>NUMBER</answer>, with no unit."
)

CALC = re.compile(r"<<([^<>]+)>>\s*([+-]?\d[\d,]*(?:\.\d+)?)")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def restore_calculation(match):
    expression = match.group(1).strip()
    result = match.group(2).strip()
    if "=" in expression:
        rhs = expression.rsplit("=", 1)[-1].strip()
        left = numeric(rhs)
        right = numeric(result)
        if left is not None and right is not None and left == right:
            return expression
    return f"{expression} {result}"


def rewrite_calculations(reasoning, calc):
    if calc == "keep":
        return reasoning
    if calc == "strip":
        # keep the result number that follows the annotation: "48/2 = <<48/2=24>>24"
        # must become "48/2 = 24", not "48/2 = "
        return re.sub(r"<<[^<>]*>>", "", reasoning)
    restored = CALC.sub(restore_calculation, reasoning)
    # annotations whose trailing result is not a plain number
    return re.sub(r"<<([^<>]*)>>", r"\1", restored)


def convert(example, split, supervision=False, calc="restore", instruction=INSTRUCTION):
    reasoning, solution = example["answer"].rsplit("####", 1)
    solution = solution.strip()
    if numeric(solution) is None:
        raise ValueError(f"Unexpected GSM8K target {solution!r}")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": example["question"] + instruction},
    ]
    if supervision:
        reasoning = rewrite_calculations(reasoning, calc).strip()
        messages.append({"role": "assistant", "content": f"{reasoning}\n<answer>{solution}</answer>"})
        return {"messages": messages}
    row_id = f"{split}-{example['source_id']}"
    return {"messages": messages, "solution": solution, "id": row_id}


def partitions_v2(sft_size):
    if sft_size not in (4000, 5000):
        raise ValueError("v2 supports --sft-size 4000 or 5000")
    tail = 6200 if sft_size == 4000 else 7200
    return {
        "sft": [(0, 1600), (3800, tail)],
        "sft_val": [(7200, 7473)],
        "rollout": [(1600, 2800)],
        "rm_mine": [(2800, 3440)],
        "rm_dev": [(3440, 3600)],
        "dev": [(3600, 3800)],
    }


def partitions_v4():
    """Disjoint-on-purpose layout for the V4 run.

    The historical GRPO holdout was [3800, 4800) and the v2 SFT pool trained on
    [3800, 6200), so that holdout can never be used for a model trained on v2
    data again.  v4 keeps [3800, 4800) untouched by every split and rebuilds the
    rest so that SFT, RL, RM and their validation sets are pairwise disjoint.
    """
    return {
        "sft": [(0, 1600), (4800, 6800)],
        "sft_val": [(7200, 7473)],
        "rollout": [(1600, 2800), (6800, 7200)],
        "rm_mine": [(2800, 3440)],
        "rm_dev": [(3440, 3600)],
        "dev": [(3600, 3800)],
    }


def partitions_v1():
    return {
        "sft": [(0, 1600)],
        "rollout": [(1600, 2800)],
        "rm_mine": [(2800, 3440)],
        "rm_dev": [(3440, 3600)],
        "dev": [(3600, 3800)],
    }


def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", help="Optional Hugging Face dataset commit")
    parser.add_argument("--source-dir", type=Path, help="Original GSM8K train.jsonl and test.jsonl")
    parser.add_argument("--profile", choices=["v1", "v2", "v4"], default="v4")
    parser.add_argument("--calc", choices=["strip", "restore", "keep"], default="strip")
    parser.add_argument("--sft-size", type=int, default=4000)
    parser.add_argument("--instruction", choices=["brief", "cot"], default="brief")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    if args.source_dir:
        data = load_dataset(
            "json", data_files={split: str(args.source_dir / f"{split}.jsonl") for split in ("train", "test")}
        )
    else:
        data = load_dataset("openai/gsm8k", "main", revision=args.revision)
    if (len(data["train"]), len(data["test"])) != (7473, 1319):
        raise ValueError("Expected 7,473 GSM8K train and 1,319 test examples")
    train = data["train"].add_column("source_id", list(range(len(data["train"])))).shuffle(seed=args.seed)
    test = data["test"].add_column("source_id", list(range(len(data["test"]))))
    if args.profile == "v4":
        plan = partitions_v4()
    elif args.profile == "v2":
        plan = partitions_v2(args.sft_size)
    else:
        plan = partitions_v1()
    plan["test"] = None
    instruction = COT_INSTRUCTION if args.instruction == "cot" else INSTRUCTION

    manifest = {
        "profile": args.profile, "seed": args.seed, "calc": args.calc,
        "instruction": args.instruction, "splits": {},
        "isolated": {"holdout": {"ranges": [[3800, 4800]], "reason": "historical GRPO holdout, never trainable"}},
    }
    if args.profile == "v4":
        manifest["isolated"]["holdout"]["count"] = 1000

    for split, ranges in plan.items():
        rows = test if ranges is None else train.select(
            [i for lo, hi in ranges for i in range(lo, hi)]
        )
        source = "test" if ranges is None else "train"
        write_jsonl(
            args.out_dir / f"{split}.jsonl",
            (
                convert(row, source, split in ("sft", "sft_val"), calc=args.calc, instruction=instruction)
                for row in rows
            ),
        )
        ids = list(rows["source_id"])
        manifest["splits"][split] = {
            "count": len(ids),
            "source": source,
            "ranges": ranges,
            "source_ids": ids,
            "sha256_questions": hashlib.sha256(
                "\n".join(rows["question"]).encode()
            ).hexdigest(),
        }
        print(f"{split}: {len(rows)}")

    # every split must be pairwise disjoint
    seen = {}
    for split, info in manifest["splits"].items():
        if split == "test":       # official test split has its own id space
            continue
        for source_id in info["source_ids"]:
            if source_id in seen:
                raise SystemExit(f"leak: source_id {source_id} in {seen[source_id]} and {split}")
            seen[source_id] = split
    manifest["total_covered"] = len(seen)
    manifest["train_unused"] = sorted(set(range(7473)) - set(seen))
    (args.out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )
    print("manifest: split_manifest.json, covered", len(seen))

    ppo_rows = read_jsonl(args.out_dir / "rollout.jsonl")[:128]
    write_jsonl(args.out_dir / "ppo.jsonl", ({"messages": row["messages"]} for row in ppo_rows))
    write_jsonl(args.out_dir / "ppo-smoke.jsonl", ({"messages": row["messages"]} for row in ppo_rows[:16]))


if __name__ == "__main__":
    main()
