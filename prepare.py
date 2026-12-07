import argparse
import json
import re
from pathlib import Path

from verify import numeric

SYSTEM = "You solve grade school math word problems."
INSTRUCTION = (
    "\nShow your calculation briefly. On the last line put exactly "
    "<answer>NUMBER</answer>, with no unit."
)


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


def convert(example, split, supervision=False):
    reasoning, solution = example["answer"].rsplit("####", 1)
    solution = solution.strip()
    if numeric(solution) is None:
        raise ValueError(f"Unexpected GSM8K target {solution!r}")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": example["question"] + INSTRUCTION},
    ]
    if supervision:
        reasoning = re.sub(r"<<[^<>]*>>", "", reasoning).strip()
        messages.append({"role": "assistant", "content": f"{reasoning}\n<answer>{solution}</answer>"})
        return {"messages": messages}
    row_id = f"{split}-{example['source_id']}"
    return {"messages": messages, "solution": solution, "id": row_id}


def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", help="Optional Hugging Face dataset commit")
    parser.add_argument("--source-dir", type=Path, help="Original GSM8K train.jsonl and test.jsonl")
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
    partitions = {
        "sft": train.select(range(0, 1600)),
        "rollout": train.select(range(1600, 2800)),
        "rm_mine": train.select(range(2800, 3440)),
        "rm_dev": train.select(range(3440, 3600)),
        "dev": train.select(range(3600, 3800)),
        "test": test,
    }
    for split, rows in partitions.items():
        source = "test" if split == "test" else "train"
        write_jsonl(f"data/{split}.jsonl", (convert(row, source, split == "sft") for row in rows))
        print(f"{split}: {len(rows)}")
    ppo_rows = read_jsonl("data/rollout.jsonl")[:128]
    write_jsonl("data/ppo.jsonl", ({"messages": row["messages"]} for row in ppo_rows))


if __name__ == "__main__":
    main()
