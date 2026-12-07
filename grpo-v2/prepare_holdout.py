from pathlib import Path

from datasets import load_dataset
from prepare import convert, read_jsonl, write_jsonl


def main():
    source = load_dataset("json", data_files="assets/gsm8k/train.jsonl", split="train")
    source = source.add_column("source_id", list(range(len(source)))).shuffle(seed=42)
    if len(source) != 7473:
        raise ValueError(f"Unexpected GSM8K train size {len(source)}")
    # Verify the source revision, ordering and seed against the original split.
    rollout_ids = [f"train-{i}" for i in source.select(range(1600, 2800))["source_id"]]
    saved_ids = [row["id"] for row in read_jsonl("data/rollout.jsonl")]
    if rollout_ids != saved_ids:
        raise ValueError("The source dataset does not reproduce the original rollout split")
    holdout = [convert(row, "train") for row in source.select(range(3800, 4800))]
    used = {row["id"] for split in ("rollout", "rm_mine", "rm_dev", "dev", "test")
            for row in read_jsonl(f"data/{split}.jsonl")}
    if used.intersection(row["id"] for row in holdout):
        raise ValueError("Holdout overlaps an existing split")
    output = Path("grpo-v2/holdout.jsonl")
    write_jsonl(output, holdout)
    print(f"Frozen holdout: {len(holdout)} questions in {output}")


if __name__ == "__main__":
    main()
