import json
from pathlib import Path
from statistics import mean

from compare import load_scores, paired_delta
from prepare import read_jsonl
from verify import inspect

ROOT = Path("grpo-v2")


def training(name):
    run = ROOT / f"train-{name}"
    attempts = read_jsonl(ROOT / f"train-{name}.scored.jsonl")
    logs = read_jsonl(run / "logging.jsonl")
    last = next(row for row in reversed(logs) if "train_runtime" in row)
    group_stats = [row["frac_reward_zero_std"] for row in logs if "frac_reward_zero_std" in row]
    return {
        "optimizer_steps": last["global_step/max_steps"],
        "seconds": last["train_runtime"],
        "attempted_completions": sum(row["scored"] for row in attempts),
        "identical_reward_group_rate_before_selection": sum(row["same_reward_groups"] for row in attempts)
        / (sum(row["scored"] for row in attempts) / 4),
        "mean_identical_reward_group_rate_after_selection": mean(group_stats),
    }


def evaluation(name, split):
    metrics = json.loads((ROOT / f"{name}.{split}.metrics.json").read_text())
    predictions = read_jsonl(ROOT / f"{name}.{split}.jsonl")
    metrics["parseable_rate"] = sum(
        inspect(row["completions"][0]["text"])[0] is not None for row in predictions
    ) / len(predictions)
    return metrics


def main():
    result = {
        "training": {name: training(name) for name in ("uniform", "dynamic")},
        "evaluations": {
            name: {split: evaluation(name, split) for split in ("dev", "holdout")}
            for name in ("sft", "uniform", "dynamic")
        },
        "holdout_comparisons": {},
    }
    for before, after in (("sft", "uniform"), ("sft", "dynamic"), ("uniform", "dynamic")):
        count, delta, lo, hi = paired_delta(
            load_scores(ROOT / f"{before}.holdout.jsonl"), load_scores(ROOT / f"{after}.holdout.jsonl")
        )
        result["holdout_comparisons"][f"{before}_to_{after}"] = {
            "n": count, "accuracy_delta_pp": delta * 100, "paired_95_ci_pp": [lo * 100, hi * 100],
        }
    output = ROOT / "summary.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    print(output.read_text())


if __name__ == "__main__":
    main()
