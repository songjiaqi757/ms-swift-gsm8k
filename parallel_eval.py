import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from generate import eval_summary
from prepare import read_jsonl, write_jsonl


def evaluate(rows, input_path, output, model, adapter, batch, tokens, seed, gpus):
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Evaluation requires unique question IDs")
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = output.with_suffix(".metrics.json")
    if output.exists() or metrics_path.exists():
        raise FileExistsError(f"Existing evaluation output for {output}")

    # Split between batches to preserve the previous evaluator's padding and order.
    blocks = (len(rows) + batch - 1) // batch
    midpoint = min(len(rows), ((blocks + 1) // 2) * batch)
    shards = [rows[:midpoint], rows[midpoint:]]
    script = Path(__file__).with_name("generate.py")
    with TemporaryDirectory(prefix=f".{output.stem}-", dir=output.parent) as temp:
        jobs = []
        try:
            for rank, (gpu, shard) in enumerate(zip(gpus, shards, strict=True)):
                if not shard:
                    continue
                shard_input = Path(temp) / f"input-{rank}.jsonl"
                shard_output = Path(temp) / f"output-{rank}.jsonl"
                write_jsonl(shard_input, shard)
                command = [
                    sys.executable, str(script), "eval", "--input", str(shard_input), "--output",
                    str(shard_output), "--model", model, "--batch", str(batch), "--tokens", str(tokens),
                    "--seed", str(seed),
                ]
                if adapter:
                    command.extend(["--adapter", adapter])
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                print(f"GPU {gpu}: {len(shard)} of {len(rows)} questions from {input_path}", flush=True)
                jobs.append((subprocess.Popen(command, env=env), shard_output))

            predictions = []
            for process, shard_output in jobs:
                if process.wait() != 0:
                    raise subprocess.CalledProcessError(process.returncode, process.args)
                predictions.extend(read_jsonl(shard_output))
            expected = [(row["id"], row["solution"]) for row in rows]
            actual = [(row["id"], row["solution"]) for row in predictions]
            if actual != expected:
                raise ValueError("Merged evaluation differs from input IDs, order or gold answers")
            metrics = eval_summary(predictions, tokens)
            temp_metrics = Path(temp) / "merged.metrics.json"
            temp_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            write_jsonl(output, predictions)
            temp_metrics.replace(metrics_path)
            print(json.dumps(metrics, indent=2))
        finally:
            for process, _ in jobs:
                if process.poll() is None:
                    process.terminate()
            for process, _ in jobs:
                process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", default="0,1")
    args = parser.parse_args()
    gpus = args.gpus.split(",")
    if len(gpus) != 2 or len(set(gpus)) != 2 or not all(gpu.isdecimal() for gpu in gpus):
        parser.error("--gpus must specify two distinct GPU indices")
    rows = read_jsonl(args.input)
    if not rows or args.batch < 1 or args.tokens < 1:
        parser.error("Evaluation input, batch size and token limit must be positive")
    evaluate(rows, args.input, args.output, args.model, args.adapter, args.batch, args.tokens, args.seed, gpus)


if __name__ == "__main__":
    main()
