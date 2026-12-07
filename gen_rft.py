"""Rejection-sampled fine-tuning data.

Ask the base model for a long chain-of-thought on the SFT questions, keep the
self-generated solutions whose extracted answer is correct, and append the
required <answer> tag.  This tests whether the accuracy loss of plain SFT comes
from training on GSM8K's short reference solutions.
"""
import json
import statistics
import sys
from pathlib import Path

import verify as V
from generate import generate
from prepare import read_jsonl, write_jsonl


def gold_of(row):
    return V.numeric(row["messages"][2]["content"].rsplit("<answer>", 1)[1].split("</answer>")[0])


def main(src, out, model, limit, tokens, batch):
    src_rows = read_jsonl(src)[:limit]
    rows = [{"id": f"rft-{i}", "messages": row["messages"][:2], "solution": str(gold_of(row))}
            for i, row in enumerate(src_rows)]
    keep, stats = [], {"total": 0, "correct": 0, "unparsed": 0}
    for index, gen in enumerate(generate(rows, model, None, batch, 1, tokens, 42)):
        row, gold = rows[index], gold_of(src_rows[index])
        stats["total"] += 1
        text = gen["completions"][0]["text"].strip()
        reading = V.analyze(text)
        if reading.value is None:
            stats["unparsed"] += 1
            continue
        if reading.value != gold:
            continue
        stats["correct"] += 1
        body = text[: text.rfind("<answer>")].strip() if reading.tier == "tag" else text
        keep.append({"messages": row["messages"][:2] + [
            {"role": "assistant", "content": f"{body}\n<answer>{gold}</answer>"}]})
    out = Path(out)
    write_jsonl(out, keep)
    write_jsonl(out.with_name("sft_val.jsonl"), keep[:200])
    words = [len(r["messages"][2]["content"].split()) for r in keep]
    stats |= {"kept": len(keep), "target_words_mean": round(statistics.mean(words), 1) if words else 0}
    print(json.dumps(stats))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
