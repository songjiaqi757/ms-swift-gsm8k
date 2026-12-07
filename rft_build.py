"""Turn K sampled rollouts into Self-RFT training data with provenance.

Rules (POST_TRAINING_PLAN_V4 6.1):
  * a candidate counts only if the answer is unambiguously correct under the
    conservative policy (no last-number fallback, no truncation, no duplicate tag);
  * the tag is appended, never used to rewrite a wrong trajectory;
  * at most MAX_PER_Q trajectories per question, shortest complete ones first;
  * the validation split is never sliced out of the training pairs.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import verify as V


def correct_candidate(completion, solution):
    reading = V.analyze(completion["text"])
    if completion.get("reached_limit"):
        return None, "truncated"
    if reading.duplicate:
        return None, "duplicate_tag"
    if not reading.conservative:
        return None, f"no_clear_answer({reading.tier})"
    if reading.value != V.numeric(solution):
        return None, "wrong"
    return reading, None


def body_of(text, reading):
    if reading.tier == "tag":
        return text[: text.rfind("<answer>")].rstrip()
    return text.rstrip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=Path, help="independent reference-solution file")
    ap.add_argument("--max-per-q", type=int, default=2)
    ap.add_argument("--fallback", type=Path, help="reference solutions for questions with no correct sample")
    args = ap.parse_args()

    rows = []
    for path in args.rollouts:
        rows += [json.loads(line) for line in open(path)]
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate question ids across rollout files")

    reasons, kept, fallback_ids = Counter(), [], []
    for row in rows:
        gold = V.numeric(row["solution"])
        good = []
        for index, completion in enumerate(row["completions"]):
            reading, why = correct_candidate(completion, row["solution"])
            if reading is None:
                reasons[why.split("(")[0]] += 1
                continue
            good.append((completion["tokens"], index, completion["text"], reading))
        if not good:
            fallback_ids.append(row["id"])
            continue
        seen = set()
        for tokens, index, text, reading in sorted(good)[: args.max_per_q]:
            body = body_of(text, reading)
            if body in seen:
                continue
            seen.add(body)
            kept.append({
                "messages": row["messages"][:2] + [{"role": "assistant", "content": f"{body}\n<answer>{gold}</answer>"}],
                "_meta": {"source_id": row["id"], "candidate_index": index, "tokens": tokens,
                          "policy": "conservative", "sha256": hashlib.sha256(body.encode()).hexdigest()[:16]},
            })

    if args.fallback and fallback_ids:
        # the reference file may have no id column; mkprompt.py numbers rows
        # positionally as sft-00000..., so index it the same way here
        refs = {}
        for index, ref in enumerate(map(json.loads, open(args.fallback))):
            refs[ref.get("id", f"sft-{index:05d}")] = ref
        for qid in fallback_ids:
            ref = refs.get(qid)
            if ref is None:
                continue
            # reference rows already carry the prompt and a tagged answer
            kept.append({
                "messages": list(ref["messages"]),
                "_meta": {"source_id": qid, "candidate_index": -1, "origin": "gsm8k_reference"},
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {"pairs": len(kept), "questions": len(rows), "with_correct_sample": len(rows) - len(fallback_ids),
            "fallback_used": len(fallback_ids) if args.fallback else 0, "reject_reasons": dict(reasons)}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
