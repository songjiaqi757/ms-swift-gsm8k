"""Pass@K from K sampled rollouts per question (unbiased estimator)."""
import json
import math
import sys
from collections import Counter

import verify as V


def estimate(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def main(paths, policy="lenient"):
    rows = []
    for path in paths:
        rows += [json.loads(line) for line in open(path)]
    n = len(rows[0]["completions"])
    if any(len(r["completions"]) != n for r in rows):
        raise SystemExit("uneven sample counts")
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate question ids across shards")
    per_q = []
    for row in rows:
        gold = V.numeric(row["solution"])
        per_q.append(sum(1 for c in row["completions"]
                         if V.score(c["text"], row["solution"], policy=policy) == 1.0))
    hist = Counter(per_q)
    out = {
        "questions": len(rows), "samples_per_question": n, "policy": policy,
        **{f"pass@{k}": round(sum(estimate(n, c, k) for c in per_q) / len(per_q), 4)
           for k in (1, 2, 4, 8, 16) if k <= n},
        "all_wrong": round(hist[0] / len(rows), 4),
        "all_correct": round(hist[n] / len(rows), 4),
        "mixed": round(1 - hist[0] / len(rows) - hist[n] / len(rows), 4),
        "mean_correct": round(sum(per_q) / len(per_q), 3),
        "histogram": dict(sorted(hist.items())),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
