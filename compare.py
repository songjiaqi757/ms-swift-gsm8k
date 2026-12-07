import argparse
from random import Random

from prepare import read_jsonl
from verify import score


def load_scores(path):
    scores = {}
    for row in read_jsonl(path):
        if len(row["completions"]) != 1 or row["id"] in scores:
            raise ValueError(f"Expected a single prediction for unique question ID {row['id']}")
        scores[row["id"]] = (row["solution"], score(row["completions"][0]["text"], row["solution"]))
    return scores


def paired_delta(baseline, variant, draws=2000):
    if not baseline or baseline.keys() != variant.keys():
        raise ValueError("Use evaluations with the same nonempty set of question IDs")
    changes = []
    for row_id, (gold, before) in baseline.items():
        new_gold, after = variant[row_id]
        if gold != new_gold:
            raise ValueError(f"Gold answer differs for {row_id}")
        changes.append(after - before)
    n = len(changes)
    rng = Random(42)
    samples = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(draws))
    return n, sum(changes) / n, samples[int(0.025 * draws)], samples[int(0.975 * draws) - 1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("variant")
    args = parser.parse_args()
    n, delta, lo, hi = paired_delta(load_scores(args.baseline), load_scores(args.variant))
    print(f"n={n}  Δ={delta*100:+.2f} pp  paired 95% CI [{lo*100:+.2f}, {hi*100:+.2f}] pp")
