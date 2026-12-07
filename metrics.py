"""Four-metric evaluation + paired bootstrap for stored GSM8K predictions.

Reports the protocol the reviewer asked for:
  parse_rate            share of samples whose answer the extractor could read
  format_accuracy       share with the exact <answer>N</answer> last line
  conditional_accuracy  accuracy among parsed samples
  overall_accuracy      accuracy over all samples
plus a lenient "last number" overall accuracy (lm-eval style) and the
generation-cap rate.
"""
import argparse, json, random
from pathlib import Path

import verify as V


def load(path):
    """id -> row, refusing duplicate ids instead of silently keeping the last one."""
    rows = {}
    duplicates = []
    for row in map(json.loads, open(path)):
        if row["id"] in rows:
            duplicates.append(row["id"])
        rows[row["id"]] = row
    if duplicates:
        raise SystemExit(f"{path}: {len(duplicates)} duplicate ids, e.g. {duplicates[:5]}")
    if not rows:
        raise SystemExit(f"{path}: empty")
    return rows


def read(row, policy):
    c = row["completions"][0]
    a = V.analyze(c["text"])
    gold = V.numeric(row["solution"])
    usable = a.conservative if policy == "conservative" else a.value is not None
    correct = bool(usable and a.value == gold)
    return a, gold, correct, c


def summary(path, policy):
    rows = list(load(path).values())
    n = len(rows)
    parsed = fmt = ok = cap = toks = 0
    for row in rows:
        a, gold, correct, c = read(row, policy)
        usable = a.conservative if policy == "conservative" else a.value is not None
        parsed += usable
        fmt += a.strict
        ok += correct
        cap += c["reached_limit"]
        toks += c["tokens"]
    joint = sum(1 for row in rows
                if (a := read(row, policy))[2] and a[0].strict)
    return dict(n=n, parse_rate=parsed / n, format_accuracy=fmt / n,
                conditional_accuracy=ok / max(parsed, 1), overall_accuracy=ok / n,
                joint_accuracy=joint / n,
                generation_cap_rate=cap / n, mean_tokens=toks / n)


def paired(a_path, b_path, policy, draws=2000):
    a, b = load(a_path), load(b_path)
    if a.keys() != b.keys():
        only_a, only_b = sorted(a.keys() - b.keys())[:5], sorted(b.keys() - a.keys())[:5]
        raise SystemExit(f"id sets differ: {len(a)} vs {len(b)}; only in a={only_a} only in b={only_b}")
    ids = sorted(a)
    diffs = []
    for i in ids:
        _, ga, ca, _ = read(a[i], policy)
        _, gb, cb, _ = read(b[i], policy)
        assert ga == gb
        diffs.append(int(cb) - int(ca))
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(42)
    boots = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(draws))
    return n, mean, boots[int(0.025 * draws)], boots[int(0.975 * draws) - 1]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--against")
    p.add_argument("--policy", default="lenient", choices=["lenient", "conservative"])
    p.add_argument("--expect-n", type=int, help="fail unless every input has this many questions")
    args = p.parse_args()
    for path in args.paths:
        s = summary(path, args.policy)
        if args.expect_n and s["n"] != args.expect_n:
            raise SystemExit(f"{path}: expected {args.expect_n} questions, got {s['n']}")
        print(f"{path:44s} n={s['n']:5d} parse={s['parse_rate']*100:6.2f} fmt={s['format_accuracy']*100:6.2f} "
              f"cond={s['conditional_accuracy']*100:6.2f} overall={s['overall_accuracy']*100:6.2f} "
              f"joint={s['joint_accuracy']*100:6.2f} cap={s['generation_cap_rate']*100:5.2f} "
              f"tok={s['mean_tokens']:6.1f}")
    if args.against:
        for path in args.paths:
            n, d, lo, hi = paired(args.against, path, args.policy)
            print(f"paired {Path(path).name} - {Path(args.against).name}: n={n} Δ={d*100:+.2f}pp CI[{lo*100:+.2f},{hi*100:+.2f}]")
