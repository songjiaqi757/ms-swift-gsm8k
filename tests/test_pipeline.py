"""Regression tests for the frozen scoring policy, the splits and the metrics.

Runs both under pytest and standalone:  python tests/test_pipeline.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import verify as V  # noqa: E402
import metrics as M  # noqa: E402


def test_tiers_are_ordered():
    assert V.score("so <answer>7</answer>", "7", policy="conservative") == 1.0
    assert V.score(r"so \boxed{7}", "7", policy="conservative") == 1.0
    assert V.score("The answer is 7.", "7", policy="conservative") == 1.0
    assert V.score("Therefore the total is\n\\[ 160 + 80 + 20 = 260 \\]", "260", policy="conservative") == 1.0
    # a bare trailing number is lenient-only
    assert V.score("so it is 7", "7", policy="conservative") == 0.0
    # prose that never states an answer is lenient-only
    assert V.score("I see 7 numbers.", "7", policy="conservative") == 0.0
    assert V.score("I see 7 numbers.", "7", policy="lenient") == 1.0


def test_ambiguity_is_not_correct():
    assert V.score("<answer>42 or 43</answer>", "42") == 0.0
    assert V.score("<answer>1/2</answer>", "0.5") == 0.0
    assert V.score("<answer>42</answer> then <answer>43</answer>", "43") == 0.0
    assert V.score("The answer is 42. Wait, no.", "42") == 0.0


def test_cue_is_not_wiped_by_a_later_empty_cue():
    assert V.score("The answer is 7. So the answer:", "7") == 1.0


def test_thousands_separators_roundtrip():
    assert V.score("<answer>1,200</answer>", "1200") == 1.0
    assert V.score("<answer>$1,200</answer>", "1200") == 1.0


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _row(i, answer="7"):
    return {"id": f"q{i}", "solution": "7",
            "completions": [{"text": f"<answer>{answer}</answer>", "tokens": 5, "reached_limit": False}]}


def test_metrics_refuse_duplicate_ids():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "dup.jsonl"
        _write(path, [_row(1), _row(1)])
        try:
            M.load(path)
        except SystemExit as exc:
            assert "duplicate" in str(exc)
        else:
            raise AssertionError("duplicate ids were accepted")


def test_paired_requires_identical_id_sets():
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
        _write(a, [_row(1), _row(2)])
        _write(b, [_row(1), _row(3, "8")])
        try:
            M.paired(a, b, "lenient")
        except SystemExit as exc:
            assert "id sets differ" in str(exc)
        else:
            raise AssertionError("mismatched id sets were accepted")


def test_v4_splits_are_disjoint():
    manifest = ROOT / "data/v4/split_manifest.json"
    if not manifest.exists():
        return
    m = json.loads(manifest.read_text())
    seen = {}
    for split, info in m["splits"].items():
        if split == "test":
            continue
        for source_id in info["source_ids"]:
            assert source_id not in seen, f"{source_id} in {seen[source_id]} and {split}"
            seen[source_id] = split
    assert m["splits"]["sft"]["count"] == 3600
    assert m["splits"]["rollout"]["count"] == 1600
    assert m["splits"]["sft_val"]["count"] == 273
    # source_id is the pre-shuffle row index, so the holdout is checked by count:
    # 7,473 - 6,473 covered = 1,000 rows that no split may train on
    assert len(m["train_unused"]) == 1000
    assert m["total_covered"] == 6473


def test_rft_builder_rejects_bad_candidates():
    sys.path.insert(0, str(ROOT))
    import rft_build

    row = {"id": "q", "messages": [], "solution": "7",
           "completions": [
               {"text": "<answer>7</answer>", "tokens": 3, "reached_limit": False},
               {"text": "<answer>7</answer>", "tokens": 3, "reached_limit": True},
               {"text": "<answer>8</answer>", "tokens": 3, "reached_limit": False},
               {"text": "<answer>7</answer><answer>9</answer>", "tokens": 3, "reached_limit": False},
               {"text": "no answer at all", "tokens": 3, "reached_limit": False},
           ]}
    usable = [i for i, c in enumerate(row["completions"])
              if rft_build.correct_candidate(c, row["solution"])[0] is not None]
    assert usable == [0], usable


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {exc!r}")
    print(f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
