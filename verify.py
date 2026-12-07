"""Numeric verifier for GSM8K and the experiment's answer format."""

import re
from decimal import Decimal

NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER = re.compile(NUM, re.ASCII)
TAG = re.compile(r"<answer>\s*([^<>\r\n]+?)\s*</answer>", re.IGNORECASE)
MARKER = re.compile(r"<\s*(/?)\s*answer\s*>", re.IGNORECASE)
STRICT = re.compile(rf"<answer>({NUM})</answer>", re.ASCII)
FALLBACK = (
    re.compile(r"\\boxed\{([^{}\n]+)\}\.?$"),
    re.compile(r"^(?:final answer|answer|####)\s*[:=]?\s*(.+?)\s*$", re.IGNORECASE),
)


def numeric(text):
    text = text.strip()
    return Decimal(text.replace(",", "")) if len(text) <= 64 and NUMBER.fullmatch(text) else None


def inspect(completion):
    text = completion.strip()
    markers = [match[1] for match in MARKER.finditer(text)]
    duplicate = markers.count("") > 1 or markers.count("/") > 1
    last_line = text.splitlines()[-1].strip() if text else ""
    strict = markers == ["", "/"] and STRICT.fullmatch(last_line) is not None
    if markers:
        tags = list(TAG.finditer(text))
        value = numeric(tags[-1][1]) if tags else None
        return value, strict, duplicate
    for pattern in FALLBACK:
        match = pattern.search(last_line)
        if match:
            return numeric(match[1].rstrip(".")), False, False
    return numeric(last_line), False, False


def score(completion, solution, shaped=False):
    target = numeric(solution)
    if target is None:
        raise ValueError(f"Invalid gold answer: {solution!r}")
    value, strict, duplicate = inspect(completion)
    correct = float(value == target)
    if not shaped:
        return correct
    return correct + 0.10 * correct * strict - 0.25 * duplicate


if __name__ == "__main__":
    assert score("Reasoning\n<answer>1,200</answer>", "1200.0", True) == 1.10
    assert score("<answer>6</answer>", "5", True) == 0.0
    assert score("<answer>6</answer><answer>5</answer>", "5", True) == 0.75
    assert score("<answer>6</answer><answer>5</answer>", "5") == 1.0
    assert score("I see 5 numbers.", "5") == 0.0
    assert score("Final answer: -5.", "-5") == 1.0
    assert score(r"Thus \boxed{5}", "5") == 1.0
    assert score("<answer>5</answer> trailing", "5", True) == 1.0
    assert score("<answer>6<answer>5</answer>", "5", True) == 0.75
    assert score("<answer>5 or 6</answer>", "5") == 0.0
    print("Verifier checks passed")
