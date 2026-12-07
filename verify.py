"""Numeric verifier for GSM8K and the experiment's answer format.

Extraction is graded so that a base model which ignores the requested
``<answer>`` format is not scored as "unparseable" merely for writing
``The answer is 42 apples.``.  Tiers, in priority order:

1. ``tag``    - the last ``<answer>...</answer>`` block
2. ``boxed``  - the last ``\\boxed{...}``
3. ``cue``    - the number introduced by "the answer is" / "answer:" / "####"
4. ``tail``   - an equation that ends the completion, e.g. ``= 540`` / ``= 260.``
5. ``last``   - the last number anywhere in the completion (lenient protocol)

Tiers 1-4 are "conservative" (a deliberate answer statement was found);
tier 5 is the standard GSM8K "last number" fallback used by lm-eval.
"""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER = re.compile(NUM, re.ASCII)
MONEY = r"\$?\s?" + NUM
TAG = re.compile(r"<answer>\s*([^<>\r\n]+?)\s*</answer>", re.IGNORECASE)
MARKER = re.compile(r"<\s*(/?)\s*answer\s*>", re.IGNORECASE)
STRICT = re.compile(rf"<answer>\s*({NUM})\s*</answer>", re.ASCII)
BOXED = re.compile(r"\\boxed\s*\{\s*([^{}\n]{1,64}?)\s*\}")
CORRECTION = re.compile(r"\b(wait|actually|correction|mistake|instead|let me redo|sorry)\b", re.I)
CUE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer\s+is|the\s+answer|answer|####)\s*[:=]?\s*",
    re.IGNORECASE,
)
CUE_NUM = re.compile(MONEY, re.ASCII)
TAIL = re.compile(rf"=\s*({MONEY})\s*\.?\s*$", re.ASCII)
# trailing math delimiters that may follow a final "= 260"
TRAIL = re.compile(r"(?:\\?[\]\)]|\*\*|\$|[\.\s])+$")
ANY_NUM = re.compile(rf"(?<![\d.]){MONEY}", re.ASCII)

CURRENCY = "$"  # plus spelled-out units stripped below
UNITS = re.compile(r"(?i)\s*(?:dollars?|cents?|usd|%|kg|km|cm|mm|m|g|hours?|minutes?|days?|seconds?)\b\s*\.?\s*$")


def numeric(text):
    """Decimal value of a bare number, or None.

    A raw GSM8K answer still carrying its ``#### N`` marker is accepted, so that
    reference solutions can be passed through unchanged.
    """
    text = text.strip()
    if "####" in text:
        text = text.rsplit("####", 1)[1].strip()
    return Decimal(text.replace(",", "")) if len(text) <= 64 and NUMBER.fullmatch(text) else None


def clean(text):
    """Decimal value of a number that may carry ``$``, commas or a unit."""
    if not isinstance(text, str):
        return None
    text = text.strip().strip("*").strip()
    value = numeric(text)
    if value is not None:
        return value
    text = text.replace(CURRENCY, "").replace(",", "").strip()
    text = UNITS.sub("", text).strip().rstrip(".").strip()
    if len(text) > 64:
        return None
    try:
        if NUMBER.fullmatch(text):
            return Decimal(text)
    except InvalidOperation:
        return None
    return None


@dataclass(frozen=True)
class Reading:
    value: object
    tier: str
    strict: bool
    duplicate: bool
    conservative: bool


def _first_number(text):
    match = CUE_NUM.match(text.strip())
    return clean(match.group(0)) if match else None


def _last(pattern, text):
    found = None
    for found in pattern.finditer(text):
        pass
    return found


def analyze(completion):
    text = (completion or "").strip()
    markers = [match[1] for match in MARKER.finditer(text)]
    duplicate = markers.count("") > 1 or markers.count("/") > 1
    last_line = text.splitlines()[-1].strip() if text else ""
    strict = markers == ["", "/"] and STRICT.fullmatch(last_line) is not None

    if markers:
        tags = list(TAG.finditer(text))
        value = clean(tags[-1][1]) if tags else None
        if value is not None:
            return Reading(value, "tag", strict, duplicate, not duplicate)

    boxed = _last(BOXED, text)
    if boxed:
        value = clean(boxed[1])
        if value is not None:
            return Reading(value, "boxed", strict, duplicate, True)

    for cue in CUE.finditer(text):
        value = _first_number(text[cue.end() : cue.end() + 48])
        if value is not None:
            if CORRECTION.search(text[cue.end() : cue.end() + 80]):
                # "The answer is 42. Wait, no." - an explicit correction follows
                return Reading(None, "ambiguous", strict, duplicate, True)
            return Reading(value, "cue", strict, duplicate, True)

    tail = _last(TAIL, TRAIL.sub("", text))
    if tail:
        value = clean(tail[1])
        if value is not None:
            return Reading(value, "tail", strict, duplicate, True)

    tail = _last(ANY_NUM, text)
    if tail:
        value = clean(tail.group(0))
        if value is not None:
            return Reading(value, "last", strict, duplicate, False)

    return Reading(None, "none", strict, duplicate, False)


def inspect(completion):
    """Backwards-compatible (value, strict, duplicate) using conservative tiers."""
    reading = analyze(completion)
    return reading.value, reading.strict, reading.duplicate


def score(completion, solution, shaped=False, policy="conservative"):
    target = numeric(solution)
    if target is None:
        raise ValueError(f"Invalid gold answer: {solution!r}")
    reading = analyze(completion)
    usable = reading.conservative if policy == "conservative" else reading.value is not None
    correct = float(usable and reading.value == target)
    if not shaped:
        return correct
    return correct + 0.10 * correct * reading.strict - 0.25 * reading.duplicate


if __name__ == "__main__":
    cases = [
        ("Reasoning\n<answer>1,200</answer>", "1200.0", "conservative", 1.0),
        ("<answer>$1,200</answer>", "1200", "conservative", 1.0),
        ("<answer>6</answer>", "5", "conservative", 0.0),
        ("I see 5 numbers.", "5", "conservative", 0.0),
        ("I see 5 numbers.", "5", "lenient", 1.0),
        ("Final answer: -5.", "-5", "conservative", 1.0),
        (r"Thus \boxed{5}", "5", "conservative", 1.0),
        (r"Thus \boxed{540}.", "540", "conservative", 1.0),
        ("Let's calculate.\n\nThe answer is 42 apples.", "42", "conservative", 1.0),
        ("So, James runs a total of 540 meters a week.", "540", "lenient", 1.0),
        ("Therefore the total is\n\\[ 160 + 80 + 20 = 260 \\]", "260", "conservative", 1.0),
        ("<answer>5</answer> trailing", "5", "conservative", 1.0),
        ("<answer>6<answer>5</answer>", "5", "conservative", 0.0),
        ("<answer>5 or 6</answer>", "5", "conservative", 0.0),
        ("The answer is 42 apples.\nWait, no.", "42", "conservative", 0.0),
        ("The answer is 42 apples.", "42", "conservative", 1.0),
        ("x = 3 and y = 4", "4", "conservative", 1.0),
    ]
    for completion, gold, policy, expected in cases:
        got = score(completion, gold, policy=policy)
        assert got == expected, (completion, gold, policy, got, expected)
    # duplicate answer tags are ambiguous: no correctness and the duplicate penalty applies
    assert score("<answer>6</answer><answer>5</answer>", "5", True) == -0.25
    # a cue without a number must not wipe an earlier valid one
    assert score("The answer is 7. No wait. answer:", "7", policy="conservative") == 0.0
    assert score("answer: 7", "7", policy="conservative") == 1.0
    assert score("Reasoning\n<answer>1,200</answer>", "1200", True) == 1.10
    print("Verifier checks passed")
