"""Create prompt-variant copies of an evaluation file (instruction only)."""
import json, sys
from pathlib import Path

BRIEF = "Show your calculation briefly. On the last line"
COT = "Solve the problem step by step, then on the last line"

def main(src, dst, mode):
    rows = [json.loads(l) for l in open(src)]
    out = []
    for row in rows:
        row = json.loads(json.dumps(row))
        user = row["messages"][1]["content"]
        if mode == "cot":
            assert BRIEF in user, user[-120:]
            user = user.replace(BRIEF, COT)
        elif mode == "brief":
            assert COT in user, user[-120:]
            user = user.replace(COT, BRIEF)
        row["messages"][1]["content"] = user
        out.append(row)
    with open(dst, "w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{dst}: {len(out)} rows")

if __name__ == "__main__":
    main(*sys.argv[1:])
