"""SFT rows carry only messages; generation needs id + gold + prompt-only messages."""
import json
import sys

src, out = sys.argv[1], sys.argv[2]
rows = []
for i, line in enumerate(open(src)):
    row = json.loads(line)
    assistant = row["messages"][-1]["content"]
    gold = assistant.rsplit("<answer>", 1)[1].split("</answer>")[0].strip()
    rows.append({"id": row.get("id", f"sft-{i:05d}"), "messages": row["messages"][:-1], "solution": gold})
with open(out, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(out, len(rows))
