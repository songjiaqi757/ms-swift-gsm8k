import metrics as M
for f in ["runs/base.test.jsonl", "runs/len/base.test.len512.jsonl", "runs/len/base.test_cot.len512.jsonl",
          "runs/sft.test.jsonl", "runs/sftB.test.jsonl", "runs/sftR.test.jsonl"]:
    s = M.summary(f, "conservative"); l = M.summary(f, "lenient")
    print("%-42s cons=%5.2f parse=%5.2f cond=%5.2f | len=%5.2f" % (
        f, s["overall_accuracy"] * 100, s["parse_rate"] * 100, s["conditional_accuracy"] * 100,
        l["overall_accuracy"] * 100))
