import json

d = json.load(open("results/v4.json"))
head = "arm                  dev    test  t_cons   joint     fmt    tok"
print(head)
for a in d["arms"]:
    dev = a.get("dev_lenient") or {}
    t = a.get("test_lenient") or {}
    c = a.get("test_conservative") or {}
    def f(m, k, scale=100):
        v = m.get(k)
        return "-" if v is None else "%.1f" % (v * scale)
    print("%-20s %6s %6s %8s %7s %6s %6s" % (
        a["name"], f(dev, "overall_accuracy"), f(t, "overall_accuracy"),
        f(c, "overall_accuracy"), f(t, "joint_accuracy"), f(t, "format_accuracy"),
        f(t, "mean_tokens", 1)))
