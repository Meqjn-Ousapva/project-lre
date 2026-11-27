"""汇总 300 条 × 5 次采样的分布，输出 CSV 和模糊度统计。

用法：
  python scripts/aggregate_probe300.py
"""
import csv
import glob
import json
import math
import os
from collections import Counter

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
PROBE = os.path.join(DATA, "probe300")
LABELS = os.path.join(DATA, "probe300_labels")

# Q1 的 C = 他在还债 → −1；Q2 的 C = 没提要做的事 → 0
VALUE = {
    "Q1": {"A": 1.0, "B": 0.5, "C": -1.0, "D": 0.0},
    "Q2": {"A": 1.0, "B": 0.5, "C": 0.0, "D": 0.0},
}


# end entropy
def entropy(counts, n):
    if n <= 0:
        return 0.0
    # end if
    h = 0.0
    for c in counts.values():
        if c:
            p = c / n
            h -= p * math.log2(p)
        # end if
    # end for
    return h
# end def


# end main
def main():
    rows = []
    for k in (1, 2, 3):
        rows += json.load(open(os.path.join(PROBE, f"batch_{k}.json"), encoding="utf-8"))
    # end for

    by_id = {}
    for path in sorted(glob.glob(os.path.join(LABELS, "s*_batch_*.json"))):
        for item in json.load(open(path, encoding="utf-8")):
            by_id.setdefault(int(item["#"]), []).append(item)
        # end for
    # end for

    n_samples = len(sorted(glob.glob(os.path.join(LABELS, "s*_batch_*.json")))) // 3
    print(f"句子 {len(rows)} 条，每句采样 {n_samples} 次\n")

    out = []
    for r in rows:
        i = int(r["#"])
        items = by_id.get(i, [])
        n = len(items)
        rec = {"#": i, "书": r["书"], "子段": r["子段"], "n": n}
        for key, prefix in (("Q1", "语"), ("Q2", "动")):
            c = Counter(x[key] for x in items)
            counts = {k: c.get(k, 0) for k in "ABCD"}
            rec[f"{prefix}_A"] = counts["A"]
            rec[f"{prefix}_B"] = counts["B"]
            rec[f"{prefix}_C"] = counts["C"]
            rec[f"{prefix}_E"] = round(sum(VALUE[key][k] * counts[k] / n for k in "ABCD"), 3) if n else 0.0
            rec[f"{prefix}_H"] = round(entropy(counts, n), 3)
        # end for
        out.append(rec)
    # end for

    path = os.path.join(DATA, "probe300_distribution.csv")
    cols = ["#", "书", "子段", "n", "语_A", "语_B", "语_C", "语_E", "语_H",
            "动_A", "动_B", "动_C", "动_E", "动_H"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    # end with
    print(f"逐条分布 → {path}\n")

    for prefix, name in (("语", "r_语（开口回应）"), ("动", "r_动（要求做事）")):
        hs = [x[f"{prefix}_H"] for x in out]
        zero = sum(1 for h in hs if h == 0)
        mid = sum(1 for h in hs if 0 < h < 1)
        high = sum(1 for h in hs if h >= 1)
        print(f"{name}:")
        print(f"  完全一致(熵=0)  {zero:3d} ({zero / len(hs) * 100:.0f}%)")
        print(f"  轻度分歧(0<H<1) {mid:3d} ({mid / len(hs) * 100:.0f}%)")
        print(f"  明显分歧(H≥1)   {high:3d} ({high / len(hs) * 100:.0f}%)")
        es = [x[f"{prefix}_E"] for x in out]
        pos = sum(1 for e in es if e > 0.25)
        neg = sum(1 for e in es if e < -0.25)
        print(f"  正 {pos} / 负 {neg} / 中 {len(es) - pos - neg}")
        print()
    # end for
# end def


if __name__ == "__main__":
    main()
# end if
