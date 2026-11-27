"""汇总双向问卷（v5）的 1000 条 × 5 次采样。

映射：
  r_语 = Q1=A +1.0 | Q1=B +0.5 | Q2=A -1.0 | Q2=B -0.5 | 其余 0
  r_动 = Q3=A +1.0 | Q3=B +0.5 | 其余 0

用法：
  python scripts/aggregate_probe1000b.py
"""
import csv
import glob
import json
import math
import os
from collections import Counter

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
PROBE = os.path.join(DATA, "probe1000")
LABELS = os.path.join(DATA, "probe1000b_labels")

V_YS = {"A": 1.0, "B": 0.5}
V_YD = {"A": -1.0, "B": -0.5, "C": 0.0}
V_ACT = {"A": 1.0, "B": 0.5, "C": 0.0}


# end derive_ys
def derive_ys(q1, q2):
    if q1 in V_YS:
        return V_YS[q1]
    # end if
    return V_YD.get(q2, 0.0)
# end def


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
    for k in (1, 2, 3, 4, 5):
        rows += json.load(open(os.path.join(PROBE, f"batch_{k}.json"), encoding="utf-8"))
    # end for

    by_id = {}
    for path in sorted(glob.glob(os.path.join(LABELS, "s*_batch_*.json"))):
        for item in json.load(open(path, encoding="utf-8")):
            by_id.setdefault(int(item["#"]), []).append(item)
        # end for
    # end for
    n_samples = len(by_id.get(1, []))
    print(f"句子 {len(rows)} 条，每句采样 {n_samples} 次\n")

    out = []
    for r in rows:
        i = int(r["#"])
        items = by_id.get(i, [])
        n = len(items)
        rec = {"#": i, "书": r["书"], "子段": r["子段"], "n": n}
        ys = [derive_ys(x.get("Q1"), x.get("Q2")) for x in items]
        yd = [V_ACT.get(x.get("Q3"), 0.0) for x in items]
        for name, vals in (("语", ys), ("动", yd)):
            rec[f"{name}_E"] = round(sum(vals) / n, 3) if n else 0.0
            c = Counter(vals)
            rec[f"{name}_H"] = round(entropy(c, n), 3)
        # end for
        # 保留原始票数方便复查
        c1 = Counter(x.get("Q1") for x in items)
        c2 = Counter(x.get("Q2") for x in items)
        c3 = Counter(x.get("Q3") for x in items)
        rec["Q1_dist"] = "".join(f"{k}{c1.get(k, 0)}" for k in "ABC")
        rec["Q2_dist"] = "".join(f"{k}{c2.get(k, 0)}" for k in "ABC")
        rec["Q3_dist"] = "".join(f"{k}{c3.get(k, 0)}" for k in "ABC")
        out.append(rec)
    # end for

    path = os.path.join(DATA, "probe1000b_distribution.csv")
    cols = ["#", "书", "子段", "n", "语_E", "语_H", "动_E", "动_H",
            "Q1_dist", "Q2_dist", "Q3_dist"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    # end with
    print(f"→ {path}\n")

    for prefix, name in (("语", "r_语"), ("动", "r_动")):
        es = [x[f"{prefix}_E"] for x in out]
        hs = [x[f"{prefix}_H"] for x in out]
        pos = sum(1 for e in es if e > 0.2)
        neg = sum(1 for e in es if e < -0.2)
        mid = len(es) - pos - neg
        zero = sum(1 for h in hs if h == 0)
        print(f"{name}: 正 {pos} / 负 {neg} / 中 {mid}")
        print(f"  五票一致 {zero} ({zero / len(hs) * 100:.0f}%)")
    # end for
# end def


if __name__ == "__main__":
    main()
# end if
