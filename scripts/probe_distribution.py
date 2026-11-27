"""把多次独立采样的标注汇总成分布。

读 data/probe_labels/sample_*.json，对每条统计 Q1/Q2 各选项的频率，
算出 r 的期望和熵（熵越大越模糊）。

用法：
  python scripts/probe_distribution.py
"""
import glob
import json
import math
import os
from collections import Counter

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
PROBE = os.path.join(DATA, "probe", "probe_20.json")
LABELS = os.path.join(DATA, "probe_labels")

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
    rows = json.load(open(PROBE, encoding="utf-8"))
    samples = []
    for path in sorted(glob.glob(os.path.join(LABELS, "sample_*.json"))):
        samples.append(json.load(open(path, encoding="utf-8")))
    # end for
    print(f"读到 {len(samples)} 份采样，每份 {len(samples[0]) if samples else 0} 条\n")

    by_id = {}
    for s in samples:
        for item in s:
            by_id.setdefault(int(item["#"]), []).append(item)
        # end for
    # end for

    for key, title in (("Q1", "Q1 开口回应 → r_语"), ("Q2", "Q2 要求做事 → r_动")):
        print(f"\n=== {title} ===")
        print(f"{'#':>2s} {'子段':<24s} {'A/B/C':<10s} {'E[r]':>6s} {'熵':>4s}")
        print("-" * 56)
        for r in rows:
            i = int(r["#"])
            items = by_id.get(i, [])
            n = len(items)
            c = Counter(x[key] for x in items)
            counts = {k: c.get(k, 0) for k in "ABCD"}
            probs = "/".join(str(counts[k]) for k in "ABC")
            exp = sum(VALUE[key][k] * counts[k] / n for k in "ABCD") if n else 0.0
            h = entropy(counts, n)
            text = r["子段"]
            text = text[:22] + ("…" if len(text) > 22 else "")
            print(f"{i:2d} {text:<24s} {probs:<10s} {exp:+6.2f} {h:4.2f}")
        # end for
    # end for


if __name__ == "__main__":
    main()
# end if
