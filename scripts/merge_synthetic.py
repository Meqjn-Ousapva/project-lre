"""把合成的训斥样本合并进训练集。

训斥 = 隐含期待：形式是陈述，功能是开期待 → r_语 记 +0.5。
过滤掉夸人/客气的误生成。

用法：
  python scripts/merge_synthetic.py
"""
import csv
import glob
import json
import os
import re

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
SYN = os.path.join(DATA, "synthetic")
SRC = os.path.join(DATA, "response_1000.csv")
OUT = os.path.join(DATA, "response_plus.csv")

# 夸人 / 客气 / 感谢 —— 这些不是训斥
BAD = re.compile(r"太(妙|好|老实|漂亮|可爱|厉害|聪明)了?|岂敢|谢谢|感谢|辛苦|拜托|劳驾")


# end main
def main():
    seen, synth = set(), []
    for path in sorted(glob.glob(os.path.join(SYN, "scold_*.json"))):
        for s in json.load(open(path, encoding="utf-8")):
            s = s.strip()
            if len(s) < 2 or s in seen:
                continue
            # end if
            if BAD.search(s):
                continue
            # end if
            seen.add(s)
            synth.append(s)
        # end for
    # end for
    print(f"合成训斥 {len(synth)} 条（去重后）")
    print("样例：")
    for s in synth[:8]:
        print(f"  {s}")

    rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
    base = len(rows)
    for i, s in enumerate(synth):
        rows.append({
            "#": f"s{i + 1}", "书": "合成", "子段": s,
            "r_语": 0.5, "r_动": 0.0, "语_H": 0.0, "动_H": 0.0, "修正": "",
        })
    # end for

    cols = ["#", "书", "子段", "r_语", "r_动", "语_H", "动_H", "修正"]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    # end with
    print(f"\n{base} + {len(synth)} = {len(rows)} 条 → {OUT}")


if __name__ == "__main__":
    main()
# end if
