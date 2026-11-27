"""生成 LRE 训练集：r_语 只由 Q1 决定，无负数。

输出 data/response_lre.csv，列：#、书、子段、r_语、r_动、is_resp

用法：
  python scripts/build_lre_dataset.py
"""
import csv
import os

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
SRC = os.path.join(DATA, "probe1000c_distribution.csv")
PLUS = os.path.join(DATA, "response_plus.csv")
OUT = os.path.join(DATA, "response_lre.csv")

Q1_VALUE = {"A": 1.0, "B": 0.5}


# end main
def main():
    src = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
    plus = list(csv.DictReader(open(PLUS, encoding="utf-8-sig")))

    rows = []
    for r in src:
        rows.append({
            "#": r["#"], "书": "真实", "子段": r["子段"],
            "r_语": Q1_VALUE.get(r["Q1"], 0.0), "r_动": 0.0,
            "is_resp": "Y" if r["Q2"] in ("A", "B") else "",
        })
    # end for
    for r in plus[1000:]:
        rows.append({
            "#": r["#"], "书": "合成", "子段": r["子段"],
            "r_语": 0.5, "r_动": 0.0, "is_resp": "",
        })
    # end for

    cols = ["#", "书", "子段", "r_语", "r_动", "is_resp"]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    # end with

    pos = sum(1 for r in rows if float(r["r_语"]) > 0.2)
    print(f"{len(rows)} 条 | 正 {pos} / 零 {len(rows) - pos}"
          f" | 标记可能还债 {sum(1 for r in rows if r['is_resp'])}")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
# end if
