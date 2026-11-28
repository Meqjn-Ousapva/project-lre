"""合并新标的 1688 条（Q1 + Q2），加上原有 1000 条，输出统一训练集。

映射：
  r_语 = Q1: A 1.0 / B 0.5 / C 0
  r_动 = Q2: A 1.0 / B 0.5 / C 0

去重：按 # 去掉重复批次（batch_9/batch_10 内容相同）。

用法：
  python scripts/build_probe2k.py
"""
import csv
import glob
import json
import os

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
PROBE = os.path.join(DATA, "probe2k")
LABELS = os.path.join(DATA, "probe2k_labels")
OLD = os.path.join(DATA, "response_lre.csv")
OUT = os.path.join(DATA, "lre_train.csv")


# end load_json
def load_json(pattern):
    out = {}
    for path in sorted(glob.glob(pattern)):
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        # end try
        for item in data:
            if not isinstance(item, dict) or "#" not in item:
                continue
            # end if
            out[int(item["#"])] = item
        # end for
    # end for
    return out
# end def


# end main
def main():
    items = []
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        p = os.path.join(PROBE, f"batch_{k}.json")
        if os.path.exists(p):
            items += json.load(open(p, encoding="utf-8"))
        # end if
    # end for

    q1 = load_json(os.path.join(LABELS, "batch_*.json"))
    q2 = load_json(os.path.join(LABELS, "q2_batch_*.json"))
    print(f"新样本 {len(items)} 条 | Q1 标注 {len(q1)} | Q2 标注 {len(q2)}")

    rows = []
    for r in items:
        i = int(r["#"])
        a = q1.get(i, {}).get("Q1")
        b = q2.get(i, {}).get("Q2")
        rows.append({
            "#": f"n{i}", "书": r["书"], "子段": r["子段"],
            "r_语": {"A": 1.0, "B": 0.5}.get(a, 0.0),
            "r_动": {"A": 1.0, "B": 0.5}.get(b, 0.0),
            "Q1": a or "", "Q2": b or "", "源": "新",
        })
    # end for

    old = list(csv.DictReader(open(OLD, encoding="utf-8-sig")))
    seen = {r["子段"] for r in rows}
    kept = 0
    for r in old:
        if r["子段"] in seen:
            continue
        # end if
        rows.append({
            "#": r["#"], "书": r["书"], "子段": r["子段"],
            "r_语": float(r["r_语"]), "r_动": float(r.get("r_动", 0) or 0),
            "Q1": "", "Q2": "", "源": "旧",
        })
        kept += 1
    # end for

    cols = ["#", "书", "子段", "r_语", "r_动", "Q1", "Q2", "源"]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    # end with

    p1 = sum(1 for r in rows if r["r_语"] > 0.2)
    p2 = sum(1 for r in rows if r["r_动"] > 0.2)
    print(f"旧数据保留 {kept} 条（去重）")
    print(f"合计 {len(rows)} 条 | r_语 正 {p1} | r_动 正 {p2}")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
# end if
