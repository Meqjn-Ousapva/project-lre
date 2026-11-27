"""用修法 B 修正 r_语：祈使句不再依赖 Q1，改由 Q2 决定。

规则：
  若 Q1 有分歧（熵 > 0）且 Q2 多数为 A（要求做事），则 r_语 = +0.5
  其余情况保留 Q1 的期望值

输出 data/response_1000.csv，列：#、书、子段、r_语、r_动、语_H、动_H、修正
"""
import csv
import os

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
SRC = os.path.join(DATA, "probe1000_distribution.csv")
OUT = os.path.join(DATA, "response_1000.csv")


# end main
def main():
    rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
    out, fixed = [], 0
    for r in rows:
        e = float(r["语_E"])
        h = float(r["语_H"])
        q2a = int(r["动_A"])
        corrected = False
        if h > 0 and q2a >= 3:
            e = 0.5
            corrected = True
            fixed += 1
        # end if
        out.append({
            "#": r["#"], "书": r["书"], "子段": r["子段"],
            "r_语": round(e, 3), "r_动": float(r["动_E"]),
            "语_H": h, "动_H": float(r["动_H"]),
            "修正": "Y" if corrected else "",
        })
    # end for

    cols = ["#", "书", "子段", "r_语", "r_动", "语_H", "动_H", "修正"]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    # end with

    pos = sum(1 for r in out if r["r_语"] > 0.25)
    neg = sum(1 for r in out if r["r_语"] < -0.25)
    mid = len(out) - pos - neg
    print(f"共 {len(out)} 条，修正 {fixed} 条")
    print(f"r_语 正 {pos} / 负 {neg} / 中 {mid}")
    print(f"r_动 非零 {sum(1 for r in out if abs(r['r_动']) > 0.01)}")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
# end if
