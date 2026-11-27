"""从采样分布重建训练集，C 档权重可调。

默认 C → −0.5（弱负），而不是 −1：单句的「他在讲自己的事」不必然等于「他在还债」。

规则：
  r_语 = (A·1.0 + B·0.5 + C·c_weight) / n
  若 Q1 有分歧（熵 > 0）且 Q2 多数为 A（要求做事）→ 强制 0.5

用法：
  python scripts/build_response_dataset.py                 # C = -0.5
  python scripts/build_response_dataset.py --c-weight -1   # 旧口径
"""
import argparse
import csv
import os

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
SRC = os.path.join(DATA, "probe1000_distribution.csv")
OUT = os.path.join(DATA, "response_1000.csv")


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-weight", type=float, default=-0.5)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
    out, fixed = [], 0
    for r in rows:
        a, b, c = int(r["语_A"]), int(r["语_B"]), int(r["语_C"])
        n = a + b + c
        e = (a * 1.0 + b * 0.5 + c * args.c_weight) / n if n else 0.0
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

    pos = sum(1 for r in out if r["r_语"] > 0.15)
    neg = sum(1 for r in out if r["r_语"] < -0.15)
    mid = len(out) - pos - neg
    print(f"C 权重 {args.c_weight}，修正 {fixed} 条")
    print(f"r_语 正 {pos} / 负 {neg} / 中 {mid}")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
# end if
