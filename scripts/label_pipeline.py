"""标注流水线：切批 / 汇总。

split  —— 把 annotation_300.csv 切成 N 批，供子代理并行标注
merge  —— 收集 data/labels/batch_*.json，按 5 题规则推导 e，输出 labeled CSV

用法：
  python scripts/label_pipeline.py split
  python scripts/label_pipeline.py merge
"""
import argparse
import csv
import glob
import json
import os

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


# end derive
def derive(q1, q2, q3):
    """新口径：Q3=叙述 → 0；Q3=对话 → 问/命令为正，陈述为负。"""
    if q3 == "B":
        return 0.0
    # end if
    if q1 == "A" or q2 == "A":
        return 1.0
    # end if
    if q1 == "B" or q2 == "B":
        return 0.5
    # end if
    return -1.0
# end def


# end derive_act
def derive_act(q2, q3):
    if q2 == "A":
        return 1.0
    # end if
    if q2 == "B":
        return 0.5
    # end if
    if q3 == "C":
        return -1.0
    # end if
    return 0.0
# end def


# end split
def split(src, n, outdir):
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    os.makedirs(outdir, exist_ok=True)
    size = (len(rows) + n - 1) // n
    for k in range(n):
        chunk = rows[k * size:(k + 1) * size]
        if not chunk:
            break
        # end if
        path = os.path.join(outdir, f"batch_{k + 1:02d}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(chunk, f, ensure_ascii=False, indent=1)
        # end with
        print(f"{path}: {len(chunk)} 条")
    # end for
# end def


# end merge
def merge(src, labeldir, out):
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    labels = {}
    for path in sorted(glob.glob(os.path.join(labeldir, "batch_*.json"))):
        for item in json.load(open(path, encoding="utf-8")):
            labels[str(item["#"]).strip()] = item
        # end for
    # end for

    out_rows, missing = [], 0
    for r in rows:
        lab = labels.get(str(r["#"]).strip())
        if not lab:
            missing += 1
            continue
        # end if
        q1, q2, q3 = lab.get("Q1"), lab.get("Q2"), lab.get("Q3")
        out_rows.append({
            "#": r["#"], "书": r["书"], "子句": r["子句"],
            "前": r.get("前", ""), "后": r.get("后", ""),
            "信号": r.get("信号", ""),
            "Q1": q1, "Q2": q2, "Q3": q3,
            "Q4": lab.get("Q4"), "Q5": lab.get("Q5"),
            "e_语": derive(q1, q2, q3), "e_动": derive_act(q2, q3),
        })
    # end for

    cols = ["#", "书", "子句", "前", "后", "信号", "Q1", "Q2", "Q3", "Q4", "Q5", "e_语", "e_动"]
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    # end with
    print(f"汇总 {len(out_rows)} 条（缺 {missing} 条）→ {out}")
# end def


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("split", "merge"))
    ap.add_argument("--src", default=os.path.join(DATA, "annotation_300.csv"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--outdir", default=os.path.join(DATA, "batches"))
    ap.add_argument("--labeldir", default=os.path.join(DATA, "labels"))
    ap.add_argument("--out", default=os.path.join(DATA, "labeled_300.csv"))
    args = ap.parse_args()
    if args.cmd == "split":
        split(args.src, args.n, args.outdir)
    else:
        merge(args.src, args.labeldir, args.out)
    # end if
# end def


if __name__ == "__main__":
    main()
# end if
