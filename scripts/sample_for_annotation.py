"""从候选池分层抽样，生成标注清单（新口径：单句可判，不用 prev/next）。

分层键 = 是否对话 × 是否疑问/祈使：
  DQ 对话 + 疑问     （A 类主力）
  DI 对话 + 祈使     （A 类主力）
  DS 对话 + 陈述     （新的 R 类主力）
  NQ 叙述 + 疑问     （转述问句，边界）
  N  其余叙述

用法：
  python scripts/sample_for_annotation.py --out data/annotation_v4.csv
"""
import argparse
import csv
import json
import os
import random
import re

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
SRC = os.path.join(DATA, "corpus_all.json")

QUOTE = re.compile(r"[「」『』“”\"]")
Q = re.compile(r"[？?]|(吗|呢|什么|怎么|多少|谁|哪|是否|吧)$")
IMP = re.compile(r"^(把|别|不要|不许|不准|请|给我|去|快|站住|站好|走开|听着|放下|"
                 r"向左|向右|向前|向后|来(?=[，！]))")

# 每层配额
QUOTA = {"DQ": 85, "DS": 95, "DI": 40, "NQ": 30, "N": 50}


# end signal
def signal(clause, clean):
    quote = bool(QUOTE.search(clause))
    if quote and Q.search(clean):
        return "DQ"
    # end if
    if quote and IMP.match(clean):
        return "DI"
    # end if
    if quote:
        return "DS"
    # end if
    if Q.search(clean):
        return "NQ"
    # end if
    return "N"
# end def


# end usable
def usable(r):
    """过滤断在半句的碎片。"""
    t = r["clause"].strip()
    if len(r["clause_clean"]) < 3:
        return False
    # end if
    if t.endswith(("，", "、")) and len(r["clause_clean"]) < 6:
        return False
    # end if
    return True
# end def


# end pick
def pick(pool, n, rng):
    """层内按书轮转抽取，保证文风覆盖。"""
    by_book = {}
    for r in pool:
        by_book.setdefault(r["book"], []).append(r)
    # end for
    for v in by_book.values():
        rng.shuffle(v)
    # end for
    books = sorted(by_book)
    out = []
    while len(out) < n and any(by_book[b] for b in books):
        for b in books:
            if len(out) >= n:
                break
            # end if
            if by_book[b]:
                out.append(by_book[b].pop())
            # end if
        # end for
    # end while
    return out
# end def


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(DATA, "annotation_v4.csv"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = json.load(open(SRC, encoding="utf-8"))
    pools = {}
    for r in rows:
        if not usable(r):
            continue
        # end if
        pools.setdefault(signal(r["clause"], r["clause_clean"]), []).append(r)
    # end for

    rng = random.Random(args.seed)
    picked = []
    for key, quota in QUOTA.items():
        pool = pools.get(key, [])
        take = pick(list(pool), quota, rng)
        picked += take
        print(f"  {key:3s}: 取 {len(take):3d} / 可用 {len(pool)}")
    # end for

    if len(picked) < args.n:
        picked_ids = {id(r) for r in picked}
        rest = [r for r in rows if usable(r) and id(r) not in picked_ids]
        rng.shuffle(rest)
        picked += rest[:args.n - len(picked)]
        print(f"  补齐 {args.n - len(picked)} 条")
    # end if

    picked.sort(key=lambda r: (r["book"], r["unit"], r["idx"]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["#", "书", "子句", "信号"])
        for i, r in enumerate(picked, 1):
            w.writerow([i, r["book"], r["clause"],
                        signal(r["clause"], r["clause_clean"])])
        # end for
    # end with

    print(f"\n合计 {len(picked)} 条 → {args.out}")


if __name__ == "__main__":
    main()
# end if
