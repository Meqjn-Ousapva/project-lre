"""批量生成 bge-large 嵌入并缓存。

用法：
  python scripts/build_embeddings.py
  RESPONSE_API=http://... python scripts/build_embeddings.py
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from response_v2 import embed, normalize

DATA = os.path.join(HERE, "..", "data")


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(DATA, "response_plus.csv"))
    ap.add_argument("--out", default=os.path.join(DATA, "emb_large_plus.npy"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.src, encoding="utf-8-sig")))
    texts = [r["子段"] for r in rows]
    print(f"{len(texts)} 条，调 bge-large…")
    vecs = normalize(embed(texts))
    E = np.array(vecs)
    np.save(args.out, E)
    print(f"嵌入 {E.shape} → {args.out}")


if __name__ == "__main__":
    main()
# end if
