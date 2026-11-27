"""训练 LRE：bge-large 嵌入 + 表面特征，二分类（open / neutral）。

输出 models/lre.json（无负数，带阈值）。

用法：
  python scripts/train_lre.py
  python scripts/train_lre.py --lam 1 --threshold 0.4
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from response import FEATURE_NAMES, features

DATA = os.path.join(HERE, "..", "data")
N_FOLD = 5
SEED = 0


# end ridge
def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
# end def


# end oof
def oof(X, y, lam):
    rng = np.random.default_rng(SEED)
    idx = np.array_split(rng.permutation(len(X)), N_FOLD)
    pred = np.zeros(len(X))
    for k in range(N_FOLD):
        te = idx[k]
        tr = np.concatenate([idx[j] for j in range(N_FOLD) if j != k])
        pred[te] = X[te] @ ridge(X[tr], y[tr], lam)
    # end for
    return pred
# end def


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(DATA, "response_lre.csv"))
    ap.add_argument("--emb", default=os.path.join(DATA, "emb_large_plus.npy"))
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--save", default=os.path.join(HERE, "..", "models", "lre.json"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.src, encoding="utf-8-sig")))
    E = np.load(args.emb)
    if len(rows) != len(E):
        raise SystemExit(f"行数不匹配：{len(rows)} vs {len(E)}")
    # end if
    X = np.hstack([E, np.array([features(r["子段"]) for r in rows])])
    y = np.array([float(r["r_语"]) for r in rows])

    pred = oof(X, y, args.lam)
    yy = (y > 0.2).astype(int)

    print(f"{len(rows)} 条，{X.shape[1]} 维，λ={args.lam}")
    print(f"{'阈值':>5s} {'准确率':>7s} {'召回':>7s} {'精确':>7s}")
    best = None
    for th in (0.15, 0.2, 0.3, 0.4, 0.5):
        pp = (pred > th).astype(int)
        acc = (yy == pp).mean()
        rec = ((pp == 1) & (yy == 1)).sum() / max((yy == 1).sum(), 1)
        prec = ((pp == 1) & (yy == 1)).sum() / max((pp == 1).sum(), 1)
        print(f"{th:5.2f} {acc * 100:6.1f}% {rec * 100:6.1f}% {prec * 100:6.1f}%")
        if th == args.threshold:
            best = (acc, rec, prec)
        # end if
    # end for

    W = ridge(X, y, args.lam)
    n = E.shape[1]
    model = {
        "version": "3.0",
        "name": "LRE (Local Response Estimator)",
        "embed_model": "bge-large-zh-v1.5",
        "embed_dim": n,
        "features": FEATURE_NAMES,
        "w_emb": [round(float(v), 6) for v in W[:n]],
        "w_surf": [round(float(v), 6) for v in W[n:]],
        "threshold": args.threshold,
        "meta": {
            "n": len(rows), "lam": args.lam,
            "task": "r_语 ∈ {0, +0.5, +1.0}，无负数",
            "metrics": {"acc": round(float(best[0]), 4),
                        "recall": round(float(best[1]), 4),
                        "precision": round(float(best[2]), 4)} if best else {},
        },
    }
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    with open(args.save, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)
    # end with
    print(f"\n→ {args.save}")


if __name__ == "__main__":
    main()
# end if
