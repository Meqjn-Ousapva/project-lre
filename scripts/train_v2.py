"""训练反应向量 v2：bge-large 嵌入 + 表面特征。

用法：
  python scripts/train_v2.py
  python scripts/train_v2.py --lam 1 --c-weight -0.5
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


# end evaluate
def evaluate(X, y, lam, name):
    rng = np.random.default_rng(SEED)
    idx = np.array_split(rng.permutation(len(X)), N_FOLD)
    pred = np.zeros(len(X))
    for k in range(N_FOLD):
        te = idx[k]
        tr = np.concatenate([idx[j] for j in range(N_FOLD) if j != k])
        pred[te] = X[te] @ ridge(X[tr], y[tr], lam)
    # end for

    def bucket(v):
        return 0 if -0.2 < v < 0.2 else (1 if v > 0 else -1)

    by = np.array([bucket(v) for v in y])
    bp = np.array([bucket(v) for v in pred])
    m = np.abs(y) > 0.2
    print(f"  {name}: 方向 {(np.sign(pred[m]) == np.sign(y[m])).mean() * 100:5.1f}%"
          f" | 分档 {(by == bp).mean() * 100:5.1f}%"
          f" | MAE {np.abs(pred - y).mean():.3f}")
# end def


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(DATA, "response_plus.csv"))
    ap.add_argument("--emb", default=os.path.join(DATA, "emb_large_plus.npy"))
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--c-weight", type=float, default=-0.5)
    ap.add_argument("--save", default=os.path.join(HERE, "..", "models", "response_v2.json"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.src, encoding="utf-8-sig")))
    E = np.load(args.emb)
    if len(rows) != len(E):
        raise SystemExit(f"行数不匹配：{len(rows)} vs {len(E)}")
    # end if
    F = np.array([features(r["子段"]) for r in rows])
    X = np.hstack([E, F])
    y1 = np.array([float(r["r_语"]) for r in rows])
    y2 = np.array([float(r["r_动"]) for r in rows])

    print(f"{len(rows)} 条，{X.shape[1]} 维，λ={args.lam}")
    evaluate(X, y1, args.lam, "r_语")
    evaluate(X, y2, args.lam, "r_动")

    W1 = ridge(X, y1, args.lam)
    W2 = ridge(X, y2, args.lam)
    n = E.shape[1]
    model = {
        "version": "2.1",
        "embed_model": "bge-large-zh-v1.5",
        "embed_dim": n,
        "features": FEATURE_NAMES,
        "w_emb_语": [round(float(v), 6) for v in W1[:n]],
        "w_surf_语": [round(float(v), 6) for v in W1[n:]],
        "w_emb_动": [round(float(v), 6) for v in W2[:n]],
        "w_surf_动": [round(float(v), 6) for v in W2[n:]],
        "meta": {"n": len(rows), "lam": args.lam, "c_weight": args.c_weight},
    }
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    with open(args.save, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)
    # end with
    print(f"\n→ {args.save}")


if __name__ == "__main__":
    main()
# end if
