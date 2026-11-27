"""训练反应向量模型：5 折评估 + 保存全量权重。

用法：
  python scripts/train_response.py
  python scripts/train_response.py --save models/response.json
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
SRC = os.path.join(DATA, "response_1000.csv")

N_FOLD = 5
SEED = 0


# end ridge
def ridge(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
# end def


# end evaluate
def evaluate(X, y, lam, target):
    rng = np.random.default_rng(SEED)
    folds = np.array_split(rng.permutation(len(X)), N_FOLD)
    pred = np.zeros(len(X))
    for k in range(N_FOLD):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(N_FOLD) if j != k])
        W = ridge(X[tr], y[tr].reshape(-1, 1), lam)
        pred[te] = (X[te] @ W).ravel()
    # end for

    mae = float(np.abs(pred - y).mean())
    m = np.abs(y) > 0.25
    sign_acc = float((np.sign(pred[m]) == np.sign(y[m])).mean()) if m.sum() else 0.0

    def bucket(v):
        return 1 if v > 0.25 else (-1 if v < -0.25 else 0)

    qy = np.array([bucket(v) for v in y])
    qp = np.array([bucket(v) for v in pred])
    print(f"  {target}: MAE {mae:.3f} | 方向 {sign_acc * 100:.1f}% | "
          f"分档 {float((qy == qp).mean()) * 100:.1f}% | 基线 {float((qy == 0).mean()) * 100:.1f}%")
    return mae
# end def


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--save", default=os.path.join(HERE, "..", "models", "response.json"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.src, encoding="utf-8-sig")))
    X = np.array([features(r["子段"]) for r in rows])
    y1 = np.array([float(r["r_语"]) for r in rows])
    y2 = np.array([float(r["r_动"]) for r in rows])

    print(f"{len(rows)} 条，{X.shape[1]} 维特征，λ={args.lam}，{N_FOLD} 折")
    evaluate(X, y1, args.lam, "r_语")
    evaluate(X, y2, args.lam, "r_动")

    W1 = ridge(X, y1.reshape(-1, 1), args.lam).ravel()
    W2 = ridge(X, y2.reshape(-1, 1), args.lam).ravel()

    model = {
        "version": "1.1",
        "features": FEATURE_NAMES,
        "w_语": [round(float(v), 6) for v in W1],
        "b_语": 0.0,
        "w_动": [round(float(v), 6) for v in W2],
        "b_动": 0.0,
        "meta": {"n": len(rows), "lam": args.lam, "source": os.path.basename(args.src)},
    }
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    with open(args.save, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=1)
    # end with
    print(f"\n权重已保存 → {args.save}")
    print("特征权重：")
    for name, w1, w2 in zip(FEATURE_NAMES, W1, W2):
        print(f"  {name:<10s} 语 {w1:+.3f}   动 {w2:+.3f}")
    # end for


if __name__ == "__main__":
    main()
# end if
