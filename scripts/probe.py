"""线性探针：用 bge 嵌入 + 表面特征，5 折预测 A/N/R。

  HF_ENDPOINT=https://hf-mirror.com python scripts/probe.py
"""
import csv
import os
import re
import sys

import numpy as np
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

ANS = re.compile(r"^(是|对|嗯|好|不|没错|明白|当然|行|可以|哦|喔|谢|嘛)")
Q = re.compile(r"[？?]|(吗|呢|什么|怎么|多少|谁|哪|是否|吧)$")
IMP = re.compile(r"^(把|别|不要|不许|不准|请|给我|去|快|站住|站好|走开|听着|放下|"
                 r"向左|向右|向前|向后)")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def load():
    rows = []
    for name in ("expect-aligned-50a.csv", "expect-aligned-50b.csv"):
        path = os.path.join(DATA, name)
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            rows.append((r["子句"], float(r["e_语"]), r["前"]))
    return rows


def features(s, prev):
    return [1.0 if Q.search(s) else 0.0, 1.0 if ANS.match(s) else 0.0,
            1.0 if IMP.match(s) else 0.0, min(len(s), 30) / 30.0,
            1.0 if "你" in s else 0.0,
            1.0 if prev and Q.search(prev) else 0.0,
            1.0 if prev and Q.search(prev) and not Q.search(s) else 0.0]


def bucket(e):
    return "A" if e >= 0.25 else ("N" if e > -0.25 else "R")


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from fastembed import TextEmbedding

    rows = load()
    model = TextEmbedding("BAAI/bge-small-zh-v1.5")
    E = np.array(list(model.embed([r[0] for r in rows])))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    F = np.array([features(r[0], r[2]) for r in rows])
    X = np.hstack([E, F * 2.0])
    y = np.array([bucket(r[1]) for r in rows])
    classes = ["A", "N", "R"]
    Y = np.eye(3)[[classes.index(v) for v in y]]
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(len(X)), 5)
    conf = np.zeros((3, 3), int)
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        W = np.linalg.solve(X[tr].T @ X[tr] + 0.5 * np.eye(X.shape[1]), X[tr].T @ Y[tr])
        pred = (X[te] @ W).argmax(1)
        for i, j in zip([classes.index(v) for v in y[te]], pred):
            conf[i][j] += 1
    print("分布:", Counter(y))
    print(f"准确率: {conf.trace() / conf.sum() * 100:.1f}%")
    for i, c in enumerate(classes):
        print(f"  {c}: 精确 {conf[i][i] / max(conf[:, i].sum(), 1) * 100:.0f}%  "
              f"召回 {conf[i][i] / max(conf[i].sum(), 1) * 100:.0f}%")


if __name__ == "__main__":
    main()
