"""期望向量量化验收：把连续预测落成 5 档，输出混淆矩阵 + 边界带清单。

真值是 5 档离散（+1 / +0.5 / 0 / -0.5 / -1），所以验收不看绝对数值，
只看「落到哪一档」和「错得有多远」。

两条预测路径：
  ridge  线性回归 e        → 连续值，可算 MAE
  prob   3 类(A/N/R) 分类  → e = P(A) - P(R)，域 [−1, +1]

用法：
  python scripts/quant_report.py              # 有 fastembed 就叠 bge 嵌入
  python scripts/quant_report.py --surface    # 强制只用表面特征

产物写到 reports/：
  quant_report.md        人看的报告
  boundary_samples.csv   边界带清单（人工判那 20 条）
  confusion.csv          逐样本预测
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
from collections import Counter

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
REPORT = os.path.join(os.path.dirname(__file__), "..", "reports")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", ".cache")
CSVS = ("expect-aligned-50a.csv", "expect-aligned-50b.csv")

LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)
CLASS3 = ("R", "N", "A")
BAND = (0.15, 0.40)
SEED = 0
N_FOLD = 5
LAM = 0.5

ANS = re.compile(r"^(是|对|嗯|好|不|没错|明白|当然|行|可以|哦|喔|谢|嘛)")
Q = re.compile(r"[？?]|(吗|呢|什么|怎么|多少|谁|哪|是否|吧)$")
IMP = re.compile(r"^(把|别|不要|不许|不准|请|给我|去|快|站住|站好|走开|听着|放下|"
                 r"向左|向右|向前|向后)")
QUOTE = re.compile(r"[「」『』“”\"]")


# end load
def load(names=None):
    rows = []
    for name in (names or CSVS):
        path = name if os.path.isabs(name) else os.path.join(DATA, name)
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows.append({
                    "book": r["书"],
                    "idx": r["#"],
                    "text": r["子句"],
                    "prev": r.get("前", ""),
                    "e": float(r["e_语"]),
                })
            # end for
        # end with
    # end for
    return rows
# end def


# end surface_features
def surface_features(s, prev):
    """表面特征。引号 = 「这句是人说的话」，是 N 的最强排除项。"""
    q = 1.0 if Q.search(s) else 0.0
    quote = 1.0 if QUOTE.search(s) else 0.0
    return [q, 1.0 if ANS.match(s) else 0.0,
            1.0 if IMP.match(s) else 0.0, min(len(s), 30) / 30.0,
            1.0 if "你" in s else 0.0,
            1.0 if prev and Q.search(prev) else 0.0,
            1.0 if prev and Q.search(prev) and not Q.search(s) else 0.0,
            quote,
            quote * q,
            quote * (1.0 - q)]
# end def


# end embed
def embed(texts):
    try:
        from fastembed import TextEmbedding
    except ImportError:
        return None, "fastembed 未安装"
    # end try
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        model = TextEmbedding("BAAI/bge-small-zh-v1.5", cache_dir=CACHE_DIR)
        E = np.array(list(model.embed(texts)))
    except Exception as exc:  # 模型下载失败 / 离线
        return None, f"bge 不可用：{type(exc).__name__}"
    # end try
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return E, "BAAI/bge-small-zh-v1.5"
# end def


# end quantize
def quantize(e):
    return LEVELS[int(np.argmin(np.abs(np.asarray(LEVELS) - e)))]
# end def


# end bucket3
def bucket3(e):
    return "A" if e >= 0.25 else ("N" if e > -0.25 else "R")
# end def


# end ridge
def ridge(X, Y, w=None):
    if w is None:
        A = X.T @ X
        b = X.T @ Y
    else:
        Xw = X * w[:, None]
        A = Xw.T @ X
        b = Xw.T @ Y
    # end if
    return np.linalg.solve(A + LAM * np.eye(X.shape[1]), b)
# end def


# end softmax
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(axis=1, keepdims=True)
# end def


# end oof
def oof(X, target, n_out, kind, w=None):
    """5 折 out-of-fold 预测，返回连续分数（n, n_out）。"""
    n = len(X)
    rng = np.random.default_rng(SEED)
    folds = np.array_split(rng.permutation(n), N_FOLD)
    out = np.zeros((n, n_out))
    for k in range(N_FOLD):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(N_FOLD) if j != k])
        W = ridge(X[tr], target[tr], w[tr] if w is not None else None)
        Z = X[te] @ W
        out[te] = Z if kind == "linear" else softmax(Z)
    # end for
    return out
# end def


# end build_matrix
def build_matrix(rows, use_embed, pair=False):
    """表面特征 + 可选 bge 嵌入；pair=True 时把 prev 也编码进来。"""
    F = np.array([surface_features(r["text"], r["prev"]) for r in rows]) * 2.0
    if not use_embed:
        return F, "surface"
    # end if
    E, tag = embed([r["text"] for r in rows])
    if E is None:
        return F, f"surface（{tag}）"
    # end if
    if not pair:
        return np.hstack([E, F]), tag
    # end if
    Ep, _ = embed([r["prev"] or "。" for r in rows])
    if Ep is None:
        return np.hstack([E, F]), tag
    # end if
    sim = (E * Ep).sum(axis=1, keepdims=True)
    return np.hstack([E, Ep, sim, F]), f"{tag} + prev 嵌入 + 相似度"
# end def


# end sample_weights
def sample_weights(e_true):
    """按 A/N/R 反频率加权，把少数类（R）抬起来。"""
    cnt = Counter(bucket3(v) for v in e_true)
    n = len(e_true)
    return np.array([n / (len(cnt) * cnt[bucket3(v)]) for v in e_true])
# end def


# end predict
def predict(rows, X, w=None):
    """两条路径的 out-of-fold 预测。"""
    e_true = np.array([r["e"] for r in rows])
    p_reg = oof(X, e_true.reshape(-1, 1), 1, "linear", w).ravel()
    y3 = np.array([[1.0 if bucket3(v) == c else 0.0 for c in CLASS3] for v in e_true])
    P = oof(X, y3, 3, "multi", w)
    return {"ridge": p_reg, "prob": P[:, 2] - P[:, 0]}, e_true
# end def


# end score
def score(e_true, pred):
    """档位化之后的四个指标；符号反转比数值误差严重。"""
    qt = np.array([quantize(v) for v in e_true])
    qp = np.array([quantize(v) for v in pred])
    step = np.rint((qp - qt) / 0.5).astype(int)
    return {
        "acc": float((qp == qt).mean()),
        "adjacent": int((np.abs(step) == 1).sum()),
        "cross": int((np.abs(step) >= 2).sum()),
        "flip": int(((np.sign(qt) * np.sign(qp)) < 0).sum()),
        "mae": float(np.abs(pred - e_true).mean()),
        "std": float(pred.std()),
        "collapse": float((np.abs(pred) < BAND[0]).mean()),
        "qt": qt,
        "qp": qp,
    }
# end def


# end conf_table
def conf_table(C, labels, numeric=True):
    fmt = (lambda v: f"{v:+.1f}") if numeric else (lambda v: str(v))
    head = "真值＼预测 | " + " | ".join(fmt(v) for v in labels) + " | 合计"
    sep = " | ".join(["---"] * (len(labels) + 2))
    lines = ["| " + head + " |", "| " + sep + " |"]
    for i, v in enumerate(labels):
        cells = " | ".join(str(x) if x else "·" for x in C[i])
        lines.append(f"| **{fmt(v)}** | {cells} | {C[i].sum()} |")
    # end for
    return "\n".join(lines)
# end def


# end level_index
def level_index(v):
    return int(np.argmin(np.abs(np.asarray(LEVELS) - v)))
# end def


# end boundary
def boundary(pred, qt):
    lo, hi = BAND
    idx = [i for i in range(len(pred)) if lo <= abs(pred[i]) <= hi]
    lv1 = [i for i in idx if abs(qt[i]) >= 1.0]
    lv2 = [i for i in idx if abs(qt[i]) < 1.0]
    return idx, lv1, lv2
# end def


# end band_table
def band_table(rows, pred, qt, idx):
    lines = ["| # | 书 | 子句 | 前 | 真值 | 预测 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for i in idx:
        r = rows[i]
        t = r["text"]
        p = r["prev"] or ""
        tail_t = "…" if len(t) > 34 else ""
        tail_p = "…" if len(p) > 18 else ""
        lines.append(f"| {r['idx']} | {r['book']} | {t[:34]}{tail_t} "
                     f"| {p[:18]}{tail_p} | {qt[i]:+.1f} | {pred[i]:+.2f} |")
    # end for
    return "\n".join(lines)
# end def


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", action="store_true", help="强制只用表面特征")
    ap.add_argument("--balanced", action="store_true", help="按 A/N/R 反频率加权")
    ap.add_argument("--pair", action="store_true", help="把 prev 嵌入并入特征")
    ap.add_argument("--main-path", default="prob", choices=("prob", "ridge"))
    ap.add_argument("--src", default=None, help="CSV 文件名，逗号分隔；默认同口径 100 条")
    ap.add_argument("--out", default=None, help="报告输出目录，默认 reports/")
    args = ap.parse_args()

    rows = load(args.src.split(",") if args.src else None)
    out_dir = args.out or REPORT
    os.makedirs(out_dir, exist_ok=True)
    e_true = np.array([r["e"] for r in rows])

    X, tag = build_matrix(rows, use_embed=not args.surface, pair=args.pair)
    w = sample_weights(e_true) if args.balanced else None
    preds, _ = predict(rows, X, w)
    scores = {k: score(e_true, v) for k, v in preds.items()}

    scores_surf = None
    Xs, _ = build_matrix(rows, use_embed=False)
    if Xs.shape != X.shape:
        ps, _ = predict(rows, Xs, w)
        scores_surf = {k: score(e_true, v) for k, v in ps.items()}
    # end if

    path = args.main_path
    pred = preds[path]
    qt = scores[path]["qt"]
    qp = scores[path]["qp"]
    idx, lv1, lv2 = boundary(pred, qt)

    C5 = np.zeros((5, 5), int)
    for a, b in zip(qt, qp):
        C5[level_index(a)][level_index(b)] += 1
    # end for

    ct = [bucket3(v) for v in e_true]
    cp = [bucket3(v) for v in pred]
    C3 = np.zeros((3, 3), int)
    for a, b in zip(ct, cp):
        C3[CLASS3.index(a)][CLASS3.index(b)] += 1
    # end for

    lv1_honest = sum(1 for _ in lv2)
    honest = lv1_honest / max(len(idx), 1)
    dist = Counter(f"{v:+.1f}" for v in e_true)

    L = []
    L.append("# 期望向量量化验收报告\n")
    L.append(f"- 数据：{len(rows)} 条同口径（{' + '.join(CSVS)}）")
    L.append(f"- 特征：{tag}")
    L.append(f"- 折数：{N_FOLD}，seed {SEED}，λ {LAM}，全部 out-of-fold")
    L.append(f"- 主路径：`{path}`；边界带：|pred| ∈ [{BAND[0]}, {BAND[1]}]")
    L.append(f"- 真值分布：{dict(dist)}\n")

    L.append("## 一、两条路径对比\n")
    L.append("| 指标 | ridge 回归 e | prob = P(A)−P(R) |")
    L.append("| --- | --- | --- |")
    for key, name in (("acc", "档位准确率"), ("adjacent", "相邻错（差一档）"),
                      ("cross", "跨档错（差≥2 档）"), ("flip", "符号反转"),
                      ("mae", "MAE"), ("std", "预测值 std"),
                      ("collapse", "塌缩 |pred|<0.15")):
        a, b = scores["ridge"][key], scores["prob"][key]
        if key in ("acc", "collapse"):
            L.append(f"| {name} | {a * 100:.0f}% | {b * 100:.0f}% |")
        elif key in ("adjacent", "cross", "flip"):
            L.append(f"| {name} | {int(a)} | {int(b)} |")
        else:
            L.append(f"| {name} | {a:.3f} | {b:.3f} |")
        # end if
    # end for
    if scores_surf:
        L.append(f"\n纯表面特征对照：档位准确率 "
                 f"ridge {scores_surf['ridge']['acc'] * 100:.0f}% / "
                 f"prob {scores_surf['prob']['acc'] * 100:.0f}%")
    # end if

    L.append("\n## 二、档位混淆矩阵（主路径）\n")
    L.append(conf_table(C5, LEVELS))
    L.append("\n行 = 真值，列 = 预测。`·` = 0 条。\n")

    L.append("## 三、三类混淆矩阵（A/N/R）\n")
    L.append(conf_table(C3, CLASS3, numeric=False))

    L.append(f"\n## 四、边界带：{len(idx)} 条\n")
    L.append(f"- 真值 ±1.0 却落在带内：**{len(lv1)}** 条 → 该确定的地方犹豫，优先看")
    L.append(f"- 真值 0 / ±0.5 落在带内：**{len(lv2)}** 条 → 人和模型一起犹豫，属正常")
    L.append(f"- 诚实模糊率：{honest * 100:.0f}%\n")

    if lv1:
        L.append("### 一级清单（真值 ±1.0，模型却没把握）\n")
        L.append(band_table(rows, pred, qt, lv1))
        L.append("")
    # end if
    if lv2:
        L.append("### 二级清单（真值 0 / ±0.5）\n")
        L.append(band_table(rows, pred, qt, lv2))
        L.append("")
    # end if

    L.append("## 五、自动提示\n")
    notes = []
    better = "prob" if scores["prob"]["acc"] >= scores["ridge"]["acc"] else "ridge"
    notes.append(f"- 档位准确率更高的是 `{better}`。")
    s = scores[path]
    if s["flip"]:
        notes.append(f"- 有 {s['flip']} 条符号反转（把开期待判成还期待），这比数值误差严重。")
    # end if
    if s["collapse"] > 0.5:
        notes.append(f"- {s['collapse'] * 100:.0f}% 的预测落在 |e|<0.15，模型倾向不表态。")
    # end if
    if s["cross"] > s["adjacent"] and s["collapse"] < 0.5:
        notes.append("- 跨档错多于相邻错，说明误差不是「幅度不够」，而是判错方向。")
    elif s["cross"] > s["adjacent"]:
        notes.append("- 跨档错多于相邻错，且塌缩高：多数是「该表态的给了 0」，强度不敢表。")
    # end if
    L.append("\n".join(notes))

    md = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "quant_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    # end with

    with open(os.path.join(out_dir, "boundary_samples.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["分级", "严重度", "#", "书", "子句", "前", "真值", "预测"])
        for i in sorted(idx, key=lambda i: -abs(pred[i] - qt[i])):
            lv = "一级" if abs(qt[i]) >= 1.0 else "二级"
            w.writerow([lv, round(abs(pred[i] - qt[i]), 3), rows[i]["idx"], rows[i]["book"],
                        rows[i]["text"], rows[i]["prev"], qt[i], round(float(pred[i]), 4)])
        # end for
    # end with

    with open(os.path.join(out_dir, "preds.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["#", "书", "子句", "真值", "ridge", "prob"])
        for i, r in enumerate(rows):
            w.writerow([r["idx"], r["book"], r["text"], r["e"],
                        round(float(preds["ridge"][i]), 4), round(float(preds["prob"][i]), 4)])
        # end for
    # end with

    print(md)
# end def


if __name__ == "__main__":
    main()
# end if

