"""LRE — Local Response Estimator（单段反应估计）。

一句话 → r_语 ∈ [0, 1]：

    r_语 ≥ 阈值   这句在向我要东西（开期待）
    r_语 < 阈值   中立，不向我要东西

注意：**只输出非负值**。「还债」不在这一层判断——那些 r≈0 的子段，
要靠上层把多个子段联动起来，才能看出它们在还哪一笔债。

用法：
    import sys; sys.path.insert(0, "src")
    from lre import load, score, label

    m = load("models/lre.json")
    score(m, "你不冷啊？")        # 0.94
    label(m, "你不冷啊？")        # 'open'
    label(m, "北京只有这么一个好地方，")  # 'neutral'
"""

import json
import os

from response import features
from response_v2 import embed, normalize


# end load
def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
# end def


# end score
def score(model, text, endpoint=None):
    """返回 r_语，[0, 1] 区间。"""
    return score_batch(model, [text], endpoint)[0]
# end def


# end analyze_batch
def analyze_batch(model, texts, endpoint=None):
    """返回 [{'r_语': float, 'r_动': float}]，都截断到 [0, 1]。"""
    E = normalize(embed(texts, endpoint))
    out = []
    for v, t in zip(E, texts):
        f = features(t)
        r1 = sum(w * x for w, x in zip(model["w_emb"], v)) + \
             sum(w * x for w, x in zip(model["w_surf"], f))
        r2 = sum(w * x for w, x in zip(model["w_emb_动"], v)) + \
             sum(w * x for w, x in zip(model["w_surf_动"], f))
        # r_动 取反：要求对方做 = 开期待（正），自己去做 = 还期待（负）
        out.append({"r_语": round(max(0.0, min(1.0, r1)), 4),
                    "r_动": round(max(-1.0, min(1.0, -r2)), 4)})
    # end for
    return out
# end def


# end score_batch
def score_batch(model, texts, endpoint=None):
    """只返回 r_语 列表。"""
    return [x["r_语"] for x in analyze_batch(model, texts, endpoint)]
# end def


# end label
def label(model, text, endpoint=None):
    """返回 'open' 或 'neutral'。"""
    th = model.get("threshold", 0.4)
    return "open" if score(model, text, endpoint) >= th else "neutral"
# end def


# end label_action
def label_action(model, text, endpoint=None):
    """返回 'act'（说话人要做）或 'none'。"""
    th = model.get("threshold_动", 0.2)
    return "act" if analyze_batch(model, [text], endpoint)[0]["r_动"] >= th else "none"
# end def
