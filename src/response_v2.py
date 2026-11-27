"""反应向量 v2：bge-large 嵌入 + 表面特征。

输入一句中文小说对白 → (r_语, r_动)。

需要 bge-large-zh-v1.5 的 embeddings 服务（OpenAI 兼容）：

    python scripts/train_v2.py            # 训练
    from response_v2 import load, predict
    m = load("models/response_v2.json")
    predict(m, "你不冷啊？")

默认服务地址 http://172.17.176.1:8000/v1/embeddings，可用环境变量 RESPONSE_API 覆盖。
"""

import json
import os
import urllib.request

from response import features

API = os.environ.get("RESPONSE_API", "http://172.17.176.1:8000/v1/embeddings")
EMBED_MODEL = "bge-large-zh-v1.5"
BATCH = 32


# end embed
def embed(texts, endpoint=None):
    """调 bge-large 服务拿嵌入，自动分批（服务端上限 32 条/请求）。"""
    endpoint = endpoint or API
    out = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        body = json.dumps({"input": batch, "model": EMBED_MODEL}).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out.append([x["embedding"] for x in json.load(r)["data"]])
        # end with
    # end for
    return [v for chunk in out for v in chunk]
# end def


# end normalize
def normalize(vecs):
    import math
    out = []
    for v in vecs:
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    # end for
    return out
# end def


# end load
def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
# end def


# end predict
def predict(model, text, endpoint=None):
    """单句推理。"""
    return predict_batch(model, [text], endpoint)[0]
# end def


# end predict_batch
def predict_batch(model, texts, endpoint=None):
    E = normalize(embed(texts, endpoint))
    out = []
    for v, t in zip(E, texts):
        f = features(t)
        r1 = sum(w * x for w, x in zip(model["w_emb_语"], v)) + \
             sum(w * x for w, x in zip(model["w_surf_语"], f))
        r2 = sum(w * x for w, x in zip(model["w_emb_动"], v)) + \
             sum(w * x for w, x in zip(model["w_surf_动"], f))
        out.append({"r_语": round(r1, 4), "r_动": round(r2, 4)})
    # end for
    return out
# end def
