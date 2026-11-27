"""反应向量（Response Vector）推理。

单句中文对白 → (r_语, r_动)：

    r_语 > 0   对方在问我/命令我，我欠一个回应
    r_语 < 0   对方在讲他自己的事，我不用开口
    r_动 > 0   对方要求我做事

模型就是一个线性权重 + 8 个表面特征，权重存在 models/response.json。

用法：
    from response import load, predict

    model = load("models/response.json")
    print(predict(model, "你不冷啊？"))
    # {'r_语': 0.92, 'r_动': 0.03}
"""

import json
import re

IMP_PREFIX = ("把", "别", "不要", "不许", "不准", "请", "给我", "去", "快",
              "站住", "走开", "听着", "放下", "向左", "向右",
              "跪下", "住手", "住口", "闭嘴", "安静", "滚", "停", "起来",
              "坐下", "过来", "出去", "站好", "敬礼")
ANS_PREFIX = ("是", "对", "嗯", "好", "不", "没错", "明白", "当然",
              "行", "可以", "哦", "喔")

# 责备：负面评价词。夸人（太老实/太妙）不在此列。
SCOLD_WORDS = ("没规矩", "不像话", "岂有此理", "胡说", "放肆", "反了", "混账",
               "混蛋", "不要脸", "没出息", "不知好歹", "住口", "闭嘴", "没教养",
               "讨厌", "该死", "荒唐", "丢人", "耻辱")
# 质问式责备：「怎么敢」「也配」
CHALLENGE = re.compile(r"怎么敢|凭什么|还敢|也敢|也配|胆敢|竟敢")

FEATURE_NAMES = [
    "含问号", "含引号", "祈使开头", "应答词开头", "含你您",
    "感叹号结尾", "长度", "引号×问号", "责备词", "质问",
]


# end features
def features(s):
    """10 维表面特征。训练和推理必须用同一个函数。"""
    q = "？" in s or "?" in s
    quote = any(ch in s for ch in "「」『』“”\"")
    exclaim = s.endswith(("！", "!"))
    scold = any(w in s for w in SCOLD_WORDS)
    return [
        1.0 if q else 0.0,
        1.0 if quote else 0.0,
        1.0 if s.startswith(IMP_PREFIX) else 0.0,
        1.0 if s.startswith(ANS_PREFIX) else 0.0,
        1.0 if ("你" in s or "您" in s) else 0.0,
        1.0 if exclaim else 0.0,
        min(len(s), 30) / 30.0,
        1.0 if quote and q else 0.0,
        1.0 if scold else 0.0,
        1.0 if CHALLENGE.search(s) else 0.0,
    ]
# end def


# end load
def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
# end def


# end predict
def predict(model, text):
    """返回 {'r_语': float, 'r_动': float}。"""
    x = features(text)
    r1 = sum(w * v for w, v in zip(model["w_语"], x)) + model["b_语"]
    r2 = sum(w * v for w, v in zip(model["w_动"], x)) + model["b_动"]
    return {"r_语": round(r1, 4), "r_动": round(r2, 4)}
# end def


# end predict_batch
def predict_batch(model, texts):
    return [predict(model, t) for t in texts]
# end def
