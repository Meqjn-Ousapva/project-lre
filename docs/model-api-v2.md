# 反应向量模型 v2 — 嵌入版调用文档

## 与 v1 的关系

| | v1（表面特征） | **v2（嵌入版）** |
| --- | --- | --- |
| 表示 | 10 个手写规则 | bge-large-zh 1024 维 + 10 规则 |
| 方向准确率 | 81.1% | **89.7%** |
| MAE | 0.505 | **0.273** |
| 推理依赖 | 纯 Python | 需要 bge-large embeddings 服务 |
| 模型文件 | `models/response.json` | `models/response_v2.json` |

v1 保留作为离线降级方案。**v2 是主力。**

## 快速调用

```python
import sys
sys.path.insert(0, "src")
from response_v2 import load, predict, predict_batch

model = load("models/response_v2.json")

predict(model, "你不冷啊？")
# {'r_语': 0.9076, 'r_动': 0.1108}

predict_batch(model, ["跪下。", "从方才开始就闻到了一股好闻的高汤味"])
# [{'r_语': 0.5073, 'r_动': 0.5274},
#  {'r_语': -0.429,  'r_动': -0.0501}]
```

## 服务依赖

默认 `http://172.17.176.1:8000/v1/embeddings`，OpenAI 兼容格式，模型名 `bge-large-zh-v1.5`。

- 服务端**每次请求最多 32 条**，`embed()` 已自动分批
- 可用环境变量覆盖：`RESPONSE_API=http://... python ...`
- 实测速度约 4.3 条/秒（NPU 加速）

## 模型文件结构

```json
{
  "version": "2.1",
  "embed_model": "bge-large-zh-v1.5",
  "embed_dim": 1024,
  "w_emb_语":  [1024 个浮点],
  "w_surf_语": [10 个浮点],
  "w_emb_动":  [1024 个浮点],
  "w_surf_动": [10 个浮点],
  "meta": {"n": 1075, "lam": 1.0, "c_weight": -0.5}
}
```

推理 = `dot(w_emb, embed(text)) + dot(w_surf, features(text))`。

## 性能（1075 条，5 折 out-of-fold）

| 指标 | v1（表面） | **v2（嵌入）** |
| --- | --- | --- |
| 方向准确率 | 81.1% | **89.7%** |
| 分档准确率 | 66.4% | 73.1% |
| MAE | 0.505 | **0.273** |

对比参照：bge-small 线性探针 80.9%，bge-large 线性探针 86.1%，全判多数类 49.2%。

## 为什么换 bge-large

之前的诊断链：

```
手工特征 81.1%  ┐
bge-small 80.9% ├→ 都卡在 82% 左右，不是巧合
两者结合 81.8%  ┘
```

用分层探针排除了「标签噪声是瓶颈」：只取 5 次采样完全一致的 769 条，探针也只到 82.3%。

换成 1024 维的 bge-large，同一个线性探针直接到 86.1%。**瓶颈在表示容量，不在 `g'`。**

## C 档权重：−0.5 而不是 −1

Q1 的 C 档是「不会开口，他在讲他自己的事」。旧映射给 `r_语 = −1`，但这句话有两种情形：

| 情形 | 该给什么 |
| --- | --- |
| 我问「你妈什么时候走的」，他答「去年秋天死的」 | 强还债，−1 |
| 他自己嘟囔「去年秋天死的」 | 不欠，0 |

单句分不开这两种，所以旧映射把大量普通陈述压成了强负：

```
旧：从方才开始就闻到了一股好闻的高汤味  →  −0.89
新：                                    →  −0.43
```

改成 **C → −0.5** 后，MAE 从 0.371 降到 0.273，方向准确率略升。

## 已知限制

1. **推理需要 API**。离线环境请降级到 v1。
2. **强度仍是粗粒度**。分档准确率 73.1%，±0.5 与 ±1 之间仍常混。
3. **训练集过采样**。疑问/祈使/陈述/半句各 250 条强拉，真实分布里陈述更多。
4. **不处理上下文**。只看单句，刻意如此。
5. **训斥靠词表**。换个作者的骂法就认不出。

## 重新训练

```bash
python scripts/build_response_dataset.py --c-weight -0.5   # 重建标签
python scripts/merge_synthetic.py                          # + 合成训斥
python scripts/build_embeddings.py                         # 调 API 拿嵌入
python scripts/train_v2.py                                 # 训练 + 保存
```
