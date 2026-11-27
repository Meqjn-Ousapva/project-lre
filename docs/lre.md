# LRE — 单段反应估计

## 定位

LRE 只做一件事：**判断一段对白有没有在向听者要东西。**

```
r_语 ∈ [0, 1]     ≥ 阈值 → open（开期待）
                  < 阈值 → neutral（中立）
```

**没有负数。** 「还债」不属于这一层——那些 `r≈0` 的子段，要靠上层把多个子段联动起来，才能看出它们在还哪一笔债。

这个分工是刻意的：单段判断后向（在回应谁）是死胡同，实测 Q2 加进来后标注一致性从 77% 掉到 53%，负样本从 42% 缩到 3%。

## 调用

```python
import sys
sys.path.insert(0, "src")
from lre import load, score, label, score_batch

m = load("models/lre.json")

score(m, "你不冷啊？")               # 0.94
label(m, "你不冷啊？")               # 'open'
label(m, "北京只有这么一个好地方，")   # 'neutral'
```

依赖 bge-large-zh 的 embeddings 服务（OpenAI 兼容），默认 `http://172.17.176.1:8000/v1/embeddings`，可用环境变量 `RESPONSE_API` 覆盖。

## 标注口径（v5）

三题，但只有 Q1/Q3 影响输出：

```
Q1 听到这句，你会开口回应吗？
  A = 会，他在问我（含反问）      → r_语 = 1.0
  B = 会，他在叫我或招呼我        → r_语 = 0.5
  C = 不会，他在讲他自己的事      → r_语 = 0.0

Q2 这句像是在回应你吗？          ← 不进入模型，只作为「可能还债」的标记留给上层
Q3 他在让你做什么吗？            ← 动作维，独立
```

Q2 的标注结果（121 条判为「像在回应」）作为 `is_resp` 字段存在 `data/response_lre.csv` 里，供联动层使用。

## 性能（1075 条，5 折 out-of-fold）

特征 = bge-large 1024 维 + 10 维表面规则，λ=1。

| 阈值 | 准确率 | 正召回 | 精确 |
| --- | --- | --- | --- |
| 0.15 | 77.5% | 98.7% | 73.9% |
| 0.20 | 81.0% | 97.8% | 77.6% |
| 0.30 | 84.0% | 93.1% | 83.2% |
| **0.40** | **84.7%** | **87.1%** | **88.2%** |
| 0.50 | 84.0% | 80.1% | 93.2% |

默认阈值 **0.4**。栈场景建议偏召回（0.3），误报的代价是栈多 push 一笔，漏报的代价是整段期待丢失。

数据分布：正 669 / 零 406，全判零基线 37.8%。

## 模型文件

`models/lre.json`：`w_emb`（1024）+ `w_surf`（10）+ `threshold`。

推理 = `clip(dot(w_emb, embed(text)) + dot(w_surf, features(text)), 0, 1)`。

## 已知限制

1. **需要 embeddings 服务**，无法纯离线。
2. **精确率 88%**：约 12% 的中立句会被误报为 open。
3. **训练集过采样**：疑问/祈使/陈述/半句各 250 条强行拉平，真实分布中 open 的比例会更低。
4. **责备靠词表**，换个作者的骂法认不出。
5. **不做还债判断**，这是设计决定，见开头。

## 重新训练

```bash
python scripts/aggregate_probe1000b.py      # 汇总双向标注
python scripts/build_lre_dataset.py         # r_语 = Q1 only
python scripts/build_embeddings.py          # bge-large 嵌入
python scripts/train_lre.py                 # 训练 + 阈值扫描 + 保存
```
