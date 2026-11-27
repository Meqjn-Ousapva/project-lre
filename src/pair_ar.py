"""A/R 配对：距离筛候选 + 有无内容分流 + 话题选优。

输入一串带 e 值的单元（e>0 开期待、e<0 还期待），输出每个 R 配到了哪个 A。

  .venv-emb/bin/python -m experiments.pair_ar
"""

from __future__ import annotations

import os
import sys

import numpy as np

from speaker_id.config import load_config
from speaker_id.llm import LLMClient, LLMError

WINDOW = 3          # 候选窗口：最近几个未闭合 A
E_EPS = 0.25
_MODEL = None


def _embed(texts: list[str]) -> np.ndarray:
    global _MODEL
    if _MODEL is None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from fastembed import TextEmbedding
        _MODEL = TextEmbedding("BAAI/bge-small-zh-v1.5")
    v = np.array(list(_MODEL.embed(texts)))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def has_content(client: LLMClient, text: str) -> bool:
    user = (f"句子：{text[:60]}\n\n问题：这句回答是\"有内容\"还是\"无内容\"？\n"
            "  有内容 = 提供了对方原本不知道的信息（数字、事实、理由、具体情况）\n"
            "  无内容 = 只是表态、确认、应承、回避（没有新信息）\n"
            '只输出 JSON：{"type":"有内容"|"无内容","why":"10 字内"}')
    try:
        out = client.chat_json([{"role": "system", "content": "你在读中文小说，判断回答有没有给新信息。只输出 JSON。"},
                                {"role": "user", "content": user}],
                               max_tokens=60, cache_tag=f"content:{text[:40]}")
    except LLMError:
        return False
    return str(out.get("type") or "").startswith("有内容")


def pair(units: list[dict], client: LLMClient) -> list[str]:
    pool: list[dict] = []
    out = []
    for u in units:
        e = u["e"]
        if e > E_EPS:
            pool.append({**u, "w": e})     # 未闭合 A，带剩余权重
            continue
        if e >= -E_EPS:
            continue
        cands = pool[-WINDOW:]
        if not cands:
            out.append(f'{u["id"]} 「{u["text"][:14]}」 → 无对应 A')
            continue
        if not has_content(client, u["text"]):
            target = cands[-1]
            how = "邻近"
        else:
            vecs = _embed([u["text"]] + [c["text"] for c in cands])
            sims = vecs[1:] @ vecs[0]
            target = cands[int(np.argmax(sims))]
            how = f"话题({sims.max():.2f})"
        target["w"] -= abs(e)              # 按权递减：一个 A 可以被多个 R 分段还清
        if target["w"] <= E_EPS:
            pool.remove(target)
        out.append(f'{u["id"]} 「{u["text"][:14]}」 → {target["id"]} 「{target["text"][:14]}」 [{how}]')
    return out


def main() -> None:
    client = LLMClient(load_config())
    print("=== 老张 U39–U57 ===")
    zz = [
        {"id": "U39", "text": "《新国文》第三课，找着没有？", "e": 1.0},
        {"id": "U40", "text": "找着了！", "e": -1.0},
        {"id": "U42", "text": "听着！现在要‘提示注意’。", "e": 0.3},
        {"id": "U44", "text": "王德！把腰挺起来！那是‘体育’，懂不懂？", "e": 1.0},
        {"id": "U46", "text": "听着！现在要‘输入概念’。明白不明白？", "e": 1.0},
        {"id": "U47", "text": "明白呀！老师！", "e": -1.0},
        {"id": "U49", "text": "不叫‘老师’，叫‘先生’！为何不记着？该记着！", "e": 0.5},
        {"id": "U51", "text": "燕子自北海道飞过小吕宋……明白不明白？", "e": 1.0},
        {"id": "U52", "text": "明白！老师，啊……先生！", "e": -1.0},
        {"id": "U55", "text": "张先生，到放学的时候不到？", "e": 1.0},
        {"id": "U57", "text": "差二十分钟，是！", "e": -1.0},
    ]
    for line in pair(zz, client):
        print("  ", line)

    print("\n=== test1 ===")
    t1 = [
        {"id": "#1", "text": "我从叔父那里听说过，八裂岛家，是无耶师圈中没落的名门。", "e": 0},
        {"id": "#2", "text": "的确，听说他们擅长操纵死灵与妖怪的术法……究竟发生了什么？", "e": 1.0},
        {"id": "#3", "text": "嗯……我也完全不清楚详细情况。", "e": -0.5},
        {"id": "#4", "text": "不过，据老爷所说……『咒力已不复存在』……", "e": -0.5},
    ]
    for line in pair(t1, client):
        print("  ", line)


if __name__ == "__main__":
    main()
