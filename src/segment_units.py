"""按「标点粗切 + 话题 embedding 落差 + 标点权重」切语义单元。

算法（来自项目讨论的定稿版）：
1. 按标点粗切子句；引号内标点不参与切分（先占位再还原）；
2. 短于 MIN_LEN 的碎句并入邻句；叹词（啊/嗯/哦…）并入后一句；「说道……『…』」这类引出语与引语合并；
3. 每个子句做 topic embedding，算相邻 cosine；
4. 相邻 cosine 的落差（相对前一边界、相对均值）+ 标点权重（连续标点按字符累加）+
   引号权重（闭合引号 +0.08、开启引号 +0.03）= 差权；
5. 差权 ≥ THRESHOLD 处切分；相邻相似度 ≥ MERGE_IF 时强制合并。

用法：
  from experiments.segment_units import segment
  segment("不过，据老爷所说……『八裂岛家的咒力已不复存在』……啊，客厅在这边。")
"""

from __future__ import annotations

import re

PUNCT_W = {"。": 0.10, "！": 0.08, "？": 0.08, "；": 0.06, "…": 0.05, "，": 0.02, "、": 0.02}
MIN_LEN = 4        # 碎句长度下限（字符）
QUOTE_RE = re.compile(r"『[^』]*』|「[^」]*」|“[^”]*”")
LEADIN_TAIL = re.compile(r"[说道问讲喊念][…。，：:]*$")
MERGE_IF = 0.60    # 相似度高于此值 → 无论标点都合并
THRESHOLD = 0.10   # 差权阈值
OPEN_QUOTES = {"『", "「", "“"}
CLOSE_QUOTES = {"』", "」", "”"}
QUOTE_W = {"close": 0.08, "open": 0.03}   # 引号作为边界的附加权重


_MODEL = None
_CLIENT = None
ENABLE_LLM_MERGE = True     # 中间位短句用 LLM 判断合并方向
ANSWER_WORDS = re.compile(r"^(是|对|嗯|好|不|没错|明白|当然|行|可以|哦|喔)")
QUERY_WORDS = re.compile(r"(吗|呢|什么|怎么|多少|谁|哪|是否)")
IMPERATIVE_WORDS = re.compile(r"^(把|去|别|快|请|给我|站|走|来|听着|看|坐)")
E_EPS = 0.25          # |e| ≤ E_EPS 视为无动作，可合并


def guess_e(clause: str, punct: str = "") -> float:
    """规则版 e_语（代理；将来换成模型）。返回 [−1, +1]。"""
    if "？" in punct or "?" in punct or QUERY_WORDS.search(clause):
        return 1.0
    if ANSWER_WORDS.match(clause):
        return -0.8
    if IMPERATIVE_WORDS.match(clause):
        return 0.8
    return 0.0


def _client():
    global _CLIENT
    if _CLIENT is None:
        from speaker_id.config import load_config
        from speaker_id.llm import LLMClient
        _CLIENT = LLMClient(load_config())
    return _CLIENT


def ask_merge(prev: str, short: str, nxt: str) -> str | None:
    """中间位短句：问 LLM 并前 / 并后 / 不并。返回 '前'/'后'/'不并'/None。"""
    from speaker_id.llm import LLMError
    user = (f"前句：{prev[:40]}\n短句：{short[:20]}\n后句：{nxt[:40]}\n\n"
            "问题：这个短句该怎么处理？三选一：\n"
            "  前 = 并入前句（它是前句的收尾/补充）\n"
            "  后 = 并入后句（它是后句的开头/引子）\n"
            "  不并 = 它自身是一个独立动作（回答、提问、要求），必须单独成段\n"
            '只输出 JSON：{"merge":"前"|"后"|"不并","why":"10 字内"}')
    try:
        out = _client().chat_json(
            [{"role": "system", "content": "你在读中文小说，判断短片段该并前、并后还是单独成段。只输出 JSON。"},
             {"role": "user", "content": user}], max_tokens=60, cache_tag=f"merge3:{prev[:20]}|{short}|{nxt[:20]}")
    except LLMError:
        return None
    m = str(out.get("merge") or "").strip()
    if m.startswith("不"): return "不并"
    if m.startswith("前"): return "前"
    if m.startswith("后"): return "后"
    return None


def _model():
    global _MODEL
    if _MODEL is None:
        import os
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from fastembed import TextEmbedding
        cache = os.path.join(os.path.dirname(__file__), "..", ".cache")
        _MODEL = TextEmbedding("BAAI/bge-small-zh-v1.5", cache_dir=cache)
    return _MODEL


def _split_sentence(sent: str) -> tuple[list[str], list[str]]:
    """处理一个句子（已含句末标点）：引号保护 → 标点切 → 引出语合并 → 句内合并。"""
    quotes: list[str] = []

    def _stash(m: re.Match) -> str:
        quotes.append(m.group(0))
        return f"\x00{len(quotes) - 1}\x00"

    protected = QUOTE_RE.sub(_stash, sent)
    parts = re.split(r"([，。！？；…]+)", protected)
    clauses, puns, buf = [], [], ""
    for seg in parts:
        if not seg:
            continue
        if re.fullmatch(r"[，。！？；…]+", seg):
            if buf.strip():
                clauses.append(buf.strip())
                puns.append(seg)
            buf = ""
        else:
            buf += seg
    if buf.strip():
        clauses.append(buf.strip())
        puns.append("")

    def _restore(c: str) -> str:
        return re.sub(r"\x00(\d+)\x00", lambda m: quotes[int(m.group(1))], c)

    clauses = [_restore(c) for c in clauses]

    # 闭合引号后还有正文 → 在那里切开，让引语和叙述框各自成段
    split_c, split_p = [], []
    for c, p in zip(clauses, puns):
        while True:
            m = re.search(r"[」』”](?=\S)", c)
            if not m:
                split_c.append(c)
                split_p.append(p)
                break
            cut = m.end()
            split_c.append(c[:cut])
            split_p.append("")
            c = c[cut:]
    clauses, puns = split_c, split_p

    # 引出语 + 引语合并
    i = 0
    while i < len(clauses) - 1:
        if LEADIN_TAIL.search(clauses[i]) and clauses[i + 1].lstrip().startswith(("『", "「", "“")):
            clauses[i] += "，" + clauses[i + 1]
            puns[i] = puns[i + 1]
            del clauses[i + 1], puns[i + 1]
            continue
        i += 1

    # 句内合并：|e| ≤ eps 且边界是弱标点；引语刚结束不合并
    i = 0
    while i < len(clauses) and len(clauses) > 1:
        boundary = puns[i] if i < len(puns) else ""
        weak = boundary not in ("。", "！", "？")
        closed_quote = clauses[i].rstrip().endswith(tuple(CLOSE_QUOTES))
        if not weak or closed_quote or abs(guess_e(clauses[i], boundary)) > E_EPS:
            i += 1
            continue
        direction = None
        if 0 < i < len(clauses) - 1 and ENABLE_LLM_MERGE:
            direction = ask_merge(clauses[i - 1], clauses[i], clauses[i + 1])
        if direction == "不并":
            i += 1
            continue
        if direction == "前" or (direction is None and i > 0 and i == len(clauses) - 1):
            clauses[i - 1] += "，" + clauses[i]
            puns[i - 1] = puns[i]
            del clauses[i], puns[i]
            i = max(0, i - 1)
            continue
        if i < len(clauses) - 1:
            clauses[i + 1] = clauses[i] + "，" + clauses[i + 1]
            del clauses[i], puns[i]
            continue
        break
    return clauses, puns


def coarse_split(text: str) -> tuple[list[str], list[str]]:
    """先按句末标点切句（引号内的标点不切），再在每句内粗切合并。"""
    quotes: list[str] = []

    def _stash(m: re.Match) -> str:
        quotes.append(m.group(0))
        return f"\x00{len(quotes) - 1}\x00"

    def _restore(c: str) -> str:
        return re.sub(r"\x00(\d+)\x00", lambda m: quotes[int(m.group(1))], c)

    protected = QUOTE_RE.sub(_stash, text)
    sentences = [_restore(s) for s in re.split(r"(?<=[。！？])", protected) if s.strip()]

    clauses, puns = [], []
    for sent in sentences:
        c, p = _split_sentence(sent)
        clauses += c
        puns += p
    return clauses, puns


def segment(text: str, threshold: float = THRESHOLD) -> tuple[list[str], list[dict]]:
    """返回 (语义单元列表, 边界诊断信息)。"""
    clauses, puns = coarse_split(text)
    if len(clauses) < 2:
        return [text], []
    import numpy as np
    vecs = np.array(list(_model().embed(clauses)))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    sims = [float(vecs[i] @ vecs[i + 1]) for i in range(len(clauses) - 1)]
    mean_sim = sum(sims) / len(sims)
    diag, cut = [], set()
    for i, sim in enumerate(sims):
        if sim > MERGE_IF:
            diag.append({"i": i, "sim": round(sim, 3), "score": 0.0, "punct": puns[i], "cut": False})
            continue
        drop = max(0.0, sims[i - 1] - sim) if i > 0 else 0.0
        punct_w = sum(PUNCT_W.get(ch, 0.0) for ch in puns[i])   # 连续标点权重相加
        if clauses[i].rstrip().endswith(tuple(CLOSE_QUOTES)):
            punct_w += QUOTE_W["close"]      # 引语刚结束，倾向于断句
        if clauses[i + 1].lstrip().startswith(tuple(OPEN_QUOTES)):
            punct_w += QUOTE_W["open"]       # 下一句是引语开头
        score = 0.5 * drop + 0.5 * max(0.0, mean_sim - sim) + punct_w
        if score >= threshold:
            cut.add(i)
        diag.append({"i": i, "sim": round(sim, 3), "score": round(score, 3),
                     "punct": puns[i], "drop": round(drop, 3),
                     "cut": i in cut})
    units, cur = [], clauses[0]
    for i, clause in enumerate(clauses[1:]):
        if i in cut:
            units.append(cur)
            cur = clause
        else:
            cur += "，" + clause
    units.append(cur)
    return units, diag


if __name__ == "__main__":
    for s in ["不过，据老爷所说……『八裂岛家的咒力已不复存在』……啊，客厅在这边。之后的事情，老爷会亲自说明……",
              "听着！现在要‘提示注意’。这一课讲的是燕子，燕子候鸟也。候鸟乃鸟中……"]:
        units, diag = segment(s)
        print(units)
        for d in diag:
            print("   ", d)
