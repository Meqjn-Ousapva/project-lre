"""把原文整本切成候选池（同口径：book/unit/idx/clause/prev/next）。

直接复用 src/segment_units.py 的切分逻辑，输出格式对齐
data/expect100_aligned.json，供后续标注。

用法：
  python scripts/build_corpus.py --src ../project-role-with-llm/resource --limit 2
  python scripts/build_corpus.py --src ../project-role-with-llm/resource
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import segment_units as su

# 书名 → 文件名（第一卷共 5 册；老张只有一章片段）
FILES = [
    ("狱门", "狱门抚子在此-第一卷（一）.txt"),
    ("狱门", "狱门抚子在此-第一卷（二）.txt"),
    ("狱门", "狱门抚子在此-第一卷（三）.txt"),
    ("狱门", "狱门抚子在此-第一卷（四）.txt"),
    ("狱门", "狱门抚子在此-第一卷（五）.txt"),
    ("老张", "老张的哲学-第三.txt"),
]

# 翻译组/版权元数据段落，直接丢
DROP_PARA = re.compile(
    r"轻之国度|翻译[:：]|校对[:：]|嵌字[:：]|图源[:：]|网译版|转自|发布者|"
    r"字数[:：]|本书由|仅供试读|请于下载后|扫图|录入[:：]")


# end paragraphs
def paragraphs(path):
    """按空行切段落；原文用全角空格缩进，先归一。"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    # end with
    text = text.replace("\u3000", " ").replace("\r\n", "\n")
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
# end def


# end units_with_punct
def units_with_punct(para):
    """按 segment 的切分边界重建单元，但保留原始标点（问号不能丢）。"""
    clauses, puns = su.coarse_split(para)
    if not clauses:
        return []
    if len(clauses) < 2:
        return [clauses[0] + puns[0]]
    # end if
    _, diag = su.segment(para)
    cut = {d["i"] for d in diag if d.get("cut")}
    units, cur = [], clauses[0] + puns[0]
    for i in range(len(clauses) - 1):
        if i in cut:
            units.append(cur)
            cur = clauses[i + 1] + puns[i + 1]
        else:
            cur += clauses[i + 1] + puns[i + 1]
    # end for
    units.append(cur)
    return units
# end def


# end units_plain
def units_plain(para):
    """纯规则切分：不做话题落差合并，但保留标点。不需要 bge。"""
    clauses, puns = su.coarse_split(para)
    return [c + p for c, p in zip(clauses, puns)] if clauses else []
# end def


# end units_fine
def units_fine(para):
    """最细粒度：逗号、句号、问号、分号、省略号都切，保留尾部标点。

    下游（project-role-with-llm）会把子段向量叠加，所以切得碎没关系。
    """
    parts = re.findall(r"[^，。！？；…、]+[，。！？；…、]*", para)
    return [p.strip() for p in parts if p.strip()]
# end def


# end clean_unit
def clean_unit(u):
    """去掉开头的「+逗号残片。"""
    return re.sub(r"^([「『“])[，、]\s*", r"\1", u.rstrip())
# end def


# end keep
def keep(u):
    """丢掉只有引号或标点的孤立碎片。"""
    return len(re.sub(r"[，。！？；…、\s「」『』“”]+", "", u)) >= 2
# end def


# end build
def build(path, book, uid_start=0, limit=None, splitter=None):
    """prev/next 跨段：段首的上一句 = 上一段末句，段末的下一句 = 下一段首句。"""
    splitter = splitter or units_with_punct
    paras = paragraphs(path)
    if limit:
        paras = paras[:limit]
    # end if
    para_units = []
    for para in paras:
        if DROP_PARA.search(para):
            continue
        # end if
        units = [clean_unit(u) for u in splitter(para)]
        units = [u for u in units if keep(u)]
        if units:
            para_units.append(units)
        # end if
    # end for
    rows = []
    uid = uid_start
    for pi, units in enumerate(para_units):
        for idx, text in enumerate(units):
            clean = re.sub(r"[，。！？；…、\s]+$", "", text)
            if idx > 0:
                prev = units[idx - 1]
            elif pi > 0:
                prev = para_units[pi - 1][-1]
            else:
                prev = ""
            # end if
            if idx + 1 < len(units):
                nxt = units[idx + 1]
            elif pi + 1 < len(para_units):
                nxt = para_units[pi + 1][0]
            else:
                nxt = ""
            # end if
            rows.append({
                "book": book,
                "unit": uid,
                "idx": idx,
                "clause": text,
                "clause_clean": clean,
                "prev": prev,
                "next": nxt,
                "source": os.path.basename(path),
            })
        # end for
        uid += 1
    # end for
    return rows, uid
# end def


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="resource 目录")
    ap.add_argument("--out", default="data/corpus_candidates.json")
    ap.add_argument("--limit", type=int, default=None, help="每本只取前 N 段（试跑）")
    ap.add_argument("--no-embed", action="store_true", help="纯规则切分，不加载 bge")
    ap.add_argument("--fine", action="store_true", help="最细粒度：逗号也切")
    args = ap.parse_args()

    su.ENABLE_LLM_MERGE = False   # 不依赖 speaker_id.llm
    if args.fine:
        splitter = units_fine
    elif args.no_embed:
        splitter = units_plain
    else:
        splitter = units_with_punct

    all_rows, uid, stats = [], 0, {}
    for book, name in FILES:
        path = os.path.join(args.src, name)
        if not os.path.exists(path):
            print(f"跳过（不存在）：{path}")
            continue
        # end if
        rows, uid = build(path, book, uid, args.limit, splitter)
        all_rows += rows
        stats[name] = len(rows)
        print(f"{name}: {len(rows)} 条")
    # end for

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=1)
    # end with

    print(f"\n合计 {len(all_rows)} 条 → {args.out}")
    print(f"单元数 {uid}")
    books = {}
    for r in all_rows:
        books[r["book"]] = books.get(r["book"], 0) + 1
    # end for
    print(f"按书：{books}")
# end def


if __name__ == "__main__":
    main()
# end if
