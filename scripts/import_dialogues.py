"""只提取人物说的话（成对引号内），再细切成子段。

旁白/叙述一律丢弃。输出格式与 corpus_all.json 一致，
但只有 clause（子段）和 book 字段有意义，不再有 prev/next。

用法：
  python scripts/import_dialogues.py --src ../project-role-with-llm/resource --out data/dialogues.json
"""
import argparse
import json
import os
import re
import sys

# 成对引号：中文小说用「」或“”；『』是嵌套引用
DIALOGUE = re.compile(r"「([^「」]*)」|“([^“”]*)”")
# 标点：只在这些字符后切
SPLIT = re.compile(r"[^，。！？；…、]+[，。！？；…、]*")

LAOSHE = "/mnt/d/archive/books/traditional-novel/老舍全集.txt"
FILES = [
    ("狱门", "狱门抚子在此-第一卷（一）.txt", 0, 0),
    ("狱门", "狱门抚子在此-第一卷（二）.txt", 0, 0),
    ("狱门", "狱门抚子在此-第一卷（三）.txt", 0, 0),
    ("狱门", "狱门抚子在此-第一卷（四）.txt", 0, 0),
    ("狱门", "狱门抚子在此-第一卷（五）.txt", 0, 0),
    ("老张", LAOSHE, 408, 4587),
    ("赵子曰", LAOSHE, 4588, 8290),
    ("二马", LAOSHE, 8291, 12821),
]

DROP = re.compile(r"轻之国度|翻译[:：]|校对[:：]|嵌字[:：]|图源[:：]|网译版|转自|发布者|字数[:：]")


# end dialogues
def dialogues(text):
    """抽出所有成对引号里的内容，保持原顺序。"""
    out = []
    for m in DIALOGUE.finditer(text):
        c = next((g for g in m.groups() if g), "").strip()
        if c:
            out.append(c)
    # end for
    return out
# end def


# end segments
def segments(text):
    """逗号级细切，保留尾部标点。"""
    return [p.strip() for p in SPLIT.findall(text) if p.strip()]
# end def


# end build_file
def build_file(path, book, start=0, end=0):
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    # end with
    text = "\n".join(lines[start:end] if end else lines)
    rows, uid = [], 0
    for para in text.split("\n"):
        para = para.strip().replace("\u3000", " ")
        if not para or DROP.search(para):
            continue
        # end if
        for d in dialogues(para):
            for seg in segments(d):
                rows.append({"book": book, "unit": uid, "clause": seg})
            # end for
            uid += 1
        # end for
    # end for
    return rows
# end def


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/dialogues.json")
    args = ap.parse_args()

    all_rows = []
    for book, name, start, end in FILES:
        path = name if os.path.isabs(name) else os.path.join(args.src, name)
        if not os.path.exists(path):
            print(f"跳过：{path}")
            continue
        # end if
        rows = build_file(path, book, start, end)
        all_rows += rows
        print(f"{book} {os.path.basename(name)}: {len(rows)} 个对话子段")
    # end for

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=1)
    # end with
    print(f"\n合计 {len(all_rows)} 条 → {args.out}")


if __name__ == "__main__":
    main()
# end if
