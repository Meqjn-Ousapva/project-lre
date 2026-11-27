"""从《老舍全集》txt 导入三部小说正文，切成候选池。

正文行号（1-based，已人工核对）：
  老张的哲学  408–4587
  赵子曰      4588–8290
  二马        8291–12821

用法：
  python scripts/import_laoshe.py
  python scripts/import_laoshe.py --src /mnt/d/.../老舍全集.txt --out data/corpus_laoshe.json
"""
import argparse
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import segment_units as su
from build_corpus import build, units_plain

DEFAULT_SRC = "/mnt/d/archive/books/traditional-novel/老舍全集.txt"
SEGMENTS = [
    ("老张", 408, 4587),
    ("赵子曰", 4588, 8290),
    ("二马", 8291, 12821),
]
DROP = re.compile(r"ISBN|中国版本图书馆|老舍全集\.第|图书在版编目|责任编辑|插图")


# end slice_text
def slice_text(lines, start, end):
    """截取正文并去掉版权/插图行。"""
    body = []
    for line in lines[start - 1:end]:
        s = line.strip()
        if not s:
            body.append("")
            continue
        # end if
        if DROP.search(s):
            continue
        # end if
        body.append(s)
    # end for
    return "\n".join(body)


# end main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "corpus_laoshe.json"))
    args = ap.parse_args()

    with open(args.src, encoding="utf-8") as f:
        lines = f.read().splitlines()

    su.ENABLE_LLM_MERGE = False
    all_rows, uid = [], 0
    for book, start, end in SEGMENTS:
        text = slice_text(lines, start, end)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                         encoding="utf-8") as tmp:
            tmp.write(text)
            tmp_path = tmp.name
        # end with
        rows, uid = build(tmp_path, book, uid, None, units_plain)
        os.unlink(tmp_path)
        all_rows += rows
        print(f"{book}: {len(rows)} 条")

    # end for
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=1)

    print(f"\n合计 {len(all_rows)} 条 → {args.out}")
# end def


if __name__ == "__main__":
    main()
# end if
