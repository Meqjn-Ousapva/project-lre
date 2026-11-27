import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/probe1000/batch_1.json"
DST = ROOT / "data/probe1000b_labels/s1_batch_1.json"

RAW = """
1 A B C
2 C C C
3 A C C
4 C C C
5 A B C
6 A C A
7 A B C
8 A C C
9 A B B
10 A B C
11 A B B
12 A B C
13 A B C
14 A B C
15 A C C
16 A B C
17 A B B
18 A C C
19 A B C
20 A B B
21 A C C
22 A B C
23 A A C
24 A C C
25 A B C
26 A B C
27 A B C
28 B C C
29 A C B
30 A C C
31 A B C
32 A C C
33 A B C
34 A B C
35 A B C
36 A B B
37 B C C
38 A B C
39 A C C
40 A B A
41 A B C
42 A B C
43 A A C
44 A C C
45 A B C
46 A B C
47 B C C
48 A B C
49 A C C
50 A C C
51 A B C
52 A B C
53 B C C
54 A B C
55 C C C
56 A B C
57 A B C
58 A B C
59 A B C
60 A C C
61 A C A
62 A B C
63 A B C
64 A C C
65 A B C
66 A B C
67 A B C
68 B C C
69 A B C
70 A B C
71 A B C
72 A C C
73 A B C
74 A B C
75 B C C
76 A B C
77 A B B
78 A C C
79 A B C
80 A C C
81 A B C
82 A B C
83 A C C
84 A B B
85 A C C
86 A B C
87 A B C
88 A C C
89 A C C
90 A B C
91 A B C
92 A C C
93 A B C
94 A B C
95 A A C
96 A C C
97 A C C
98 A C C
99 A A C
100 A B C
101 A B C
102 A B C
103 A C C
104 A B B
105 A B C
106 A B C
107 A B C
108 A C C
109 A C C
110 A B C
111 A C C
112 A B C
113 A B C
114 A B C
115 A C C
116 B C C
117 A C C
118 A B C
119 A C C
120 A B C
121 A B B
122 A B C
123 A C C
124 A C B
125 A B C
126 A C C
127 A B C
128 A B C
129 A B C
130 A B C
131 A B C
132 C C C
133 A B C
134 A B C
135 A B C
136 A B A
137 A B C
138 A B C
139 A B C
140 A B C
141 A C C
142 A B C
143 A C C
144 A B C
145 A B C
146 A C C
147 A B C
148 A B A
149 A C B
150 A B B
151 A C C
152 A B C
153 A C C
154 A B C
155 A B C
156 A B B
157 A C C
158 A C C
159 A C C
160 A C C
161 A C A
162 A B C
163 A C C
164 A B B
165 A C C
166 A B C
167 B C C
168 A B B
169 A B C
170 A B C
171 A C C
172 A C B
173 A C B
174 A C C
175 A C B
176 A A C
177 A B C
178 A B C
179 A B C
180 A B C
181 A C C
182 A B C
183 A B C
184 A B C
185 A C C
186 A B C
187 A C C
188 A C C
189 A B C
190 A B C
191 A C C
192 A B C
193 A B C
194 A B C
195 A C B
196 A B C
197 A B C
198 A B C
199 A B B
200 A C C
"""


def load_labels(text):
    labels = {}
    for line in text.strip().splitlines():
        parts = line.split()
        if not parts:
            continue
        num, q1, q2, q3 = int(parts[0]), parts[1], parts[2], parts[3]
        labels[num] = {"Q1": q1, "Q2": q2, "Q3": q3}
    return labels


def main():
    items = json.loads(SRC.read_text(encoding="utf-8"))
    labels = load_labels(RAW)
    nums = [it["#"] for it in items]
    missing = [n for n in nums if n not in labels]
    extra = [n for n in labels if n not in nums]
    if missing or extra:
        raise SystemExit(f"label mismatch missing={missing} extra={extra}")
    out = []
    for it in items:
        lab = labels[it["#"]]
        out.append({"#": it["#"], "Q1": lab["Q1"], "Q2": lab["Q2"], "Q3": lab["Q3"]})
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    from collections import Counter
    print("count", len(out))
    for k in ("Q1", "Q2", "Q3"):
        print(k, dict(sorted(Counter(o[k] for o in out).items())))


if __name__ == "__main__":
    main()
