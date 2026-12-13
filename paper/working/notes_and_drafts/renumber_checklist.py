"""删除第23篇文献(zhangpbs)后，同步更新文献核验表的编号与统计。"""
import io
import re

MD = r"d:/Desktop/逆向设计/manuscript/相关工作文献核验表.md"
TEX = r"d:/Desktop/逆向设计/manuscript/main.tex"

# 表内编号按 bibitem 新顺序整体前移一位（原[24]-[38] -> [23]-[37]）
PAIRS = [
    ("| [26] | Yi等", "| [25] | Yi等"),
    ("| [27] | He等", "| [26] | He等"),
    ("| [28] | Han等", "| [27] | Han等"),
    ("| [29] | Hammer等", "| [28] | Hammer等"),
    ("| [30] | Nikkhah等", "| [29] | Nikkhah等"),
    ("| [32] | Sigmund等", "| [31] | Sigmund等"),
    ("| [33] | Wang等，2011", "| [32] | Wang等，2011"),
    ("| [34] | Zhou等", "| [33] | Zhou等"),
    ("| [35] | Piggott等，2017", "| [34] | Piggott等，2017"),
    ("| [36] | Vercruysse等", "| [35] | Vercruysse等"),
    ("| [37] | Hammond等", "| [36] | Hammond等"),
    ("| [38] | Qiao等", "| [37] | Qiao等"),
]


def read(path):
    with io.open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def write(path, text):
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


md = read(MD)
for old, new in PAIRS:
    if old not in md:
        raise SystemExit("anchor missing: " + old)
    md = md.replace(old, new)

md = re.sub(r"- 章启凌等：[^\r\n]*\r?\n", "", md)
md = md.replace("全文引文条目：39；", "全文引文条目：38；")
write(MD, md)

tex = read(TEX)
print("zhangpbs in main.tex:", tex.count("zhangpbs"))
print("bibitem count:", len(re.findall(r"\\bibitem\{", tex)))
print("md 章启凌:", md.count("章启凌"), "| md 编号:", re.findall(r"^\| \[(\d+)\]", md, re.M))
