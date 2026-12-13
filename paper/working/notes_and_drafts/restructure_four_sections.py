from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
p=root/'manuscript/main.tex'
s=p.read_text(encoding='utf-8')
old=s
(root/'working/main_before_four_sections.tex').write_text(s,encoding='utf-8')
start=s.index('\\section{器件模型与优化问题}')
end=s.index('\\section{仿真结果}')
methods=s[start:end].replace('\\subsection{','\\subsubsection{').replace('\\section{','\\subsection{')
methods='\\section{实验方法}\n\\label{sec:methods}\n本文采用数值仿真开展实验。以下依次介绍器件与物理模型、伴随扩散及优化流程，以及仿真设置和评价方案。\n\n'+methods
s=s[:start]+methods+s[end:]
s=s.replace('\\section{仿真结果}','\\section{实验结果}')
s=s.replace('\\section{讨论}','\\subsection{讨论}').replace('\\section{结论}','\\section{总结}')
s=s.replace('\\section*{致谢与生成式人工智能使用说明}','\\subsection*{致谢与生成式人工智能使用说明}')
s=re.sub(r'本文其余部分安排如下：[^\n]+',lambda _:r'本文其余部分安排如下：第\ref{sec:methods}节介绍实验方法，包括器件模型、伴随扩散与分阶段优化流程，以及数值仿真的设置和评价方案；第\ref{sec:results}节给出仿真结果并讨论方法的适用范围与局限；第\ref{sec:conclusion}节总结全文。',s)
s=s.replace('第\\ref{sec:results}节仅保留结果位置','第\\ref{sec:results}节中的仿真结果仅保留占位，讨论为待数据验证的草拟内容')
assert re.findall(r'\\section\{([^}]+)\}',s)==['引言','实验方法','实验结果','总结']
assert re.findall(r'\\cite\{([^}]+)\}',s)==re.findall(r'\\cite\{([^}]+)\}',old)
assert s.count('\\blankresult{')==old.count('\\blankresult{')
p.write_text(s,encoding='utf-8')
print('Verified four chapters, unchanged citations and result placeholders.')
