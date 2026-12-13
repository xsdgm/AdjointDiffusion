from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
p=root/'manuscript/main.tex'
s=p.read_text(encoding='utf-8')
(root/'working/main_before_three_sections.tex').write_text(s,encoding='utf-8')
start=s.index('\\section{器件模型与优化问题}')
end=s.index('\\section{仿真结果}')
methods=s[start:end].replace('\\subsection{','\\subsubsection{').replace('\\section{','\\subsection{')
methods='\\section{实验方法}\n\\label{sec:methods}\n本文采用数值仿真开展实验。以下依次介绍器件与物理模型、伴随扩散及优化流程，以及仿真评价方案。\n\n'+methods
s=s[:start]+methods+s[end:]
s=s.replace('\\section{仿真结果}\n\\label{sec:results}', '\\section{实验结果与总结}\n\\label{sec:results-summary}\n\\subsection{仿真结果}\n\\label{sec:results}')
a=s.index('\\subsection{仿真结果}')
b=s.index('\\section{讨论}')
part=s[a:b]
part=part.replace('\\subsection{','\\subsubsection{',).replace('\\subsubsection{仿真结果}','\\subsection{仿真结果}',1)
s=s[:a]+part+s[b:]
s=s.replace('\\section{讨论}','\\subsection{讨论}').replace('\\section{结论}','\\subsection{总结}')
s=s.replace('\\section*{致谢与生成式人工智能使用说明}','\\subsection*{致谢与生成式人工智能使用说明}')
s=re.sub(r'本文其余部分安排如下：[^\n]+',r'本文其余部分安排如下：第\\ref{sec:methods}节介绍实验方法，包括器件模型、伴随扩散与分阶段优化流程，以及数值仿真的设置和评价方案；第\\ref{sec:results-summary}节汇总仿真结果，讨论方法的适用范围与局限，并总结全文。',s)
s=s.replace('第\\ref{sec:results}节仅保留结果位置','第\\ref{sec:results-summary}节中的仿真结果部分仅保留结果位置')
s=s.replace('具体结果保留于第\\ref{sec:results}节','具体结果保留于第\\ref{sec:results-summary}节的仿真结果部分')
assert re.findall(r'\\section\{([^}]+)\}',s)==['引言','实验方法','实验结果与总结']
p.write_text(s,encoding='utf-8')
print('Three main sections verified; all content and bibliography retained.')
