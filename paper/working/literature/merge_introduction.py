from pathlib import Path
import re,json
root=Path(__file__).resolve().parents[2]
p=root/'manuscript/main.tex'
old=p.read_text(encoding='utf-8-sig')
backup=root/'working/literature/main_before_intro_merge.tex'
if not backup.exists():backup.write_text(old,encoding='utf-8')
intro=(root/'working/literature/introduction_merged.tex').read_text(encoding='utf-8')
text=re.sub(r'\\section\{引言\}.*?(?=\\section\{器件模型与优化问题\})',lambda _:intro+'\n\n',old,flags=re.S)
for title,label in [('器件模型与优化问题','model'),('伴随扩散与分阶段优化流程','method'),('仿真设置与评价方案','evaluation'),('讨论','discussion'),('结论','conclusion')]:
    head='\\section{'+title+'}'
    assert head in text,title
    if '\\label{sec:'+label+'}' not in text:text=text.replace(head,head+'\n\\label{sec:'+label+'}')
text=text.replace('第VI节仅保留结果位置','第\\ref{sec:results}节仅保留结果位置').replace('具体结果保留于第VI节','具体结果保留于第\\ref{sec:results}节')
entries={m.group(1):m.group(0).strip() for m in re.finditer(r'\\bibitem\{([^}]+)\}.*?(?=\\bibitem|\\end\{thebibliography\})',text,re.S)}
keys=list(dict.fromkeys(k for group in re.findall(r'\\cite\{([^}]+)\}',text) for k in group.split(',')))
assert set(keys)==set(entries)
bib='\\begin{thebibliography}{99}\n'+'\n\n'.join(entries[k] for k in keys)+'\n\\end{thebibliography}'
text=re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}',lambda _:bib,text,flags=re.S)
records=json.loads((root/'working/literature/normalized_references.json').read_text(encoding='utf-8'))
introkeys={k for group in re.findall(r'\\cite\{([^}]+)\}',intro) for k in group.split(',')}
assert len(introkeys&set(records))==36
assert '\\subsection' not in intro and '\\section{相关工作' not in text
p.write_text(text,encoding='utf-8')
audit=root/'manuscript/相关工作文献核验表.md'
s=audit.read_text(encoding='utf-8')
s=s.replace('核验日期：2026-09-09。相关工作正文实际引用','文献核验日期：2026-09-09；结构及编号更新：2026-09-14。合并后的引言正文实际引用')
s=s.replace('相关工作中不同期刊DOI','引言中不同期刊DOI')
doi_to_key={r['DOI'].lower():k for k,r in records.items()}
rows=[];other=[]
for line in s.splitlines():
    if re.match(r'\| \[\d+\]',line):
        doi=re.search(r'https://doi.org/([^)]*)',line).group(1).lower()
        k=doi_to_key[doi];number=keys.index(k)+1
        line=re.sub(r'^\| \[\d+\]',f'| [{number}]',line)
        cells=line.split('|');cells[-2]=' 引言：'+cells[-2].strip()+' '
        rows.append((number,'|'.join(cells)))
    else:other.append(line)
at=next(i for i,l in enumerate(other) if l.startswith('|---'))+1
other[at:at]=[line for _,line in sorted(rows)]
audit.write_text('\n'.join(other)+'\n',encoding='utf-8')
print(json.dumps({'intro_journal_papers':len(introkeys&set(records)),'references':len(keys),'intro_chinese_chars':len(re.findall('[\u4e00-\u9fff]',intro)),'sections':re.findall(r'\\section\{([^}]+)\}',text)},ensure_ascii=False))
