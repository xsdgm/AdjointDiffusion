from pathlib import Path
import json,re,html,shutil
root=Path(__file__).resolve().parents[2]
wd=root/'working/literature'
selection=json.loads((wd/'selection.json').read_text(encoding='utf-8-sig'))
records={}
overrides={
'jensen2011':dict(year=2011),'jiang2021':dict(year=2021),'ma2021':dict(year=2021),
'su2018':dict(year=2018),'wang2011':dict(year=2011),
'tanriover2023':dict(year=2023,volume='10',issue='4',page='875-883'),
'yeung2023':dict(year=2023,volume='10',issue='4',page='884-891'),
'shang2023':dict(year=2023,volume='10',issue='4',page='1019-1026'),
'han2026':dict(year=2026,volume='17',**{'article-number':'1162'}),
'lalau2013':dict(page='21693-21701'),'hammond2021':dict(page='23916-23938'),
'wiecha2021':dict(page='B182-B200'),'zhu2021':dict(page='242-352'),
'piggott2017':{'article-number':'1786'},'vercruysse2019':{'article-number':'8999'},
'yi2024':{'article-number':'147'},'luke2023':{'article-number':'4856'},
'he2025':{'article-number':'43'},'peurifoy2018':{'article-number':'eaar4206'},
'lyu2023':{'article-number':'230038'},'qiao2025':{'article-number':'132506'},
'spins2020':{'article-number':'011407'},
}
for key in list(selection['known'])+list(selection['queries']):
    r=json.loads((wd/f'{key}.json').read_text(encoding='utf-8-sig'))
    if 'items' in r:r=r['items'][0]
    r.update(overrides.get(key,{}))
    if key in ['tanriover2023','yeung2023','shang2023']:
        r.pop('article-number',None)
    if 'year' not in r:r['year']=r.get('published-print',r.get('published',r.get('published-online')))['date-parts'][0][0]
    assert r['type']=='journal-article',key
    assert 'mdpi' not in r.get('publisher','').lower() and not r['DOI'].startswith('10.3390'),key
    records['li2023density' if key=='luke2023' else key]=r

def esc(s):
    s=html.unescape(re.sub('<[^>]+>','',str(s))).replace('–','--').replace('−','-').replace('‐','-')
    s=re.sub(r'[\u2000-\u200a\u00a0]',' ',s)
    return ''.join({'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$','{':r'\{','}':r'\}'}.get(c,c) for c in s)
def author(a):
    given=a.get('given','')
    initials=' '.join(x[0]+'.' for x in re.split(r'[\s.-]+',given) if x)
    return esc((initials+' '+a.get('family',a.get('name',''))).strip())
def bib(key,r):
    aa=[author(a) for a in r['author']]
    names=aa[0]+r' \emph{et al.}' if len(aa)>6 else (', '.join(aa[:-1])+', and '+aa[-1] if len(aa)>2 else ' and '.join(aa))
    title=esc(r['title'][0])
    if key=='shen2015':title=r'An integrated-nanophotonics polarization beamsplitter with $2.4\times2.4~\mu\mathrm{m}^{2}$ footprint'
    parts=[names,'“'+title+'”',r'\emph{'+esc(r['container-title'][0])+'}']
    if r.get('volume'):parts+=['vol. '+r['volume']]
    if r.get('issue'):parts+=['no. '+r['issue']]
    if r.get('article-number'):parts+=['Art. no. '+r['article-number']]
    elif r.get('page'):parts+=[('pp. ' if '-' in r['page'] or '–' in r['page'] else 'p. ')+esc(r['page']).replace('-', '--').replace('----','--')]
    parts +=[str(r['year'])]
    return r'\bibitem{'+key+'} '+', '.join(parts).replace('”,',',”')+r', doi: \href{https://doi.org/'+r['DOI']+'}{'+esc(r['DOI'])+'}.'

main=root/'manuscript/main.tex'
old=main.read_text(encoding='utf-8-sig')
backup=wd/'main_before_related_revision.tex'
if not backup.exists():backup.write_text(old,encoding='utf-8')
related=(wd/'related_work.tex').read_text(encoding='utf-8')
text=re.sub(r'\\section\{相关工作与方法定位\}.*?(?=\\section\{器件模型与优化问题\})',lambda _:related+'\n\n',old,flags=re.S)
other={m.group(1):m.group(0).strip() for m in re.finditer(r'\\bibitem\{([^}]+)\}.*?(?=\\bibitem|\\end\{thebibliography\})',old,re.S) if m.group(1) in ['zhangpbs','kim2026','ho2020']}
keys=[]
for group in re.findall(r'\\cite\{([^}]+)\}',text):
    for k in group.split(','):
        if k not in keys:keys.append(k)
allbib={**other,**{k:bib(k,r) for k,r in records.items()}}
assert not set(keys)-set(allbib)
newbib='\\begin{thebibliography}{99}\n'+'\n\n'.join(allbib[k] for k in keys)+'\n\\end{thebibliography}'
text=re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}',lambda _:newbib,text,flags=re.S)
relkeys=set(k for group in re.findall(r'\\cite\{([^}]+)\}',related) for k in group.split(','))
assert len(relkeys&set(records))==36
assert len(set(r['DOI'].lower() for r in records.values()))==36
main.write_text(text,encoding='utf-8')
(wd/'normalized_references.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
sections={}
for part in related.split('\\subsection{')[1:]:
    title=part.split('}')[0]
    for group in re.findall(r'\\cite\{([^}]+)\}',part):
        for k in group.split(','):sections.setdefault(k,title)
lines=['# 相关工作文献核验与引用清单','',
'核验日期：2026-09-09。相关工作正文实际引用 **36篇不同的非MDPI期刊论文**，按DOI去重；全文参考文献共39项。',
'','选文以光子逆向设计、学习辅助设计、薄膜铌酸锂和制造约束的直接相关性为依据，包含领域代表性研究及综述。未以影响因子、分区或“顶刊”标签替代内容相关性；未引用MDPI论文。',
'','书目信息以出版社页面、正式卷期信息及Crossref记录交叉核对；论述依据可获取的出版社摘要、公开正文或作者公开稿。未将无法获取全文的论文标为已全文精读。每项DOI链接可用于进一步追溯。原始元数据存放于 `working/literature/`。',
'','| 正文编号 | 作者（首位）与年份 | 题名 | 期刊及卷页 | DOI / 出版社入口 | 对应论述 |','|---|---|---|---|---|---|']
for key in keys:
    if key not in records:continue
    r=records[key]
    journal=html.unescape(r['container-title'][0])+' '+r.get('volume','')
    if r.get('issue'):journal+='('+r['issue']+')'
    journal+=', '+r.get('article-number',r.get('page',''))
    lines.append(f"| [{keys.index(key)+1}] | {r['author'][0].get('family','')}等，{r['year']} | {html.unescape(r['title'][0])} | {journal} | [{r['DOI']}](https://doi.org/{r['DOI']}) | {sections[key]} |")
lines+=['','## 不计入36篇期刊论文的条目','',
'- 章启凌等：用户提供的偏振分束器修改稿，正式发表信息待确认。',
'- Kim等：BEI论文，arXiv:2608.12902；正文明确标为预印本。',
'- Ho等：DDPM，NeurIPS 2020会议论文，仅用于方法节扩散公式来源。',
'','## 书目及论述校正','',
'- Tanriover等、Yeung等采用2023年正式卷期，而非2022年在线发表年份；Shang等同属ACS Photonics第10卷第4期。',
'- Han等按照出版社推荐格式引用为Nature Communications 17, 1162 (2026)；其在线发表日期为2025-12-21，正式记录日期为2026-01-30。',
'- 高密度铌酸锂集成论文第一作者为Zihan Li；正文与书目均使用Li，内部引文键为li2023density。',
'- 区分Jiang等的物理驱动网络训练、DeepAdjoint的生成后优化和Seo等的扩散采样阶段物理引导。',
'- Han等的氮化硅/铌酸锂混合集成与本文直接刻蚀薄膜结构分别表述。',
'- BEI降维方法及最后100步激活约束均注明已有来源；没有宣称这些构件为本文首次提出。',
'- 仿真尚未完成，不填写性能、加速倍数或优于既有方法的结论。150 nm指最小刻蚀间距，非面积或保留线宽。',
'','## 自动核验','',f'- 相关工作中不同期刊DOI：{len(relkeys&set(records))}。',f'- 全文引文条目：{len(keys)}；所有引文键均有书目定义。','- 36项期刊记录均为journal-article；出版社名与DOI均未命中MDPI。','- 参考文献按全文首次引用顺序编号。','']
(root/'manuscript/相关工作文献核验表.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'journal_citations_in_related_work':len(relkeys&set(records)),'total_references':len(keys),'related_chinese_characters':len(re.findall('[\u4e00-\u9fff]',related))},ensure_ascii=False))
for k,r in records.items():print(k,r['year'],r['container-title'][0],r.get('volume'),r.get('page'),r.get('article-number'))
