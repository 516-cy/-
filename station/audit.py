"""Offline, deterministic report checks. No external judge or human grades."""
from station import agent
from station.knowledge import docs,search
from station.fusion import bank
from src.common import *
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from html import escape

def run():
    dest=HOME/'validation'
    pairs=lines(dest/'synthetic_pairs.jsonl')
    for key in ['visual','audio']:
        assert len(set(t[key] for t in pairs))==len(pairs)==120
        assert all(sha(HOME/bank[t[key]]['input_path'])==bank[t[key]]['sha256'] for t in pairs)
    rows=[]
    examples={}
    for t in pairs:
        if t['split']!='test':continue
        task=agent.Task(product_id='P-'+t['inspection_id'],batch_id='SIM-TEST',pair_id=t['inspection_id'],visual=t['visual'],audio=t['audio'],pairing_type='synthetic',diameter=20)
        r=agent.execute(task)
        agent.Report.model_validate(r)
        refs={x['id']:x for x in r['evidence_sources']}
        ref_ok=all(any(all(x[k]==d[k] for k in d) for d in docs) for x in refs.values())
        expected={'R','V','M','A'}
        if r['fusion_result']['conflict']:expected.add('C')
        claims={c[-2] for c in r['possible_causes']}
        supported=set()
        if r['visual_findings']['label']=='NG':supported.add('V')
        if r['audio_findings']['label']=='abnormal':supported.add('A')
        if r['measurement_findings']['label']=='NG':supported.add('M')
        label=r['quality_level']
        examples.setdefault(label,r)
        html=agent.render(r)
        complete=all(escape(str(r[k])) in html for k in ['inspection_id','timestamp','version','quality_level']) and t['visual'] in html and t['audio'] in html
        rows.append(dict(event=t['inspection_id'],visual=t['visual'],audio=t['audio'],truth=t['label'],feature=r['fusion_result']['feature']['label'],rule=r['fusion_result']['label'],level=label,
            confidence=r['confidence_score'],review=r['review_required'],schema=True,html=complete,refs=' '.join(sorted(refs)),trace=ref_ok and claims<=refs.keys(),trigger_match=claims==supported,coverage=len(expected&refs.keys())/len(expected)))
    write_csv(dest/'joint-checks.csv',rows)
    for level,r in examples.items():
        dump(dest/('example-'+level+'.json'),r)
        save_text(HOME.parent/('质量报告-'+level+'.html'),agent.render(r))
    dump(dest/'example.json',examples['REVIEW'])
    save_text(HOME.parent/'质量报告示例.html',agent.render(examples['REVIEW']))
    probes={'V':['铸件分类','叶轮外观','表面复核'],'A':['水泵音频','机械故障','录音片段'],'M':['标定平面','直径公差','标准件真值'],'C':['模态冲突','低置信度','采集时刻'],'R':['企业标准','诊断证据','人工意见'],'N':['信噪比','正常录音','噪声干扰'],'P':['PCB 检测框','小目标漏检','重复检测'],'H':['未知异常','异常热力图','像素掩膜']}
    retrieval=[]
    for key,queries in probes.items():
        for q in queries:
            ids=[d['id'] for d in search(q)]
            retrieval.append(dict(query=q,target=key,top3=' '.join(ids),hit=key in ids,first=ids[:1]==[key]))
    write_csv(dest/'retrieval24.csv',retrieval)
    out=dict(n=len(rows),labels=dict(Counter(r['level'] for r in rows)),low=sum(r['confidence']<.6 for r in rows),
             low_missed=sum(r['confidence']<.6 and not r['review'] for r in rows),
             match=sum(r['level']==r['truth'] for r in rows),feature_match=sum(r['feature']==r['truth'] for r in rows),
             retrieved=sum(r['hit'] for r in retrieval),top1=sum(r['first'] for r in retrieval),
             checks={k:sum(r[k] for r in rows) for k in ['schema','html','trace','trigger_match','coverage','review']})
    print(out)
    dump(dest/'joint-summary.json',out)

if __name__=='__main__':
    with TemporaryDirectory() as d:
        agent.archive=Path(d)
        run()
