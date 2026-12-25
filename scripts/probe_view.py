"""Bind browser-only post-hoc comparisons to the verified probes and actual pair of source photographs."""
from pathlib import Path
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,ROOT,read,sha,save_text,lines
from scripts.paired_probes import recompute,require

def build(out):
    recompute(out)
    summary=read(out/'summary.json')
    data={'probes':summary,'pair':read(out/'tc09.json'),'source':read(out/'evidence.json')}
    info=data['source']['D01']['baseline']
    official=lines(HOME/'experiments/runs'/info['run_id']/'predictions.jsonl')
    for suffix,piece in [('temp','02-D01'),('test','01-D01')]:
        anchor=next(r for r in official if r['case_id']=='D01_TEST_12000001_'+suffix)
        require(sha(HOME/'badcases'/piece/'original.jpg')==anchor['sha256'],'incorrect original')
    require(out.resolve()==(HOME/'reports/generated/paired_probes').resolve(),'generate under reports/generated/paired_probes')
    page=(ROOT/'scripts/templates/probes.html').read_text(encoding='utf8')
    encoded=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    require(page.count('@@DATA@@')==1,'template')
    save_text(out/'index.html',page.replace('@@DATA@@',encoded))
    print('saved',sha(out/'index.html'))

if __name__=='__main__':build(HOME/'reports/generated/paired_probes')
