
"""Record pre-registered extra experiments with immutable versions. Does not replace primary runs."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,read,dump,now
from src.evaluation import runner
from src.inference import verify_model
from src.evaluation.compare import compare

def process(datasets,extended=False):
    registry=HOME/'experiments/pilot.json'
    index=read(registry) if registry.is_file() else {}
    primary=runner.baseline()
    if extended:
        primary['extended']={'D04':read(HOME/'experiments/extended.json')['baseline']}
    for ds in datasets:
        card=verify_model(ds,'pilot')
        for scope in ['test','candidate']+(['extended'] if ds=='D04' and extended else []):
            existing=index.get(scope,{}).get(ds)
            if existing:
                m=read(runner.run_path(existing)/'run.json')
            else:
                def status(i,n,f):
                    if (i-1)%200==0 or i==n:print(now(),ds,scope,i,n,f,flush=True)
                m=runner.execute(ds,scope,kind='pilot',variant='pilot',progress=status)
            key=m['run_id']
            if (m['status']!='completed' or m['scope']!=scope or m['kind']!='pilot' or m['subset']
              or m['variant']!='pilot' or m['model_version']!=card['model_version'] or m['model_assets']!=card['files']):
                raise ValueError('experiment registration failed')
            if not runner.recompute(key)['ok']:raise ValueError('recompute failed')
            comparison=compare(primary[scope][ds],key)
            out=HOME/'reports/generated/pilot'/scope
            dump(out/(ds+'.json'),comparison)
            print(now(),key,m['bad_count'],comparison['counts'],{k:v for k,v in m['metrics'].items()
                        if not isinstance(v,dict)},flush=True)
            index.setdefault(scope,{})[ds]=key
            dump(registry,index)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('datasets',nargs='+',choices=['D01','D02','D03','D04','D05'])
    p.add_argument('--extended',action='store_true')
    a=p.parse_args()
    process(a.datasets,a.extended)
