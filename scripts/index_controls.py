"""Record complete, verified controls without replacing any existing comparison."""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,RUNS,read,dump,sha
from src.evaluation.runner import recompute,run_path,baseline
from src.inference import verify_model
def register(ids):
    path=HOME/'experiments/controls.json'
    index=read(path) if path.is_file() else {}
    for key in ids:
        folder=run_path(key)
        m=read(folder/'run.json')
        if m['status']!='completed' or m['kind']!='control' or m.get('variant')!='control' or m['subset']:
            raise ValueError('only complete control runs are eligible')
        ds=m['dataset_id'];scope=m['scope']
        if scope not in ['candidate','test']:raise ValueError('unexpected scope')
        expected=read(run_path(baseline()[scope][ds])/'run.json')
        if m['input_hash']!=expected['input_hash']:raise ValueError('comparison population changed')
        card=verify_model(ds,'control')
        if m['model_version']!=card['model_version']:raise ValueError('model version does not match')
        if index.get(scope,{}).get(ds,key)!=key:raise ValueError('refusing to overwrite a control')
        if not recompute(key)['ok']:raise ValueError('cannot reproduce')
        index.setdefault(scope,{})[ds]=key
        print('checked',scope,ds,key,flush=True)
    dump(path,{k:dict(sorted(v.items())) for k,v in index.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ids',nargs='+')
    register(p.parse_args().ids)
