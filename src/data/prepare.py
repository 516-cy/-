"""Run with python -m src.data.prepare D01 D02 D03 D04 D05."""
from __future__ import annotations
import argparse
from src.common import REGISTRY
from src.data import pcb,mvtec,casting,pump

def prepare(ds):
    if ds in ('D04','D05'): return pump.prepare(ds)
    return {'D01':pcb.prepare,'D02':mvtec.prepare,'D03':casting.prepare}[ds]()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('datasets',nargs='+',choices=sorted(REGISTRY))
    a=ap.parse_args()
    errors=[]
    for name in a.datasets:
        try:
            stats=prepare(name)
            if stats['issues'].get('quarantine'): errors.append(name+' has unreadable files')
        except Exception as e:
            errors.append(f'{name} {e}')
    if errors:raise SystemExit('\n'.join(errors))
