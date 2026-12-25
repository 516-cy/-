"""Verify saved outputs without access to raw training data."""
from src.common import HOME,read,lines,dump
from src.evaluation.metrics import detection,binary,audio
from station.pcb import small_ap
root=HOME/'validation'
results={}
def verify(name,actual,expected):
    if actual!=expected:raise ValueError('复算不一致 '+name)
    results[name]='PASS'
    print(name,'PASS')
if __name__=='__main__':
    pcb=read(root/'pcb-full.json')
    rows=lines(root/'pcb-full.jsonl')
    verify('PCB',dict(detection(rows),small=small_ap(rows)),pcb['blend'])
    for key,metrics in read(root/'acoustic-full.json')['results'].items():
        verify(key,audio(lines(root/(key+'-audio.jsonl'))),metrics)
    verify('casting',binary(lines(root/'casting-compact.jsonl'),'NG'),read(root/'casting-compact.json')['metrics'])
    for key,metrics in read(root/'fusion.json')['results'].items():
        verify('fusion-'+key,binary(lines(root/('fusion-'+key+'.jsonl')),'NG'),metrics)
    dump(root/'recalculated.json',results)
