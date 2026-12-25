
"""Make a development-only view from the complete, verified MIMII archives."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ddir,read,sha,hash_obj,write_lines,lines,dump,now
from src.data.audit import assert_disjoint

def partition(rows):
    groups={'id_00':'train','id_02':'train','id_04':'val','id_06':'test'}
    mixtures=defaultdict(set)
    splits={'train':[],'val':[],'test':[]}
    for row in rows:
        sp=groups[row['unit']]
        if (row['dataset_id']!='D04' or row['group_id']!=row['unit'] or
          (sp=='test')!=(row['split']=='test')):raise ValueError('unexpected holdout')
        mixtures[row['recording_key']].add(row['condition'])
        splits[sp].append(dict(row,split=sp,purpose='pilot_'+sp))
    if (len(mixtures)*3!=len(rows) or any(c!={'6 dB','0 dB','-6 dB'} for c in mixtures.values())):
        raise ValueError('unpaired mixtures')
    assert_disjoint(sum(splits.values(),[]))
    return splits

def prepare():
    folder=ddir('D04')/'inventory_full'
    meta=read(folder/'quality.json')
    if meta['manifest_sha256']!=sha(folder/'manifest.jsonl') or meta['total']!=12615:
        raise ValueError('unverified source')
    data=partition(lines(folder/'manifest.jsonl'))
    out=folder/'development'
    split=data['train']+data['val']
    version='dev-'+hash_obj(split)[:12]
    info=dict(version=version,parent=meta['version'],parent_sha256=meta['manifest_sha256'],time=now(),files={},
              reserved=len(data['test']),n=len(split),cross_split_exact=0,cross_split_machines=0)
    if len(data['test'])!=3414:raise ValueError('held-out data size unexpected')
    for tag in ['train','val']:
        items=[dict(r,dataset_version=version) for r in data[tag]]
        path=out/(tag+'.jsonl')
        write_lines(path,items)
        info['files'][tag]=dict(n=len(items),sha256=sha(path),
             counts=dict(Counter(i['unit']+'/'+i['label']+'/'+i['condition'] for i in items)))
    dump(out/'quality.json',info)
    print(info,flush=True)
if __name__=='__main__':prepare()
