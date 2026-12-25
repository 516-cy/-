"""Independently repeat ingestion without writing to the frozen manifests or raw files.
Covers order 02 TC01–TC07, including two deliberately invalid test fixtures.
"""
from __future__ import annotations
import sys,tempfile,shutil,hashlib,json,csv,argparse,contextlib,os,traceback
from pathlib import Path
from collections import Counter
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,REGISTRY,GOLD,SEED,ddir,dump,now,lines,read,sha,hash_obj,write_csv,save_text,revision
from src.data import audit,pcb
from src.data.prepare import prepare
from src.evaluation.review import candidates,check_integrity
from src.evaluation.golden import all_test,choose,stratified_review,SCENARIOS
from src.inference import folder,verify_model

PARTS=['manifest.jsonl','train.jsonl','val.jsonl','test.jsonl','reserve.jsonl','aux.jsonl','inventory.csv','issues.csv']

def inspect_once(ds,out):
    start=now()
    # Change only the output of audit.finish. Parsers keep reading the original data.
    with patch.object(audit,'ddir',lambda key:out/REGISTRY[key]['folder']):
        stats=prepare(ds)
    replay=out/REGISTRY[ds]['folder']/'splits'
    expected=ddir(ds)/'splits'
    hashes={name:sha(replay/name) for name in PARTS}
    actual={name:sha(expected/name) for name in PARTS}
    if hashes!=actual:raise ValueError('replay differs '+ds+' '+repr([k for k in PARTS if hashes[k]!=actual[k]]))
    rows=lines(replay/'manifest.jsonl')
    audit.assert_disjoint(rows)
    if stats['issues'].get('quarantine'):raise ValueError('unreadable inputs '+ds)
    if not stats['total']==len(rows):raise ValueError('mismatched count')
    return dict(started_at=start,ended_at=now(),stats=stats,hashes=hashes,all_match=True,
                decoded=len(rows),expected_manifest=actual['manifest.jsonl'])

def negative_fixture(out):
    root=out/'D01-local-fixture'
    source=ddir('D01')/'raw'/'PCBData'
    dest=root/'raw/PCBData';dest.mkdir(parents=True,exist_ok=True)
    subset=(source/'trainval.txt').read_text(encoding='utf8').splitlines()[:3]
    (dest/'test.txt').write_text('',encoding='utf8')
    (dest/'trainval.txt').write_text('\n'.join(subset)+'\n',encoding='utf8')
    # Use copies of real files. Leave one pair intact. Truncate one test image and omit one label.
    for i,text in enumerate(subset):
        key,anno=text.split()
        key=Path(key);anno=Path(anno)
        for suffix in ['_test','_temp']:
            rel=key.with_name(key.stem+suffix+'.jpg')
            path=dest/rel
            path.parent.mkdir(exist_ok=True,parents=True)
            if i==1 and suffix=='_test':
                path.write_bytes((source/rel).read_bytes()[:12])
                broken=path.relative_to(root/'raw').as_posix()
            else:shutil.copyfile(source/rel,path)
        if i==2:
            missing=(dest/anno).relative_to(root/'raw').as_posix()
        else:
            (dest/anno).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(source/anno,dest/anno)
    with patch.object(audit,'ddir',return_value=root),patch.object(pcb,'ddir',return_value=root):
        stats=pcb.prepare()
    with (root/'splits/issues.csv').open(encoding='utf-8-sig') as f:issues=list(csv.DictReader(f))
    bad=next(x for x in issues if x['source_path']==broken and x['action']=='quarantine')
    missing_item=next(x for x in issues if x['source_path']==missing and 'missing label' in x['reason'])
    assert len(issues)==2 and stats['total']==2
    return dict(time=now(),fixture='临时目录三组原始 PCB 副本，分别保持完整、截断图像、故意缺标。未改动原文件。',
        intact_images=stats['total'],damaged=bad,missing=missing_item,continued=True)

def independent_gold():
    start=now();items=candidates()
    assert len({c['case_id'] for c in items})==len(items)
    assert len({c['sha256'] for c in items})==len(items)
    assert set(SCENARIOS)=={s for c in items for s in c['scenarios']}
    assert stratified_review(items)=={c['case_id'] for c in items if c['audit_sample']}
    dataset_reports={}
    for ds in REGISTRY:
        rows=all_test(ds)
        selected=choose(ds,rows)
        cv=[c for c in items if c['dataset_id']==ds]
        assert [c['sample_id'] for c in cv]==[i['sample_id'] for i in selected]
        for c in cv:
            check_integrity(c)
            assert sha(HOME/c['original_path'])==c['sha256']
        report={'from_test':len(cv),'flagged_for_review':sum(c['audit_sample'] for c in cv),
                'cases_with_masks':sum(bool(c['ground_truth'].get('mask_path')) for c in cv),
                'cases_with_boxes':sum(bool(c['ground_truth'].get('boxes')) for c in cv),
                'scenarios':dict(Counter(c['scenario'] for c in cv)),'models':{}}
        if ds=='D04':assert len({c['ground_truth']['recording_key'] for c in cv})==len(cv)
        if ds=='D01':assert len({r['pair_id'] for r in selected})==len(cv)
        if ds=='D02':
            expected={(r['category'],r['defect']) for r in rows}
            assert expected=={(r['category'],r['defect']) for r in selected}
        variants=['baseline','control'] if (folder(ds,'control')/'model.json').exists() else ['baseline']
        if (folder(ds,'pilot')/'model.json').is_file():variants.append('pilot')
        for v in variants:
            model=verify_model(ds,v)
            base=folder('D04' if ds=='D05' else ds,v)
            fit=read(base/'training_inputs.json')
            fitmeta=read(base/'training.json')
            assert all(hash_obj(fit[k])==fitmeta[k+'_signature'] for k in ('train','val'))
            test_ids={r['sample_id'] for r in rows}
            actual=set(fit['train']+fit['val'])
            assert not actual & test_ids
            train_ds='D04' if ds=='D05' else ds
            train_manifest=lines(ddir(train_ds)/'splits/manifest.jsonl')
            if v=='pilot' and train_ds in ('D02','D03'):
                dev=ddir(train_ds)/'isolated'
                train_manifest=lines(dev/'train.jsonl')+lines(dev/'val.jsonl')
                info=read(dev/'quality.json')
                assert model['training_version']==info['version']
                assert info['test_sha256']==sha(ddir(train_ds)/'splits/test.jsonl')
                assert info['exclusions_sha256']==sha(dev/'excluded.csv')
                assert info['witnesses_sha256']==sha(dev/'witness.csv')
                for s in ('train','val'):
                    assert sha(dev/(s+'.jsonl'))==info[s+'_sha256']
                    assert set(fit[s])=={r['sample_id'] for r in train_manifest if r['split']==s}
            if v=='pilot' and train_ds=='D04':
                dev=ddir('D04')/'inventory_full/development'
                train_manifest=lines(dev/'train.jsonl')+lines(dev/'val.jsonl')
                assert model['training_version']==read(dev/'quality.json')['version']
                assert all(r['unit']!='id_06' for r in train_manifest)
            if 'verifier_parity' in model:assert all(z['passed'] for z in model['verifier_parity'])
            for split in ['train','val']:
                occupied={r['sample_id'] for r in train_manifest if r['split']==split}
                assert set(fit[split])<=occupied
            hashes={r['sha256'] for r in train_manifest if r['sample_id'] in actual}
            assert not hashes & {r['sha256'] for r in rows}
            assert all(z['passed'] for z in model['parity'])
            report['models'][v]=dict(version=model['model_version'],passed_parity=len(model['parity']),
                train=len(fit['train']),val=len(fit['val']),test_id_intersection=0,test_content_intersection=0)
        dataset_reports[ds]=report
    return dict(started_at=start,ended_at=now(),candidate_sha256=sha(GOLD/'manifest.jsonl'),
       total=len(items),selected_again=True,all_files_intact=True,unique_hashes=len(items),datasets=dataset_reports)

def verify(out):
    if (HOME/'PORTABLE').is_file():raise ValueError('TC01–TC07 需要完整原始数据目录')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    replay=dict(started_at=now(),git=revision(),seed=SEED,iterations=[],all_match=False)
    with tempfile.TemporaryDirectory(prefix='data-audit-') as tmp:
        root=Path(tmp)
        replay['faults']=negative_fixture(root)
        for i in range(2):
            result={}
            for ds in REGISTRY:
                result[ds]=inspect_once(ds,root/str(i))
                print(now(),'repeat',i+1,ds,'files and assignment match',flush=True)
            replay['iterations'].append(result)
            dump(out/'split_replay.json',replay)
        first,second=replay['iterations']
        for k in REGISTRY:assert first[k]['hashes']==second[k]['hashes']
        replay['coverage']=independent_gold()
        replay.update(ended_at=now(),all_match=True)
        dump(out/'split_replay.json',replay)
        print('All split manifests and input checks passed.',flush=True)
    return replay

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HOME/'reports/generated/acceptance')
    args=ap.parse_args()
    verify(args.out)
