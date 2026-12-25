"""Form a frozen, stratified review candidate set without opening any predictions."""
from __future__ import annotations
import argparse, math, shutil
from collections import Counter,defaultdict
from pathlib import Path
from src.common import (ROOT,HOME,GOLD,REGISTRY,SEED,ddir,raw_path,rank,sha,read,lines,
                        hash_obj,write_lines,write_csv,save_text,dump,now,safe_child)

SCENARIOS=read(ROOT/'configs/scenarios.json')
CANDIDATE_VERSION='v1.0-rc1'
SIZES={'D01':120,'D02':150,'D03':120,'D04':120,'D05':60}

def area(b):
    x,y,u,v=b['bbox']
    return (u-x)*(v-y)

def scenario(r):
    ds=r['dataset_id']
    y=r['label']
    note=''
    if ds=='D01':
        boxes=r['boxes']
        labels={b['class'] for b in boxes}
        tags=['GT01'] if not boxes else ['GT02']
        if any(area(b)<1024 for b in boxes):tags.append('GT03')
        if {'mousebite','spur'}<=labels or {'open','short'}<=labels: tags.append('GT04')
        primary='GT03' if 'GT03' in tags else tags[-1]
        why='参考模板空框' if not boxes else '依据官方框的面积和共现类别'
    elif ds=='D02':
        primary='GT05' if y=='normal' else 'GT07' if r['area_fraction']<.005 else 'GT06'
        tags=['GT06','GT07'] if primary=='GT07' else [primary]
        why=f"{r['category']} / {r['defect']}，掩膜占比 {r['area_fraction']:.4%}"
    elif ds=='D03':
        primary='GT08' if y=='OK' else ('GT10' if r.get('similar_train',False) or r.get('near_ok',False) else 'GT09')
        tags=[primary]
        why='公开目录标签'
        if y=='NG':
            why='与 OK 图的 dHash 近邻或与开发候选图轮廓相似' if primary=='GT10' else '其余公开 NG 图'
            note='严重程度待人工确认，未作为监督标签'
    elif ds=='D04':
        tags=['GT11' if y=='normal' else 'GT12']
        if r['condition']!='6 dB':tags.append('GT13')
        if r['condition']=='-6 dB' and y=='abnormal':
            tags.append('GT14')
            note='低信噪比不等于机械故障程度轻，强度待人工确认'
        primary=tags[-1]
        why=f"{r['unit']} / {r['condition']} / {y}"
    else:
        primary='GT15' if r['condition']=='source' else 'GT16'
        tags=['GT15','GT16']
        why=f"{r['unit']} / {r['condition']}。不推断具体物理工况。"
    level='hard' if primary in ('GT03','GT04','GT07','GT10','GT13','GT14','GT16') else (
        'easy' if primary in ('GT01','GT05','GT08','GT11') else 'medium')
    return primary,tags,level,why,note

def ordered(rows):
    return sorted(rows,key=lambda r:rank(r['sample_id']))

def choose(ds,rows):
    if any(r['split']!='test' for r in rows):raise ValueError('Golden can only use test samples')
    picks=[]
    def add(seq,n):
        subset=list(seq)[:n]
        if len(subset)!=n:raise ValueError(f'{ds} insufficient stratum: expected {n}, got {len(subset)}')
        picks.extend(subset)
    if ds=='D01':
        for group,k in [('group12000',10),('group12100',40),('group12300',30),('group90100',20)]:
            within=ordered(r for r in rows if r['group_id']==group and r['boxes'])
            by_scene=defaultdict(list)
            for r in within:by_scene[scenario(r)[0]].append(r)
            balanced=[]
            while any(by_scene.values()):
                for key in sorted(by_scene):
                    if by_scene[key]:balanced.append(by_scene[key].pop())
            add(balanced,k)
        # A normal reference and its paired defective image must not inflate the sample count.
        used={r['pair_id'] for r in picks}
        add(ordered(r for r in rows if not r['boxes'] and r['pair_id'] not in used),20)
    elif ds=='D02':
        for cat in sorted({r['category'] for r in rows}):
            sub=[r for r in rows if r['category']==cat]
            bad=[r for r in sub if r['label']=='anomaly']
            by_type=defaultdict(list)
            for r in bad:by_type[r['defect']].append(r)
            chosen=[min(v,key=lambda r:(r['area'],rank(r['sample_id']))) for v in by_type.values()]
            n=max(7,len(chosen))
            add(chosen,len(chosen))
            add(ordered(r for r in bad if r not in chosen),n-len(chosen))
            add(ordered(r for r in sub if r['label']=='normal'),10-n)
    elif ds=='D03':
        normal=ordered(r for r in rows if r['label']=='OK')
        add(normal,60)
        for tag in ('GT09','GT10'):
            add(ordered(r for r in rows if scenario(r)[0]==tag),30)
    elif ds=='D04':
        for label in ['normal','abnormal']:
            keys=sorted({r['recording_key'] for r in rows if r['label']==label},key=rank)
            for j,condition in enumerate(['6 dB','0 dB','-6 dB']):
                chosen=set(keys[j*20:(j+1)*20])
                add(ordered(r for r in rows if r['condition']==condition and r['recording_key'] in chosen),20)
    else:
        for group in ('section_00','section_01','section_02'):
            for condition in ['source','target']:
                for label in ['normal','abnormal']:
                    add(ordered(r for r in rows if r['unit']==group and r['label']==label and r['condition']==condition),5)
    if len(picks)!=SIZES[ds] or len({p['sha256'] for p in picks})!=len(picks):
        raise ValueError('duplicate or missing sample')
    return sorted(picks,key=lambda r:r['sample_id'])

def case_from_row(r):
    ds=r['dataset_id']
    scenario_id,tags,level,why,note=scenario(r)
    y=r['label']
    gt={'label':y}
    if ds=='D01':
        gt.update(boxes=r['boxes'],bbox=[b['bbox'] for b in r['boxes']],
                  **{'class':[b['class'] for b in r['boxes']]},source=r['label_source'])
    elif ds=='D02':
        gt.update(image_label=y,category=r['category'],defect_type=r['defect'],
                  mask_path=(ddir(ds)/'raw'/r['mask']).relative_to(HOME).as_posix() if r['mask'] else None,
                  mask_sha256=r['mask_sha256'],area_px=r['area'],area_fraction=r['area_fraction'])
    elif ds=='D03':gt.update(source=r['label_source'])
    else:gt.update(unit=r['unit'],condition=r['condition'],audio_source=r['source_path'],
              sample_rate=r['sample_rate'],duration=r['duration'],channels=r['channels'],recording_key=r['recording_key'])
    expected={'expected_class':y,'judge':SCENARIOS[scenario_id][2]}
    if ds=='D01':expected.update(must_detect=bool(r['boxes']),classes=gt['class'],iou_min=.5)
    if ds=='D02':expected.update(must_localize=y=='anomaly')
    original=raw_path(r).relative_to(HOME).as_posix()
    return dict(case_id=r['sample_id'].replace(ds+'_',ds+'_TEST_',1),sample_id=r['sample_id'],
        dataset_id=ds,dataset_version=r['dataset_version'],task_type=REGISTRY[ds]['task'],
        input_path=original,original_path=original,sha256=r['sha256'],split='test',group_id=r['group_id'],
        annotation_path=(ddir(ds)/'raw'/r['annotation']).relative_to(HOME).as_posix() if r.get('annotation') else None,
        annotation_sha256=r.get('annotation_sha256',''),ground_truth=gt,scenario=scenario_id,scenarios=tags,
        scenario_name=SCENARIOS[scenario_id][1],selection_evidence=why,difficulty=level,
        expected_output=expected,review_status='source_labeled_pending_human',review_note=note)

def all_test(ds):
    raw=lines(ddir(ds)/'splits'/'test.jsonl')
    if ds=='D03':
        ok=[int(r['dhash'],16) for r in raw if r['label']=='OK']
        for r in raw:
            if r['label']=='NG':
                d=int(r['dhash'],16)
                r['near_ok']=min((d^v).bit_count() for v in ok)<=3
    return raw

def selected_copy(c):
    folder=GOLD/REGISTRY[c['dataset_id']]['folder']
    folder.mkdir(parents=True,exist_ok=True)
    def copy(rel,digest,suffix):
        if not rel:return None
        source=safe_child(HOME,rel)
        if sha(source)!=digest:raise ValueError(f'changed source: {rel}')
        target=folder/(c['case_id']+suffix+source.suffix.lower())
        if not target.exists():shutil.copyfile(source,target)
        if sha(target)!=digest:raise ValueError(f'existing content differs: {target.name}')
        return target.relative_to(HOME).as_posix()
    c['input_path']=copy(c['input_path'],c['sha256'],'')
    gt=c['ground_truth']
    if gt.get('mask_path'):
        gt['original_mask_path']=gt['mask_path']
        gt['mask_path']=copy(gt['mask_path'],gt['mask_sha256'],'_mask')
    if c.get('annotation_path'):
        c['original_annotation_path']=c['annotation_path']
        c['annotation_path']=copy(c['annotation_path'],c['annotation_sha256'],'_boxes')
    return c

def stratified_review(cases):
    by=defaultdict(list)
    for c in cases:by[(c['dataset_id'],c['scenario'])].append(c)
    out=set()
    for v in by.values():
        out.update(c['case_id'] for c in sorted(v,key=lambda c:rank('review:'+c['case_id']))[:math.ceil(len(v)*.2)])
    return out

def build():
    if (GOLD/'versions/v1.0.json').exists():raise ValueError('published snapshot locked')
    cases=[]
    counts={}
    for ds in REGISTRY:
        rows=all_test(ds)
        picked=choose(ds,rows)
        testing={r['sample_id'] for r in picked}
        disallowed={r['sample_id'] for split in ('train','val') for r in lines(ddir(ds)/'splits'/(split+'.jsonl'))}
        if disallowed & testing:raise ValueError('development leak')
        selected=[selected_copy(case_from_row(r)) for r in picked]
        cases.extend(selected)
        counts[ds]=len(selected)
        print(ds,len(rows),len(selected),flush=True)
    if len({c['case_id'] for c in cases})!=len(cases):raise ValueError('duplicate case_id')
    if {tag for c in cases for tag in c['scenarios']}!=set(SCENARIOS):raise ValueError('missing business scenario')
    audit=stratified_review(cases)
    for c in cases:
        c['audit_sample']=c['case_id'] in audit
        c['golden_version']=CANDIDATE_VERSION
    dest=GOLD/'manifest.jsonl'
    if dest.exists() and hash_obj(lines(dest))!=hash_obj(cases):
        raise ValueError('reject overwriting existing snapshot; create a new version')
    write_lines(dest,cases)
    by_scenario=dict(Counter(t for c in cases for t in c['scenarios']))
    record=dict(version=CANDIDATE_VERSION,status='candidate',created=now(),seed=SEED,counts=counts,
        total=len(cases),scenario_counts=by_scenario,sha256=sha(dest),audit_target=len(audit),
        selection='不读取预测。D01 按板组、框面积与共现抽取，D02 按品类与缺陷目录覆盖，D03 按二分类与轮廓近邻分层，D04 同编号不跨噪声重复入选，D05 按 section × 域 × 正常性分层。')
    vfile=GOLD/'versions'/f'{CANDIDATE_VERSION}.json'
    if not vfile.exists():
        dump(vfile,record)
        save_text(GOLD/'versions/changelog.md',f"# 测试集变更\n\n{record['created']} · {CANDIDATE_VERSION} 候选集，{len(cases)} 项。沿用公开标注，未签审。分层抽检目标 {len(audit)} 项。正式发布要求逐条人工核验。\n")
    target=GOLD/'review'/'human_review.csv'
    if not target.exists():
        write_csv(target,[dict(case_id=c['case_id'],dataset_id=c['dataset_id'],scenario=c['scenario'],
              input_path=c['input_path'],source_label=c['ground_truth']['label'],audit_sample=int(c['audit_sample']),
              decision='',reviewer='',reviewed_at='',notes='') for c in sorted(cases,key=lambda x:not x['audit_sample'])])
        write_csv(GOLD/'review'/'label_changes.csv',[],['case_id','before','after','reviewer','reason','reviewed_at'])
    print(record,flush=True)
    return record

if __name__=='__main__':build()
