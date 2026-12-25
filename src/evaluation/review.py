"""Human decisions are explicit, append-only events. The candidate remains immutable."""
from __future__ import annotations
import math,csv,io,threading
from src.common import GOLD,lines,read,dump,write_csv,write_lines,now,sha,save_text,real_path,hash_obj
from src.evaluation.golden import CANDIDATE_VERSION
LOCK=threading.RLock()

def candidates():
    path=GOLD/'manifest.jsonl'
    desc=read(GOLD/'versions'/f'{CANDIDATE_VERSION}.json')
    if sha(path)!=desc['sha256']: raise ValueError('候选集清单与冻结记录不符')
    return lines(path)

def revision_rows():
    p=GOLD/'review'/'events.jsonl'
    return lines(p) if p.exists() else []

def summary():
    with LOCK:
        items=candidates()
        actions=revision_rows()
        last={r['case_id']:r for r in actions}
        audit={r['case_id'] for r in items if r['audit_sample']}
        sampled=[r for r in last.values() if r['case_id'] in audit]
        passes=sum(r['decision']=='approved' for r in sampled)
        rejected=sum(r['decision']=='rejected' for r in last.values())
        passed=sum(r['decision']=='approved' for r in last.values())
        rate=passes/len(sampled) if sampled else None
        return dict(version=CANDIDATE_VERSION,total=len(items),approved=passed,rejected=rejected,
            pending=len(items)-len(last),audit_target=len(audit),audit_checked=len(sampled),
            audit_approved=passes,audit_pass_rate=rate,audit_required=math.ceil(.2*len(items)),
            published=(GOLD/'versions/v1.0.json').is_file(),last=last)

def decide(case_id,decision,reviewer,notes,acknowledged):
    with LOCK:
        if (GOLD/'versions/v1.0.json').exists():raise ValueError('版本已发布，请在新版本中修改')
        if not acknowledged or not reviewer.strip() or decision not in ('approved','rejected'):
            raise ValueError('需要本人确认已核对原始样本和标签并署名')
        if not notes.strip():raise ValueError('请填写核验依据或更正建议')
        if any(v.lstrip().startswith(('=','+','-','@')) for v in (reviewer,notes)):raise ValueError('请用文字开头')
        items=candidates()
        row=next((c for c in items if c['case_id']==case_id),None)
        if not row:raise KeyError(case_id)
        check_integrity(row)
        event=dict(case_id=case_id,decision=decision,reviewer=reviewer.strip(),reviewed_at=now(),
                   notes=notes.strip(),source_sha256=row['sha256'],case_sha256=hash_obj(row))
        history=revision_rows()+[event]
        write_lines(GOLD/'review/events.jsonl',history)
        latest={e['case_id']:e for e in history}
        records=[]
        for c in sorted(items,key=lambda x:not x['audit_sample']):
            meta=latest.get(c['case_id'],{})
            records.append(dict(case_id=c['case_id'],dataset_id=c['dataset_id'],scenario=c['scenario'],
                input_path=c['input_path'],source_label=c['ground_truth']['label'],audit_sample=int(c['audit_sample']),
                **{k:meta.get(k,'') for k in ['decision','reviewer','reviewed_at','notes']}))
        write_csv(GOLD/'review/human_review.csv',records)
        return event

def check_integrity(c):
    for p,d in [(c['input_path'],c['sha256']),(c.get('annotation_path'),c.get('annotation_sha256')),
                (c['ground_truth'].get('mask_path'),c['ground_truth'].get('mask_sha256'))]:
        if p and sha(real_path(p))!=d:raise ValueError('原始输入、框或掩膜已变更，需单独建版')

def publish():
    with LOCK:
        stat=summary()
        if stat['published']:raise ValueError('版本已发布')
        if (not stat['total'] or stat['approved']!=stat['total'] or stat['audit_checked']<stat['audit_required']
            or (stat['audit_pass_rate'] or 0)<.95): raise ValueError('抽检比例、通过率或全量 GT 人工核验未满足要求')
        approved=[]
        for c in candidates():
            check_integrity(c)
            event=stat['last'][c['case_id']]
            if hash_obj(c)!=event['case_sha256']:raise ValueError('核验后清单被修改')
            approved.append(c | dict(review_status='human_verified',review=event,golden_version='v1.0'))
        save=GOLD/'versions/v1.0.jsonl'
        write_lines(save,approved)
        record=dict(version='v1.0',basis=CANDIDATE_VERSION,created=now(),total=len(approved),
                    status='published',sha256=sha(save),review_history_sha256=sha(GOLD/'review/events.jsonl'))
        dump(GOLD/'versions/v1.0.json',record)
        changes=GOLD/'versions/changelog.md'
        save_text(changes,changes.read_text(encoding='utf-8')+f"\n{now()} · v1.0 全量 GT 已核验，正式集单独保存。\n")
        return record
