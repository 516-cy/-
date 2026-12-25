"""Read-only review dossier. The recorded reviewer controls the decision, never this exporter."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from src.common import now, revision, read, sha, hash_obj, safe_child
from src.evaluation import review,checklist
from src.evaluation.runner import run_path


def _json(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def _csv(rows, fields):
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer, fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return ('\ufeff'+buffer.getvalue()).encode()


def make_pack(opinions,checks=()):
    """Serialize one consistent view of candidate, formal, and badcase decisions."""
    with review.LOCK:
        items=review.candidates()
        by_id={c['case_id']:c for c in items}
        history=review.revision_rows()
        first={}
        for e in history:
            c=by_id.get(e['case_id'])
            if not c or e['source_sha256']!=c['sha256'] or e['case_sha256']!=hash_obj(c):
                raise ValueError('核验历史与候选原件不一致')
            if e['decision'] not in ('approved','rejected') or not e['reviewer'].strip() or not e['notes'].strip():
                raise ValueError('核验记录不完整')
            first.setdefault(e['case_id'], e)
        stat=review.summary()
        last=stat.pop('last')
        audit=[first[c['case_id']] for c in items if c['audit_sample'] and c['case_id'] in first]
        stat.update(created=now(),commit=revision(),events=len(history),conclusions=len(opinions),
                    reviewed_errors=len({(r['run_id'],r['case_id']) for r in opinions}),
                    audit_first_approved=sum(r['decision']=='approved' for r in audit),
                    audit_first_pass_rate=sum(r['decision']=='approved' for r in audit)/len(audit) if audit else None,
                    manifest_sha256=sha(review.GOLD/'manifest.jsonl'))
        rows=[]
        for c in sorted(items,key=lambda r:(not r['audit_sample'],r['dataset_id'],r['case_id'])):
            cid=c['case_id']
            latest=last.get(cid,{})
            if latest:
                review.check_integrity(c)
            rows.append(dict(case_id=cid,dataset_id=c['dataset_id'],scenario=c['scenario'],
                     audit=int(c['audit_sample']),input_path=c['input_path'],label=c['ground_truth']['label'],
                     source_sha256=c['sha256'],case_sha256=hash_obj(c),
                     first_decision=first.get(cid,{}).get('decision',''),
                     decision=latest.get('decision',''),reviewer=latest.get('reviewer',''),
                     reviewed_at=latest.get('reviewed_at',''),notes=latest.get('notes','')))
        files={'candidates.jsonl':(review.GOLD/'manifest.jsonl').read_bytes(),
               'latest.csv':_csv(rows,list(rows[0])),
               'audit.csv':_csv([r for r in rows if r['audit']],list(rows[0])),
               'history.jsonl':b''.join((json.dumps(e,ensure_ascii=False)+'\n').encode() for e in history),
               'human_conclusions.csv':_csv(opinions,['seq','run_id','case_id','reviewer','conclusion','at'])}
        for name in ['versions/v1.0-rc1.json','versions/changelog.md','review/label_changes.csv',
                     'review/human_review.csv','review/events.jsonl']:
            path=review.GOLD/name
            if path.is_file():
                files[name]=path.read_bytes()
        if stat['published']:
            formal=read(review.GOLD/'versions/v1.0.json')
            if (sha(review.GOLD/'versions/v1.0.jsonl')!=formal['sha256'] or
                    sha(review.GOLD/'review/events.jsonl')!=formal['review_history_sha256']):
                raise ValueError('正式集或核验历史与发布记录不一致')
            for name in ['versions/v1.0.jsonl','versions/v1.0.json']:
                files[name]=(review.GOLD/name).read_bytes()
        splits=[]
        for ds in sorted({r['dataset_id'] for r in rows}):
            chunk=[r for r in rows if r['dataset_id']==ds]
            all_counts=Counter(r['decision'] for r in chunk)
            audit_counts=Counter(r['decision'] for r in chunk if r['audit'])
            splits.append(dict(dataset=ds,total=len(chunk),approved=all_counts['approved'],
                               rejected=all_counts['rejected'],pending=all_counts[''],
                               audit_target=sum(audit_counts.values()),audit_approved=audit_counts['approved'],
                               audit_rejected=audit_counts['rejected'],audit_pending=audit_counts['']))
        files['by_dataset.csv']=_csv(splits,list(splits[0]))
        current=checklist.snapshot(checks,checklist.context())
        stat.update(ai_events=current['events'],ai_approved=current['approved'],ai_total=current['total'])
        files['ai_history.csv']=_csv(checks,checklist.FIELDS)
        files['ai_history.jsonl']=b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in checks)
        view=[]
        for item in current['items']:
            latest_vote=item['history'][-1] if item['history'] else {}
            view.append({k:item[k] for k in ('topic','title','status','block')}|latest_vote)
        columns=['topic','title','status','block']+[k for k in checklist.FIELDS if k!='topic']
        files['ai_latest.csv']=_csv(view,columns)
        files['status.json']=_json(stat)
    for op in opinions:
        run=op['run_id']
        key=op['case_id']
        if not key or '/' in key or '\\' in key or ':' in key:
            raise ValueError('异常样本编号无效')
        path=safe_child(run_path(run)/'badcases',key+'.json')
        data=read(path)
        if data['case_id']!=key:
            raise ValueError('问题记录与复核编号不一致')
        files[f'badcases/{run}/{key}.json']=path.read_bytes()
        files[f'badcases/{run}/run.json']=(run_path(run)/'run.json').read_bytes()
    files['README.txt']=('\ufeff人工核验留档　'+stat['created']+'\n'
      'status.json 包含抽检首轮通过率与最新通过率。无记录时为 null。\n'
      'audit.csv 是预抽检子集，latest.csv 是所有候选的最近一次决定。空白表示尚未核验。\n'
      'history.jsonl 依次记录每次提交，核验过的原件已按摘要校验。未核验的原件没有由此获得认可。\n'
      'ai_latest.csv 列出七项 AI 产物复核的当前状态，ai_history.csv 和 ai_history.jsonl 保留全部历次意见。\n'
      'recheck 表示代码、候选版本或相关核验历史发生变化，建议重新核对。\n'
      'human_conclusions.csv 记录错误样本复核，相关原始分析位于 badcases。没有人工结论时只含表头。\n'
      '只有 status.json 中 published 为 true 才包含正式发布清单。人员署名为线下自报，未经第三方认证。\n'
      '本文件可能含姓名、工号与复核意见。请限定内部使用。未打包图片、音频、模型及其他上传记录。\n').encode()
    files['SHA256SUMS.txt']=''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n'
                                      for name,data in sorted(files.items())).encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for name,data in files.items():
            z.writestr(name,data)
    return buf.getvalue()
