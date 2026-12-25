
"""Separate sign-off of AI-assisted deliverables. Never modifies reference labels."""
from __future__ import annotations
from src.common import HOME,read,sha,revision,hash_obj
from src.evaluation import review
from src.evaluation.runner import run_path

TOPICS=(
    ('AI01','数据标注与划分','检查原始位置、类别映射、跨集重复和损坏文件隔离。','src/data/ 及 datasets/*/splits/'),
    ('AI02','训练与推理','核对训练、验证边界，抽查阈值、导出误差、模型及哈希。','src/inference.py 及 models/*/model.json'),
    ('AI03','黄金集抽检','确认预抽项的原件、标签、首次与最近决定。记录退回和修订情况。','核验留档中的 audit.csv 与 history.jsonl'),
    ('AI03B','正式集真值','逐条核对真值、签核人与版本，保留争议和更正记录。','golden_test_set/versions/ 与核验留档'),
    ('AI04','工作台交互','操作四个页面，核对真实响应、异常处理、图层和导出报告。','web/、src/api/ 和 tests/browser.cjs'),
    ('AI05','指标与归因','核对正类、IoU、同分、像素分桶及原始预测复算。另存各错例的个人意见。','src/evaluation/metrics.py 和对应错误样本'),
    ('AI06','工程交付','核对提交、分支、标签、依赖、仓库大小与独立克隆恢复记录。','README.md、Git 历史与 TC25')
)
CODES={a[0] for a in TOPICS}
FIELDS=['seq','topic','decision','reviewer','at','modified','prior','updated','notes','evidence',
        'git_revision','manifest_sha256','candidate_history_sha256']
def context():
    with review.LOCK:
        status=review.summary()
        status.pop('last')
        events=review.revision_rows()
        audit={c['case_id'] for c in review.candidates() if c['audit_sample']}
        scoped={'audit':hash_obj([r for r in events if r['case_id'] in audit]),'all':hash_obj(events)}
        return status,revision(),sha(review.GOLD/'manifest.jsonl'),scoped

def reason(topic,stat):
    if topic=='AI03':
        if not stat['audit_target'] or stat['audit_checked']!=stat['audit_target']:return '预抽检项目尚未全部核验'
        if (stat['audit_pass_rate'] or 0)<.95:return '最新抽检通过率未达到 95%'
    if topic=='AI03B' and (not stat['total'] or stat['approved']!=stat['total']):return '尚未逐条通过全部候选真值'
    return ''

def validate(topic,payload,stat):
    if topic not in CODES:raise KeyError(topic)
    if payload['acknowledged'] is not True:raise ValueError('请核对证据后由本人明确确认')
    for k in ('reviewer','notes','evidence','prior','updated'):
        value=payload[k].strip()
        if not value and (payload['modified'] or k in ('reviewer','notes','evidence')):
            raise ValueError('请填写复核人、证据位置和依据，修改过时还要记录前后差异')
        if value.startswith(('=','+','-','@')) or '\x00' in value:raise ValueError('请以文字开头填写核验内容')
    if not payload['modified'] and (payload['prior'].strip() or payload['updated'].strip()):
        raise ValueError('有修改记录时，请选择已修改')
    if payload['decision']=='approved' and reason(topic,stat):raise ValueError(reason(topic,stat))

def snapshot(records,ctx):
    status,rev,manifest,history=ctx
    items=[]
    for code,title,prompt,source in TOPICS:
        rows=[x for x in records if x['topic']==code]
        row=rows[-1] if rows else None
        block=reason(code,status)
        current='pending'
        if row:
            changed=row['git_revision']!=rev or row['manifest_sha256']!=manifest
            if code in ('AI03','AI03B'):changed|=row['candidate_history_sha256']!=history['audit' if code=='AI03' else 'all']
            current='recheck' if changed or (block and row['decision']=='approved') else row['decision']
        items.append(dict(topic=code,title=title,instructions=prompt,source=source,status=current,
                          block=block,history=rows))
    return dict(items=items,approved=sum(r['status']=='approved' for r in items),total=len(items),
                events=len(records),git=rev,manifest=manifest,history=history,
                candidate={k:status[k] for k in ['approved','total','audit_checked','audit_target','audit_pass_rate']})

def cases(opinions):
    if (HOME/'PORTABLE').exists():return []
    p=HOME/'badcases/examples.json'
    if not p.is_file():return []
    result=[]
    for item in read(p):
        run=item['run_id'];case=item['case_id']
        responses=[r for r in opinions if r['run_id']==run and r['case_id']==case]
        result.append(dict(number=item['num'],dataset=item['dataset_id'],name=item['title'],
                 run=run,case=case,count=len(responses),available=(run_path(run)/'run.json').is_file()))
    return result
