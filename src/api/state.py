"""SQLite state for local tasks. Evidence directories remain independently readable."""
from __future__ import annotations
import csv,sqlite3,json,threading,time
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from src.common import RUNTIME,RUNS,HOME,ROOT,read,now,write_csv
from src.evaluation.runner import execute,rid,run_path

DB=RUNTIME/'tasks.sqlite3'
POOL=ThreadPoolExecutor(max_workers=1,thread_name_prefix='qc-infer')
LOCK=threading.Lock()

@contextmanager
def connection():
    DB.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(DB,timeout=20)
    conn.row_factory=sqlite3.Row
    try:
        with conn:yield conn
    finally:conn.close()

def setup():
    with connection() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS tasks(
           task_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, scope TEXT NOT NULL, status TEXT NOT NULL,
           requested INTEGER, done INTEGER DEFAULT 0, failed INTEGER DEFAULT 0, created_at TEXT NOT NULL,
           finished_at TEXT, request TEXT, error TEXT, kind TEXT, model_version TEXT);
        CREATE TABLE IF NOT EXISTS audit(
           seq INTEGER PRIMARY KEY, at TEXT, action TEXT, dataset_id TEXT, task_id TEXT, note TEXT);
        CREATE TABLE IF NOT EXISTS ai_reviews(
           seq INTEGER PRIMARY KEY, topic TEXT NOT NULL, decision TEXT NOT NULL, reviewer TEXT NOT NULL,
           at TEXT NOT NULL, modified INTEGER NOT NULL, prior TEXT NOT NULL, updated TEXT NOT NULL,
           notes TEXT NOT NULL, evidence TEXT NOT NULL, git_revision TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
           candidate_history_sha256 TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS badcase_reviews(
           seq INTEGER PRIMARY KEY, run_id TEXT, case_id TEXT, reviewer TEXT, conclusion TEXT, at TEXT);
        """)
        # Local single-server deployment. Retain an explicit restart event for unfinished work.
        db.execute("UPDATE tasks SET status='failed',finished_at=?,error='服务重启，任务中断' WHERE status in ('running','queued')",(now(),))
        for p in sorted(RUNS.glob('*/run.json')):
            m=read(p)
            if m['status']=='running':continue
            db.execute("""INSERT OR REPLACE INTO tasks
            (task_id,dataset_id,scope,status,requested,done,failed,created_at,finished_at,request,error,kind,model_version)
            VALUES(?,?,?,?,?,?,?,?,?,COALESCE((SELECT request FROM tasks WHERE task_id=?),?),?,?,?)""",
                (m['run_id'],m['dataset_id'],m['scope'],m['status'],m['requested'],m['succeeded']+m['failed'],m['failed'],
                m['started_at'],m.get('ended_at'),m['run_id'],json.dumps(m.get('parameters',{})),m.get('error'),m['kind'],m.get('model_version')))
        db.execute("INSERT INTO audit(at,action,note) VALUES(?,?,?)",(now(),'startup','local workbench ready'))

def audit(action,dataset='',task='',note=''):
    with connection() as db:
        db.execute("INSERT INTO audit(at,action,dataset_id,task_id,note) VALUES(?,?,?,?,?)",
                   (now(),action,dataset,task,note[:320]))

def task(task_id):
    with connection() as db:
        row=db.execute('SELECT * FROM tasks WHERE task_id=?',(task_id,)).fetchone()
    if not row:raise KeyError(task_id)
    obj=dict(row)
    if obj.get('request'):obj['request']=json.loads(obj['request'])
    return obj

def recent(n=50):
    with connection() as db:
        return [dict(r) for r in db.execute('SELECT task_id,dataset_id,scope,status,done,requested,failed,created_at,finished_at,error,kind,model_version FROM tasks ORDER BY created_at DESC,rowid DESC LIMIT ?',(n,))]

def checklist_log(db):
    return [dict(x) for x in db.execute('SELECT * FROM ai_reviews ORDER BY seq')]

def checklist_view():
    from src.evaluation import checklist,review
    with LOCK,connection() as db,review.LOCK:
        out=checklist.snapshot(checklist_log(db),checklist.context())
        opinions=[dict(row) for row in db.execute('SELECT run_id,case_id FROM badcase_reviews ORDER BY seq')]
        out['examples']=checklist.cases(opinions)
        return out

def record_check(topic,payload):
    from src.evaluation import checklist,review
    with LOCK,connection() as db,review.LOCK:
        stat,commit,manifest,history=checklist.context()
        checklist.validate(topic,payload,stat)
        db.execute("""INSERT INTO ai_reviews
            (topic,decision,reviewer,at,modified,prior,updated,notes,evidence,git_revision,
             manifest_sha256,candidate_history_sha256) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
              (topic,payload['decision'],payload['reviewer'].strip(),now(),int(payload['modified']),
               payload['prior'].strip(),payload['updated'].strip(),payload['notes'].strip(),
               payload['evidence'].strip(),commit,manifest,history['audit' if topic=='AI03' else 'all']))
        return dict(db.execute('SELECT * FROM ai_reviews WHERE seq=last_insert_rowid()').fetchone())

def save_decision(run_id,case_id,reviewer,conclusion):
    if not reviewer.strip() or not conclusion.strip():raise ValueError('复核人和结论都需要填写')
    if any(x.lstrip().startswith(('=','-','+','@')) for x in (reviewer,conclusion)):raise ValueError('请用文字开头')
    with LOCK,connection() as db:
        db.execute('INSERT INTO badcase_reviews(run_id,case_id,reviewer,conclusion,at) VALUES(?,?,?,?,?)',
                   (run_id,case_id,reviewer.strip(),conclusion.strip(),now()))
        rows=[dict(x) for x in db.execute('SELECT * FROM badcase_reviews ORDER BY seq')]
        write_csv(HOME/'badcases/human_conclusions.csv',rows)
    return rows[-1]

def decisions(run_id,case_id):
    with connection() as db:
        return [dict(x) for x in db.execute('SELECT * FROM badcase_reviews WHERE run_id=? AND case_id=? ORDER BY seq',
                                              (run_id,case_id))]

def update(task_id,**fields):
    allowed={'done','failed','requested','status','finished_at','error'}
    if not set(fields)<=allowed:raise ValueError('unknown task field')
    with connection() as db:
        db.execute('UPDATE tasks SET '+','.join(f'{k}=?' for k in fields)+' WHERE task_id=?',(*fields.values(),task_id))

def enqueue(req,items,upload=None):
    ds=req['dataset_id']
    task_id=rid(ds)
    with connection() as db:
        db.execute("""INSERT INTO tasks(task_id,dataset_id,scope,status,requested,created_at,request,kind,model_version)
                      VALUES(?,?,?,'queued',?,?,?,'interactive',?)""",
           (task_id,ds,req['scope'],len(items),now(),json.dumps(req,ensure_ascii=False),req['model_version']))
    def worker():
        update(task_id,status='running')
        def monitor(done,total,failed):update(task_id,done=done,requested=total,failed=failed)
        try:
            meta=execute(ds,scope=req['scope'],case_ids=req.get('case_ids'),custom=req['parameters'],
                         run_id=task_id,progress=monitor,upload=upload,variant=req['variant'])
            err=None
            if meta['failed']:
                with (run_path(task_id)/'failures.jsonl').open(encoding='utf-8') as f:
                    err=json.loads(f.readline())['detail']
            update(task_id,status=meta['status'],done=meta['succeeded']+meta['failed'],failed=meta['failed'],
                   finished_at=meta['ended_at'],error=err)
            audit('task.'+meta['status'],ds,task_id,err or '')
        except Exception as ex:
            err=str(ex).replace(str(HOME),'<project>')[:320]
            update(task_id,status='failed',failed=len(items),done=len(items),finished_at=now(),error=err)
            audit('task.failed',ds,task_id,err)
    POOL.submit(worker)
    return {'task_id':task_id,'status':'queued','requested':len(items)}
