"""Local industrial QC workbench. Run with python -m src.api.launch."""
from __future__ import annotations
from pathlib import Path
import io,json,uuid,os,logging
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal
from fastapi import FastAPI,UploadFile,File,Form,HTTPException,Request,Query
from fastapi.responses import FileResponse,JSONResponse,Response
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image,UnidentifiedImageError
from src.common import (ROOT,HOME,REGISTRY,GOLD,RUNS,RUNTIME,MODELS,ddir,safe_child,
    real_path,read,lines,sha,now,revision,hash_obj)
from src.api import state,media
from src.api.schemas import Job,Review,Comment,ChecklistVote
from src.evaluation import review
from src.evaluation.runner import baseline,run_path,inputs,recompute,read_record
from src.evaluation.report import KEYS,TITLES
from src.evaluation.golden import SCENARIOS,CANDIDATE_VERSION
from src.inference import card,params,defaults,LIMITS,folder,base
from src.audio.wav import read_first,preview

@asynccontextmanager
async def lifespan(app):
    state.setup()
    yield

app=FastAPI(title='工业质检工作台',version='1.0.0',lifespan=lifespan,docs_url=None,redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver','[::1]'])
WEB=ROOT/'web'
MAX_BYTES=16*1024*1024
app.mount('/assets',StaticFiles(directory=WEB,check_dir=False),name='assets')

@app.middleware('http')
async def local_write_guard(req: Request,call_next):
    if req.method not in {'GET','HEAD','OPTIONS'}:
        origin=req.headers.get('origin')
        if origin and origin.rstrip('/')!=str(req.base_url).rstrip('/'):
            return JSONResponse(status_code=403,content={'detail':'仅允许本地同源操作'})
        if req.headers.get('content-length','').isdigit() and int(req.headers['content-length'])>MAX_BYTES+128*1024:
            return JSONResponse(status_code=413,content={'detail':'文件超过 16 MiB'})
    res=await call_next(req)
    res.headers['X-Content-Type-Options']='nosniff'
    res.headers['X-Frame-Options']='DENY'
    if req.url.path.startswith('/api/'):res.headers['Cache-Control']='no-store'
    return res

@app.exception_handler(RequestValidationError)
async def schema_error(req,exc):
    fields=[{'field':'.'.join(map(str,e['loc'])),'reason':e['msg']} for e in exc.errors()]
    state.audit('request.invalid',note=str(fields))
    return JSONResponse(status_code=422,content={'detail':'请求参数不完整或格式错误','fields':fields})

@app.exception_handler(ValueError)
async def value_error(req,exc):
    msg=str(exc).replace(str(HOME),'<project>')[:280]
    state.audit('request.rejected',note=msg)
    return JSONResponse(status_code=422,content={'detail':msg})

@app.exception_handler(KeyError)
@app.exception_handler(FileNotFoundError)
async def missing(req,exc):
    return JSONResponse(status_code=404,content={'detail':'未找到相应的实验、样本或资源'})

@app.get('/')
def home():
    return FileResponse(WEB/'index.html',headers={'Cache-Control':'no-cache'})

@app.get('/favicon.ico',include_in_schema=False)
def favicon():
    return FileResponse(WEB/'mark.svg',media_type='image/svg+xml')

@app.get('/api/health')
def health():
    return dict(service='industrial-qc-mvp',status='ok',time=now(),version='1.0.0',
        git=revision(),portable=(HOME/'PORTABLE').is_file())

def valid_ds(ds):
    if ds not in REGISTRY:raise KeyError(ds)
    return ds

def metadata(run_id):
    obj=read(run_path(run_id)/'run.json')
    if obj['run_id']!=run_id:raise ValueError('实验元数据编号不一致')
    return obj

def dataset(ds):
    valid_ds(ds)
    stats=read(ddir(ds)/'splits/quality.json')
    options={}
    variants=['baseline','control','pilot']
    for variant in variants:
        if not (folder(ds,variant)/'model.json').exists():continue
        m=card(ds,variant)
        options[variant]={**m,'defaults':defaults(ds,variant),'limits':LIMITS[ds]}
    inventory=ddir(ds)/'inventory_full/quality.json'
    return {**REGISTRY[ds],**stats,'models':options,'inventory':read(inventory) if inventory.is_file() else None}

@app.get('/api/datasets')
def datasets():
    return [dataset(k) for k in REGISTRY]

@app.get('/api/datasets/{ds}')
def dataset_detail(ds:str):
    return dataset(ds)

@app.get('/api/datasets/{ds}/files/{name}')
def data_file(ds:str,name:str):
    valid_ds(ds)
    if name in ('full_quality.json','full_inventory.csv','full_manifest.jsonl'):
        p=ddir(ds)/'inventory_full'/name[5:]
    else:
        if name not in ('quality.json','issues.csv','inventory.csv','manifest.jsonl','test.jsonl'):raise KeyError(name)
        p=ddir(ds)/'splits'/name
    if not p.is_file():raise KeyError(name)
    return FileResponse(p,filename=ds+'_'+name)

@app.get('/api/overview')
def overview():
    r=review.summary()
    r.pop('last')
    records=baseline()
    controls=read(HOME/'experiments/controls.json') if (HOME/'experiments/controls.json').is_file() else {}
    pilots=read(HOME/'experiments/pilot.json') if (HOME/'experiments/pilot.json').is_file() else {}
    if (HOME/'PORTABLE').is_file():
        pilots.pop('extended',None)
        pilots.pop('test',None)
        records.pop('test',None)
        controls.pop('test',None)
    ext=HOME/'experiments/extended.json'
    if not (HOME/'PORTABLE').is_file() and ext.is_file():
        registered=read(ext)
        records['extended']={'D04':registered['baseline']}
        controls['extended']={'D04':registered['control']}
    recent=state.recent(100)
    shown={v['task_id'] for v in recent}
    for registry in [records,controls,pilots]:
        for group in registry.values():
            for key in group.values():
                if key in shown or not (run_path(key)/'run.json').is_file():continue
                try:r0=state.task(key)
                except KeyError:
                    m=metadata(key)
                    r0=dict(task_id=key,dataset_id=m['dataset_id'],scope=m['scope'],status=m['status'],
                        done=m['succeeded']+m['failed'],requested=m['requested'],failed=m['failed'],
                        created_at=m['started_at'],finished_at=m['ended_at'],error=m.get('error'),
                        kind=m['kind'],model_version=m['model_version'])
                r0.pop('request',None);recent.append(r0);shown.add(key)
    return dict(datasets=datasets(),review=r,scenarios=SCENARIOS,
        golden=read(GOLD/'versions'/f'{CANDIDATE_VERSION}.json'),baseline=records,controls=controls,pilots=pilots,
        portable=(HOME/'PORTABLE').exists(),keys=KEYS,titles=TITLES,
        runs=recent,version='1.0.0')

@app.get('/api/cases')
def cases(dataset_id:str,scope:Literal['candidate','formal','test','extended']='candidate'):
    items,version=inputs(valid_ds(dataset_id),scope)
    return dict(version=version,total=len(items),items=[dict(case_id=c['case_id'],dataset_id=c['dataset_id'],
        name=Path(c['original_path']).name,scenario=c['scenario'],scenario_name=c['scenario_name'],label=c['ground_truth']['label'],
        category=c['ground_truth'].get('category'),condition=c['ground_truth'].get('condition'),
        unit=c['ground_truth'].get('unit'),difficulty=c['difficulty'],audit_sample=c.get('audit_sample',False)) for c in items])

@lru_cache(maxsize=12)
def case_lookup(ds,scope,version):
    return {c['case_id']:c for c in inputs(ds,scope)[0]}

def lookup(ds,case_id,scope):
    valid_ds(ds)
    if scope not in ('candidate','test','formal','extended'):raise ValueError('无效测试集')
    key=read(ddir(ds)/'splits/quality.json')['version'] if scope=='test' else CANDIDATE_VERSION
    if scope=='extended':key=read(ddir(ds)/'inventory_full/quality.json')['version']
    return case_lookup(ds,scope,key)[case_id]

@app.get('/api/cases/{ds}/{case_id}')
def case(ds:str,case_id:str,scope:str='candidate'):
    return lookup(ds,case_id,scope)

def input_media(row,layer,root=None):
    ds=row['dataset_id']
    p=real_path(row['input_path'])
    if layer=='original':
        if row.get('scenario')=='UPLOAD' and ds in ('D04','D05'):
            return FileResponse(p,media_type='audio/wav')
        return FileResponse(p)
    if layer=='thumb' and ds in ('D01','D02','D03'):
        with Image.open(p) as im:
            im=im.convert('RGB')
            im.thumbnail((520,520),Image.Resampling.LANCZOS)
            return Response(media.png(im),media_type='image/png')
    if layer=='annotation' and row.get('annotation_path'):
        return FileResponse(real_path(row['annotation_path']),media_type='text/plain')
    if layer=='audio' and ds in ('D04','D05'):
        return Response(preview(p),media_type='audio/wav')
    if layer=='waveform' and ds in ('D04','D05'):
        return {'points':media.signal(root,row)[1]}
    allowed={'D02':{'mask','heat','overlay','errors'},'D04':{'mel'},'D05':{'mel'}}
    if layer in allowed.get(ds,set()) and (root is not None or layer in ['mask','mel']):
        return Response(media.view_layer(root,row,layer),media_type='image/png')
    raise KeyError(layer)

@app.get('/api/cases/{ds}/{case_id}/media/{layer}')
def case_media(ds:str,case_id:str,layer:str,scope:str='candidate'):
    return input_media(lookup(ds,case_id,scope),layer)

def ensure_model(ds,variant,version,custom):
    try: m=card(ds,variant)
    except (ValueError,FileNotFoundError,KeyError):m={}
    if m.get('model_version')!=version:
        state.audit('model.missing',ds,note='requested '+version[:120])
        raise HTTPException(404,'未登记该模型版本，请刷新模型列表')
    return params(ds,custom,variant)

@app.post('/api/tasks',status_code=202)
def create(req:Job):
    ensure_model(req.dataset_id,req.variant,req.model_version,req.parameters)
    batch,_=inputs(req.dataset_id,req.scope,req.case_ids)
    return state.enqueue(req.model_dump(),batch)

@app.post('/api/upload',status_code=202)
async def upload(dataset_id:str=Form(...),model_version:str=Form(...),file:UploadFile=File(...),
                 variant:str=Form('baseline'),category:str=Form(''),parameters:str=Form('{}')):
    ds=valid_ds(dataset_id)
    try:
        custom=json.loads(parameters)
        if not isinstance(custom,dict):raise ValueError()
    except (json.JSONDecodeError,ValueError):raise ValueError('参数需要是 JSON 对象')
    ensure_model(ds,variant,model_version,custom)
    if ds=='D02' and category not in read(base(ds,variant)/'calibration.json'):raise ValueError('请选择 MVTec 品类')
    payload=await file.read(MAX_BYTES+1)
    if not payload or len(payload)>MAX_BYTES:raise ValueError('上传内容为空或超过 16 MiB')
    is_audio=ds in ('D04','D05')
    if is_audio:
        from src.audio.wav import pcm
        sr,w=pcm(payload)
        if len(w)!=sr*10:raise ValueError('水泵音频要求 10 秒、16 kHz、16 bit PCM WAV')
        suffix='.wav'
    else:
        try:
            with Image.open(io.BytesIO(payload)) as im:
                if im.format not in ('JPEG','PNG','BMP') or im.width*im.height>30_000_000 or min(im.size)<8:
                    raise ValueError('请上传 JPEG、PNG 或 BMP 图片，尺寸不超过 3000 万像素')
                im.load()
                suffix={'PNG':'.png','JPEG':'.jpg','BMP':'.bmp'}[im.format]
        except (OSError,Image.DecompressionBombError) as ex:raise ValueError('图片解码失败') from ex
    key=f'{ds}_UPLOAD_{uuid.uuid4().hex[:16]}'
    p=RUNTIME/'uploads'/(key+suffix)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(payload)
    rel=p.relative_to(HOME).as_posix()
    row=dict(dataset_id=ds,dataset_version='upload@'+sha(p)[:10],sample_id=key,case_id=key,
        task_type=REGISTRY[ds]['task'],input_path=rel,original_path=rel,original_filename=Path(file.filename or 'untitled').name,
        sha256=sha(p),split='upload',scenario='UPLOAD',scenario_name='现场上传',ground_truth=None,expected_output=None,
        difficulty=None,category=category or None,review_status='unlabeled')
    req=dict(dataset_id=ds,scope='upload',variant=variant,model_version=model_version,parameters=custom)
    return state.enqueue(req,[row],row)

@app.get('/api/tasks')
def tasks(limit:int=Query(100,ge=1,le=500)):
    return state.recent(limit)

@app.get('/api/tasks/{task_id}')
def task_status(task_id:str):
    return state.task(task_id)

@app.get('/api/runs/{run_id}')
def run(run_id:str):
    m=metadata(run_id)
    dest=run_path(run_id)
    idx=read(dest/'index.json') if (dest/'index.json').exists() else {}
    return dict(meta=m,rows=[{'case_id':k,**v} for k,v in idx.items()],
                failures=lines(dest/'failures.jsonl') if (dest/'failures.jsonl').exists() else [])

@app.get('/api/runs/{run_id}/cases/{case_id}')
def detail(run_id:str,case_id:str):
    dest=run_path(run_id)
    row=read_record(dest,case_id)
    f=safe_child(dest/'badcases',case_id+'.json')
    b=read(f) if f.is_file() else None
    return dict(record=row,badcase=b,review_history=state.decisions(run_id,case_id),
        model=read(dest/'model.json'),experiment=metadata(run_id))

@app.get('/api/runs/{run_id}/cases/{case_id}/media/{layer}')
def render(run_id:str,case_id:str,layer:str):
    root=run_path(run_id)
    return input_media(read_record(root,case_id),layer,root)

@app.post('/api/runs/{run_id}/cases/{case_id}/review')
def review_badcase(run_id:str,case_id:str,req:Comment):
    if not detail(run_id,case_id)['badcase']:raise ValueError('此项未归为错误样本')
    return state.save_decision(run_id,case_id,req.reviewer,req.conclusion)

@app.get('/api/runs/{run_id}/files/{filename}')
def export_file(run_id:str,filename:str,inline:bool=False):
    allowed={'report.html','inputs.jsonl','predictions.jsonl','metrics.json','run.json','badcases.jsonl',
             'run.log','predictions.csv','failures.jsonl','model.json'}
    if filename not in allowed:raise KeyError(filename)
    p=run_path(run_id)/filename
    if not p.is_file():raise KeyError(filename)
    if filename=='run.log' and inline:return Response(p.read_text(encoding='utf-8'),media_type='text/plain')
    return FileResponse(p,filename=None if inline else run_id+'-'+filename)

@app.get('/api/runs/{run_id}/compare/{other}')
def paired_runs(run_id:str,other:str):
    from src.evaluation.compare import compare
    return compare(run_id,other)

@app.post('/api/runs/{run_id}/recompute')
def recalc(run_id:str):
    check=recompute(run_id)
    state.audit('recompute',run_id[:3],run_id,'pass' if check['ok'] else 'mismatch')
    return check

@app.get('/api/review')
def review_info():
    return review.summary()

@app.post('/api/review/case/{case_id}')
def mark_reviewed(case_id:str,req:Review):
    return review.decide(case_id,req.decision,req.reviewer,req.notes,req.acknowledged)

@app.post('/api/review/publish')
def publish():
    return review.publish()

@app.get('/api/review/checklist')
def list_checks():
    return state.checklist_view()

@app.post('/api/review/checklist/{topic}',status_code=201)
def save_check(topic:str,payload:ChecklistVote):
    return state.record_check(topic,payload.model_dump())

@app.get('/api/review/archive.zip')
def review_archive():
    from src.evaluation.review_pack import make_pack
    with state.LOCK,state.connection() as db:
        opinions=[dict(r) for r in db.execute('SELECT * FROM badcase_reviews ORDER BY seq')]
        data=make_pack(opinions,state.checklist_log(db))
    return Response(content=data,media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="review-evidence.zip"'})

@app.get('/api/review/files/{name}')
def review_file(name:str):
    locations={'manifest.jsonl':'manifest.jsonl','human_review.csv':'review/human_review.csv',
        'label_changes.csv':'review/label_changes.csv','v1.0.jsonl':'versions/v1.0.jsonl'}
    p=GOLD/locations[name]
    if not p.is_file():raise KeyError(name)
    return FileResponse(p,filename=name)

@app.get('/api/diagnostics')
def diagnostics():
    with state.connection() as db:
        records=[dict(x) for x in db.execute('SELECT * FROM audit ORDER BY seq DESC LIMIT 40')]
    return {'events':records,'database':'SQLite','time':now()}

from station.api import api as station_api
app.include_router(station_api)
