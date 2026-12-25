from fastapi import APIRouter,File,UploadFile,Form,Query
from fastapi.responses import HTMLResponse,FileResponse
from pydantic import BaseModel,Field
from typing import Literal,Annotated
from threading import Lock
from station.agent import Task,Report,execute,render,archive,source
from station.fusion import bank,attention
from station.contracts import Inspection,Calibration,Audio,Repeats
from station.pcb_eval import raw,blend
from station.knowledge import search
from station.measure import calibrate,inspect
from station.sound import prepare,panel,score
from src.inference import model,defaults
from src.common import HOME,ROOT,read,dump,now,lines,sha
from PIL import Image
import uuid,io,numpy as np
api=APIRouter(prefix='/station')
Key=Annotated[str,Field(pattern='^[a-f0-9]{32}$')]
lock=Lock()
@api.get('/')
def page():return FileResponse(ROOT/'web/station.html')
@api.get('/cases')
def cases():
    return dict(samples=[dict(key=k,ds=r['dataset_id'],truth=r['ground_truth']['label']) for k,r in bank.items()],
        pairs=lines(HOME/'validation/synthetic_pairs.jsonl')[80:] if (HOME/'validation/synthetic_pairs.jsonl').is_file() else [])
@api.get('/search')
def lookup(q:str=Query(min_length=2,max_length=120)):return search(q)
@api.get('/vision/{key}',response_model=Inspection)
def vision(key:str):
    ds=bank[key]['dataset_id']
    if ds not in ['D01','D02','D03']:raise ValueError('需要图像')
    path,meta=source(key,ds)
    variant='control' if ds=='D02' else 'baseline'
    net=model(ds,variant)
    version=net.meta['model_version']
    if ds=='D01':
        pred=blend(raw(path),**read(ROOT/'configs/pcb_frozen.json'))
        pred['defects']=[b for b in pred.pop('boxes') if b['confidence']>=pred['threshold']]
        version+=' / '+model(ds,'pilot').meta['model_version']+' / frozen-2'
    else:
        pred,art=net.infer(path,defaults(ds,variant),bank[key]['ground_truth'].get('category'))
        if ds=='D02':
            pred.update(heat=art['heat'].tolist(),anomaly_score=pred['score'])
    return dict(pred,**meta,sample_id=key,dataset_id=ds,model_version=version,
        task_type={'D01':'detection','D02':'anomaly','D03':'classification'}[ds],
        status='NG' if pred['label'] in ('NG','defect','anomaly') else 'OK')
@api.get('/sound/{key}',response_model=Audio)
def sound(key:str):
    ds=bank[key]['dataset_id']
    if ds not in ['D04','D05']:raise ValueError('需要音频')
    path,meta=source(key,ds)
    x,d=prepare(path.read_bytes())
    return dict(score(x,ds),**meta,segment_s=[0,d],features=panel(x))
@api.post('/sound',response_model=Audio)
async def upload(file:UploadFile):
    x,d=prepare(await file.read())
    return dict(score(x),segment_s=[0,d],features=panel(x),policy='首声道，取前10秒，短片补零')
def gray(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width*im.height>12000000:raise ValueError('单图上限1200万像素')
            return np.array(im.convert('L'))
    except OSError:raise ValueError('无法读取灰度图')
@api.post('/calibrate',response_model=Calibration)
def calibration(files:list[UploadFile],cols:int=Form(...),rows:int=Form(...),pitch:float=Form(...)):
    if not 6<=len(files)<=30:raise ValueError('请提交 6–30 张标定图')
    data=[f.file.read() for f in files]
    cal=calibrate([gray(b) for b in data],cols,rows,pitch)
    uid=uuid.uuid4().hex
    folder=archive/'calibration'/uid
    dump(folder/'params.json',dict(cal,cols=cols,rows=rows))
    for i,b in enumerate(data):(folder/str(i)).write_bytes(b)
    return dict(calibration_id=uid,**cal)
@api.post('/measure/{uid}',response_model=Inspection)
def measure(uid:Key,file:UploadFile,nominal:float=Form(...),tolerance:float=Form(...),truth:float|None=Form(None,gt=0,lt=100000)):
    cal=read(archive/'calibration'/uid/'params.json')
    raw=file.file.read()
    result=inspect(gray(raw),cal,nominal,tolerance,truth)
    mid=uuid.uuid4().hex
    folder=archive/'gauges'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(mid+'.bin')
    path.write_bytes(raw)
    result.update(measurement_id=mid,calibration_id=uid,sha256=sha(path))
    result.update(sample_id=mid,dataset_id='GAUGE',task_type='diameter',model_version='circle-2',
        status=result['label'],measurements=[dict(item='diameter',measured_mm=result['diameter_mm'],
        tolerance_min_mm=nominal-tolerance,tolerance_max_mm=nominal+tolerance,status=result['label'])])
    dump(path.with_suffix('.json'),result)
    return result
@api.post('/repeatability')
def repeats(req:Repeats):
    import re
    if len(set(req.ids))!=len(req.ids) or not all(re.fullmatch('[0-9a-f]{32}',i) for i in req.ids):
        raise ValueError('请提供不同的测量编号')
    rows=[read(archive/'gauges'/(i+'.json')) for i in req.ids]
    if len({r['sha256'] for r in rows})!=len(rows):raise ValueError('不能重复使用同一张照片')
    if any(len({r[k] for r in rows})!=1 for k in ['calibration_id','nominal_mm','tolerance_mm','truth_mm']):
        raise ValueError('需相同标定、真值与公差')
    if not rows[0]['truth_mm'] or any(r['label']=='REVIEW' for r in rows):
        raise ValueError('需要量具真值与有效测量')
    values=np.asarray([r['diameter_mm'] for r in rows])
    mae=float(np.mean(abs(values-rows[0]['truth_mm'])))
    sd=float(values.std(ddof=1))
    return dict(n=len(rows),ids=req.ids,mae_mm=mae,sample_sd_mm=sd,mean_mm=float(values.mean()),
        within_teaching_targets=mae<=.10 and sd<=.05,source='user_input',requires_manual_verification=True)
@api.post('/inspect',response_model=Report)
def run(task:Task):return execute(task)
@api.get('/history')
def history():
    return [dict(id=r['inspection_id'],time=r['timestamp'],product=r['product_info']['product_id'],reviews=len(r['reviews'])) for r in
        (read(p) for p in sorted(archive.glob('*/result.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:100])]
@api.get('/report/{uid}')
def result(uid:Key,fmt:Literal['html','json']='json'):
    r=Report.model_validate(read(archive/uid/'result.json')).model_dump()
    if fmt=='html':return HTMLResponse(render(r),headers={'Content-Disposition':f'attachment; filename=QC-{uid}.html'})
    return r
class Review(BaseModel):
    reviewer:str=Field(min_length=1,max_length=48)
    opinion:str=Field(min_length=2,max_length=800)
    action:Literal['复测','隔离','提交质量工程师']
@api.post('/review/{uid}')
def review(uid:Key,item:Review):
    if not item.reviewer.strip() or not item.opinion.strip():raise ValueError('需填写复核人及意见')
    with lock:
        path=archive/uid/'result.json'
        r=read(path)
        r['reviews'].append(dict(time=now(),**item.model_dump()))
        dump(path,r)
        return r

