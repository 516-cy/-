import uuid,json,html
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field
from langgraph.graph import StateGraph,START,END
from src.common import lines,HOME,RUNTIME,sha,now,dump,read,save_text,hash_obj
from src.inference import model,defaults
from station.fusion import bank,route,predict,attention
from station.knowledge import prompts,search,describe
from station.measure import fixture
from station.sound import prepare,score

archive=RUNTIME/'station'
class Task(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    product_id:str=Field(pattern=r'^[a-zA-Z0-9_-]{1,40}$')
    batch_id:str=Field(pattern=r'^[a-zA-Z0-9_-]{1,40}$')
    pairing_type:Literal['synthetic']
    visual:str=Field(max_length=150)
    audio:str|None=Field(default=None,max_length=150)
    pair_id:str|None=Field(default=None,pattern=r'^SIM-[0-9]{4}$')
    diameter:float|None=Field(default=None,gt=0,lt=100)
    measurement_id:str|None=Field(default=None,pattern='^[a-f0-9]{32}$')

class Finding(BaseModel):
    label:str
    score:float=Field(ge=0,le=1)
    confidence:float=Field(ge=0,le=1)
    model_version:str
    case_id:str
    sha256:str
    model_config=ConfigDict(extra='allow')

class Report(BaseModel):
    version:Literal['03.2']='03.2'
    release_allowed:Literal[False]=False
    review_reasons:list[str]
    inspection_id:str
    timestamp:str
    product_info:Task
    inspection_summary:str
    quality_level:Literal['REVIEW','NG','OK']
    visual_findings:Finding
    audio_findings:Finding|None
    measurement_findings:dict|None
    fusion_result:dict
    vlm:dict
    possible_causes:list[str]
    evidence_sources:list[dict]
    confidence_score:float=Field(ge=0,le=1)
    handling_suggestion:str
    review_required:bool
    reviews:list[dict]=[]

def source(key,ds):
    if key not in bank or bank[key]['dataset_id']!=ds:raise ValueError('模态或样本编号不匹配')
    row=bank[key]
    path=HOME/row['input_path']
    if sha(path)!=row['sha256']:raise ValueError('原件校验失败')
    return path,dict(case_id=key,sha256=row['sha256'],dataset_version=row['dataset_version'],path=row['input_path'])

def visual(s):
    path,meta=source(s['task']['visual'],'D03')
    net=model('D03','pilot')
    p,_=net.infer(path,defaults('D03','pilot'))
    return dict(p,**meta,**attention(path),model_version=net.meta['model_version'])

def measurement(s):
    t=s['task']
    if t['measurement_id']:
        if t['diameter'] is not None:raise ValueError('仅选一种尺寸来源')
        return read(archive/'gauges'/(t['measurement_id']+'.json'))
    return fixture(t['diameter']) if t['diameter'] else None

def audio(s):
    if not s['task']['audio']:return None
    path,meta=source(s['task']['audio'],'D04')
    x,length=prepare(path.read_bytes())
    return dict(score(x),**meta,segment_s=[0,length],channel=0,sample_rate=16000)

def fusion(s):
    v,a=s['visual'],s['audio']
    return dict(route(v,a,s['measurement']),feature=predict(v['case_id'],a['case_id']) if a else None)

def vlm(s):
    return describe(HOME/s['visual']['path'],s['visual']['label'])

def retrieval(s):
    keys=['R','V']+(['A'] if s['audio'] else [])+(['M'] if s['measurement'] else [])
    if s['fusion']['conflict']:keys.append('C')
    refs=[]
    for key in keys:
        matches=search(prompts['queries'][key],1)
        if matches and matches[0]['id']==key:refs.extend(matches)
    return refs

def report(s):
    f=s['fusion']
    m=s['measurement']
    why=list(f['reasons'])
    if s['audio'] and s['audio'].get('review_band'):why.append('泵声位于高召回筛查区，建议复测')
    if .6<=f['confidence']<.8:why.append('置信度处于人工核对区间')
    missing=len(s['retrieval'])<2+int(bool(s['audio']))+int(bool(m))+int(f['conflict'])
    if missing:why.append('知识证据不足')
    level='REVIEW' if missing and f['label']=='OK' else f['label']
    if not s['vlm']['consistent']:why.append('图文模型与分类器不一致')
    why.append('模拟配对，缺少同机采集证明与企业签发标准')
    causes=[]
    if s['audio'] and s['audio']['label']=='abnormal':causes.append('可能存在工况干扰，需对照同机复测 [A]')
    if s['visual']['label']=='NG':causes.append('外观分类异常，具体表面缺陷待核对 [V]')
    if m and m['label']=='NG':causes.append('尺寸超限，需排查装夹和标定偏差 [M]')
    return Report(inspection_id=s['id'],timestamp=s['time'],product_info=s['task'],
        inspection_summary='。'.join(why),quality_level=level,review_reasons=why,visual_findings=s['visual'],
        measurement_findings=m,audio_findings=s['audio'],fusion_result=f,vlm=s['vlm'],
        possible_causes=[c for c in causes if c[-2] in {d['id'] for d in s['retrieval']}],
        confidence_score=f['confidence'],evidence_sources=s['retrieval'],review_required=True,
        handling_suggestion={'NG':'隔离并核对缺陷证据，复测后提交质量工程师。','OK':'当前规则未检出异常，人工核验样本关联和企业标准。','REVIEW':'暂缓判定，复核冲突、缺失或低置信证据。'}[level]+'禁止自动放行。').model_dump()

def step(name,fn):
    def run(s):
        trace=archive/s['id']/(name+'.json')
        try:
            value=fn(s)
            dump(trace,dict(time=now(),inputs=s,output=value,error=None))
            return {**s,name:value}
        except Exception as e:
            dump(trace,dict(time=now(),inputs=s,error=str(e)))
            raise
    return run

def compile_graph():
    g=StateGraph(dict)
    prev=START
    functions={f.__name__:f for f in (visual,measurement,audio,fusion,vlm,retrieval,report)}
    for name in prompts['nodes']:
        g.add_node(name,step(name,functions[name]))
        g.add_edge(prev,name)
        prev=name
    g.add_edge(prev,END)
    return g.compile()
graph=compile_graph()

def associate(task):
    pairs=lines(HOME/'validation/synthetic_pairs.jsonl')
    row=next((r for r in pairs if r['visual']==task.visual),None)
    if not row or (task.audio is not None and task.audio!=row['audio']) or (task.pair_id and task.pair_id!=row['inspection_id']):
        raise ValueError('图像、声音或事件编号与登记清单不一致')
    return task.model_copy(update={'pair_id':row['inspection_id']})

def execute(task):
    task=associate(task)
    uid=uuid.uuid4().hex
    result=graph.invoke(dict(id=uid,time=now(),task=task.model_dump()))['report']
    dump(archive/uid/'result.json',result)
    return result

def render(r):
    esc=lambda x:html.escape(str(x))
    def block(k,v):
        return '<h2>'+esc(k)+'</h2><pre>'+esc(json.dumps(v,ensure_ascii=False,indent=2))+'</pre>'
    return '<!doctype html><meta charset=utf-8><title>质量报告</title><style>body{max-width:860px;margin:4% auto;color:#152e44;font:16px/1.65 Microsoft YaHei}h2{border-top:1px solid #acc;padding-top:15px;color:#087567}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f7fa;padding:16px}</style><h1>水泵检测报告 · '+esc(r['quality_level'])+' · 待人工复核</h1><p>模拟配对，禁止自动放行</p>'+esc(r['inspection_summary'])+''.join(block(k,r[v]) for k,v in zip(
    ['检测编号','时间','版本','产品与配对','外观','直径 / mm','声音','决策及特征融合','图文一致性','质量等级','最低类别置信度','待查因素','引用','处置建议','复核意见'],
    ['inspection_id','timestamp','version','product_info','visual_findings','measurement_findings','audio_findings','fusion_result','vlm','quality_level','confidence_score','possible_causes','evidence_sources','handling_suggestion','reviews']))
