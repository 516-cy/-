from src.common import HOME,GOLD,ROOT,lines,read,dump,write_lines,sha,now
from src.vision.features import rgb,imagenet
from src.inference import model,defaults,base
from src.audio.features import logmel,normalize
from src.audio.wav import read_first
from src.evaluation.metrics import binary
from functools import lru_cache
import numpy as np

cfg=read(ROOT/'configs/fusion.json')
bank={r['case_id']:r for r in lines(GOLD/'manifest.jsonl')} if (GOLD/'manifest.jsonl').is_file() else {}
weights=HOME/'models/pair.npz'

def route(v,a,m):
    why=[]
    if not all([v,a,m]):
        oversize=bool(m and m['label']=='NG')
        return dict(label='NG' if oversize else 'REVIEW',reasons=['缺少模态']+(['关键直径超差'] if oversize else []),confidence=0,conflict=False,weighted_risk=None,config=cfg)
    conflict=(v['label']=='NG')!=(a['label']=='abnormal')
    confidence=min(v['confidence'],a['confidence'])
    if conflict:why.append('外观与泵声判定冲突')
    if confidence<cfg['low']:why.append('单模态置信度低')
    if m['label']=='REVIEW':why.append('量测不可靠')
    if m['label']=='NG':why.append('关键直径超差，隔离复测')
    if m['label']=='NG':
        label='NG'
    elif confidence<cfg['low'] or m['label']=='REVIEW':
        label='REVIEW'
    elif v['label']=='NG':
        label='NG'
    elif conflict:
        label='REVIEW'
    else:
        label='OK'
    w=cfg['visual_weight']
    return dict(label=label,reasons=why,conflict=conflict,confidence=confidence,
        weighted_risk=w*v['score']+(1-w)*a['score'],config=cfg)

@lru_cache(None)
def encoder(ds):
    import onnx,onnxruntime as ort
    net=onnx.load(base(ds,cfg['variant'])/'infer.onnx')
    node=next(n for n in net.graph.node if n.op_type=='Gemm')
    net.graph.output.append(onnx.helper.make_tensor_value_info(node.input[0],onnx.TensorProto.FLOAT,[None,None]))
    if ds=='D03':
        spatial=next(n for n in net.graph.node if n.op_type=='GlobalAveragePool')
        net.graph.output.append(onnx.helper.make_tensor_value_info(spatial.input[0],onnx.TensorProto.FLOAT,[1,512,None,None]))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    return ort.InferenceSession(net.SerializeToString(),opt,providers=['CPUExecutionProvider'])

def feature(key):
    row=bank[key]
    path=HOME/row['input_path']
    ds=row['dataset_id']
    if ds=='D03':x=imagenet([rgb(path,defaults(ds,'pilot')['size'])])
    else:x=normalize(logmel(read_first(path)),model(ds,'pilot').stats)[None,None]
    f=encoder(ds).run(None,{'input':np.ascontiguousarray(x,np.float32)})[1].flatten().astype(float)
    return f/max(np.linalg.norm(f),1e-9)

@lru_cache(None)
def classifier():
    import onnx
    net=onnx.load(base('D03','pilot')/'infer.onnx')
    return onnx.numpy_helper.to_array(next(t for t in net.graph.initializer if t.name=='fc.weight'))[1]

def attention(path):
    x=imagenet([rgb(path,defaults('D03','pilot')['size'])])
    fmap=encoder('D03').run(None,{'input':np.ascontiguousarray(x,np.float32)})[2][0]
    raw=np.einsum('c,chw->hw',classifier(),fmap)
    norm=(raw-raw.min())/max(float(np.ptp(raw)),1e-8)
    y,x=np.unravel_index(norm.argmax(),norm.shape)
    return dict(cam=norm.round(3).tolist(),focus=f'第{y+1}行第{x+1}列（5×5 网格）')

def predict(v,a):
    with np.load(weights) as w:
        s=float(np.clip(np.r_[feature(v),feature(a),1]@w['joint'],0,1))
    return dict(risk=s,version=sha(weights)[:12],label='NG' if s>=cfg['threshold'] else 'OK',scope='synthetic')

def train():
    rng=np.random.default_rng(cfg['seed'])
    def groups(ds,pos):
        return [rng.permutation(sorted(k for k,r in bank.items() if r['dataset_id']==ds and
                (r['ground_truth']['label']==pos)==b)).tolist() for b in (False,True)]
    vis=groups('D03','NG')
    aud=groups('D04','abnormal')
    pairs=[]
    for i in range(30):
        for v in range(2):
            for a in range(2):
                pairs.append(dict(inspection_id=f'SIM-{i:02}{v}{a}',pairing_type='synthetic',
                    visual=vis[v].pop(),audio=aud[a].pop(),label='NG' if v or a else 'OK',
                    split='train' if i<20 else 'test'))
    dest=HOME/'validation'
    write_lines(dest/'synthetic_pairs.jsonl',pairs)
    (dest/'real_pairs.jsonl').touch(exist_ok=True)
    V,A=[np.stack([feature(p[k]) for p in pairs]) for k in ('visual','audio')]
    y=np.array([p['label']=='NG' for p in pairs],float)
    out={}
    fitted={}
    for key,x in [('visual',V),('audio',A),('joint',np.c_[V,A])]:
        x=np.c_[x,np.ones(len(x))]
        z=x[:80]
        fitted[key]=z.T@np.linalg.solve(z@z.T+cfg['ridge']*np.eye(len(z)),y[:80])
        scores=x[80:]@fitted[key]
        rows=[dict(ground_truth=p,prediction=dict(score=float(s),label='NG' if s>=cfg['threshold'] else 'OK')) for p,s in zip(pairs[80:],scores)]
        out[key]=binary(rows,'NG')
        write_lines(dest/f'fusion-{key}.jsonl',rows)
    np.savez(weights,**fitted)
    dump(dest/'fusion.json',dict(results=out,dimensions=[V.shape[1],A.shape[1]],config=cfg,sha256=sha(weights),time=now()))
if __name__=='__main__':train()

