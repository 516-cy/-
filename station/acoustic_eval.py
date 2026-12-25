"""Compare discriminative CNN and a normal-only linear autoencoder under device holdout."""
from src.common import *
from src.audio.features import logmel
from src.audio.wav import read_first
from src.evaluation.metrics import audio
from station.sound import score
import numpy as np
dest=HOME/'validation'

def embeddings(x):
    mel=logmel(x).astype(float)
    return np.r_[mel.mean(1),mel.std(1),np.diff(mel,axis=1).std(1)]
def load(split,normal=False):
    result=[]
    for r in lines(HOME/f'datasets/D04_MIMII_Pump/splits/{split}.jsonl'):
        if normal and r['label']!='normal':continue
        p=raw_path(r)
        assert sha(p)==r['sha256'] and r['split']==split
        x=read_first(p)
        result.append((r,embeddings(x),None if normal else score(x)['score']))
    return result
def fit(rows):
    x=np.stack([r[1] for r in rows])
    mu=x.mean(0)
    sd=np.maximum(x.std(0),.001)
    _,_,vt=np.linalg.svd((x-mu)/sd,full_matrices=False)
    return mu,sd,vt[:16]
def error(x,params):
    mu,sd,w=params
    z=(x-mu)/sd
    return float(np.mean((z-(z@w.T)@w)**2))
def predict(rows,params,method,threshold):
    records=[]
    for r,x,cnn in rows:
        s=cnn if method=='cnn' else error(x,params)
        gt={k:r[k] for k in ('unit','condition','label')}
        records.append(dict(case_id=r['sample_id'],sha256=r['sha256'],ground_truth=gt,
            prediction=dict(score=s,threshold=threshold,label='abnormal' if s>=threshold else 'normal')))
    return records
def pick(rows,params,method):
    preds=predict(rows,params,method,0)
    y=np.array([r['ground_truth']['label']=='abnormal' for r in preds])
    s=np.array([r['prediction']['score'] for r in preds])
    curve=[]
    for t in np.unique(np.r_[0,s]):
        recall=float((s[y]>=t).mean())
        fpr=float((s[~y]>=t).mean())
        curve.append(dict(threshold=float(t),recall=recall,fpr=fpr,balanced=(1+recall-fpr)/2))
    write_csv(dest/f'{method}-thresholds.csv',curve)
    return max((r for r in curve if r['recall']>=.9),key=lambda r:(r['balanced'],r['recall'],r['threshold']))
if __name__=='__main__':
    train=load('train',True)
    val=load('val')
    params=fit(train)
    np.savez(MODELS/'normal-ae.npz',mean=params[0],std=params[1],basis=params[2])
    selection={k:pick(val,params,k) for k in ('cnn','linear_ae')}
    dump(dest/'acoustic-selection.json',selection)
    test=load('test')
    groups=[sorted({r[0]['unit'] for r in batch}) for batch in [train,val,test]]
    assert groups==[['id_00','id_02'],['id_04'],['id_06']]
    results={}
    for key,t in [('cnn',.5),('cnn_val',selection['cnn']['threshold']),('linear_ae',selection['linear_ae']['threshold'])]:
        rows=predict(test,params,'cnn' if key.startswith('cnn') else key,t)
        write_lines(dest/(key+'-audio.jsonl'),rows)
        results[key]=audio(rows)
        print(key,t,[(k,results[key][k]) for k in ('auroc','recall','f1','fp','fn')],flush=True)
    dump(dest/'acoustic-full.json',dict(groups=groups,counts=[len(train),len(val),len(test)],selection=selection,results=results,commit=revision(),time=now()))
