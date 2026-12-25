from src.common import ROOT,MODELS,read,sha,dump
from functools import lru_cache
from tokenizers import Tokenizer
from PIL import Image,ImageOps
import onnxruntime as ort
import numpy as np
import re,math

prompts=read(ROOT/'configs/prompts.json')
source=ROOT/'configs/knowledge.md'
def parse(text):
    result=[]
    for section in text.split('## '):
        if not section.strip():continue
        head,body=section.strip().split('\n',1)
        key,ref,title=head.split(' | ')
        result.append(dict(id=key,source=ref,title=title,text=body,paragraph=len(result)+1))
    return result

docs=parse(source.read_text(encoding='utf-8-sig'))
@lru_cache(None)
def session(name):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    return ort.InferenceSession(str(MODELS/(name+'_quantized.onnx')),opt,providers=['CPUExecutionProvider'])

@lru_cache(None)
def tokenizer(name):
    return Tokenizer.from_file(str(MODELS/name/'tokenizer.json')).compile()

def unit(x):return x/max(float(np.linalg.norm(x)),1e-9)

@lru_cache(128)
def encode(text,kind='bge'):
    ids=np.array([tokenizer(kind).encode(text[:180]).ids],dtype=np.int64)
    inputs={'input_ids':ids}
    if kind=='bge':
        inputs.update(attention_mask=np.ones_like(ids),token_type_ids=np.zeros_like(ids))
        return unit(session('bge/model').run(None,inputs)[0][0,0])
    return unit(session('clip/text_model').run(None,inputs)[0][0])

def tokens(text):
    text=re.sub(r'[^a-z0-9一-龥]','',text.lower())
    return [text[i:i+2] for i in range(len(text)-1)]

def build():
    vec=np.stack([encode(d['title']+d['text']) for d in docs])
    np.save(MODELS/'index.npy',vec)
    dump(MODELS/'index.json',dict(version='1',source=sha(source),encoder=sha(MODELS/'bge/model_quantized.onnx'),index=sha(MODELS/'index.npy'),chunks=docs))

def search(q,k=3):
    meta=read(MODELS/'index.json')
    if meta['source']!=sha(source) or meta['index']!=sha(MODELS/'index.npy'):raise ValueError('请重建知识索引')
    corpus=[tokens(d['title']+d['text']) for d in docs]
    scores=np.zeros(len(docs))
    avg=np.mean(list(map(len,corpus)))
    for t in set(tokens(q)):
        f=np.array([a.count(t) for a in corpus])
        n=(f>0).sum()
        scores+=np.log(1+(len(docs)-n+.5)/(n+.5))*f*2.2/(f+1.2*(.25+.75*np.array(list(map(len,corpus)))/avg))
    if scores.max()==0:return []
    semantic=np.load(MODELS/'index.npy')@encode(q)
    rank=sum(1/(60+np.argsort(np.argsort(-s))+1) for s in (scores,semantic))
    return [dict(docs[i],bm25=float(scores[i]),cosine=float(semantic[i]),index=meta['index'][:12]) for i in np.argsort(-rank) if scores[i]>0][:k]

def describe(path,label):
    with Image.open(path) as im:
        x=np.asarray(ImageOps.fit(im.convert('RGB'),(224,224),Image.Resampling.BICUBIC))/255
    cfg=read(MODELS/'clip/preprocessor_config.json')
    x=((x-cfg['image_mean'])/cfg['image_std']).transpose(2,0,1)[None].astype('float32')
    f=unit(session('clip/vision_model').run(None,{'pixel_values':x})[0][0])
    sims=[float(f@encode(p,'clip')) for p in prompts['clip']]
    guess='NG' if sims[1]>sims[0] else 'OK'
    return dict(model='CLIP ViT-B/32 int8',similarity=sims,guess=guess,consistent=guess==label,
        description='图文相似度偏向'+('表面粗糙或受损' if guess=='NG' else '表面完整')+'，无法确认具体缺陷或位置。')

if __name__=='__main__':
    build()
    print([(q,[d['id'] for d in search(q)]) for q in prompts['queries'].values()])

