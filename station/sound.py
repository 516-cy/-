from src.audio.wav import pcm
from src.audio.features import logmel,normalize
from src.inference import model
from src.common import HOME,lines,dump,write_lines
from src.evaluation.metrics import audio
import numpy as np

def prepare(raw):
    sr,w=pcm(raw)
    x=w[:160000,0].astype(np.float32)/32768
    return np.pad(x,(0,160000-len(x))),min(10,len(x)/sr)

def panel(x):
    windows=np.lib.stride_tricks.sliding_window_view(x,1024)[::320]
    power=20*np.log10(np.maximum(abs(np.fft.rfft(windows*np.hanning(1024))).T,1e-6))
    mel=logmel(x)
    dct=np.cos(np.arange(13)[:,None]*(np.arange(64)+.5)*np.pi/64)
    return dict(STFT=power[::8,::3].round(2).tolist(),Mel=mel[:,::3].round(2).tolist(),
        MFCC=(dct@mel[:,::3]/np.sqrt(32)).round(2).tolist(),
        waveform=np.abs(x.reshape(400,-1)).max(1).tolist())

def score(x,ds='D04'):
    net=model(ds,'pilot')
    z=normalize(logmel(x),net.stats)
    logit=float(net.run(z[None,None]).item())
    s=float(1/(1+np.exp(-np.clip(logit,-60,60))))
    from src.common import read
    threshold=read(HOME/'configs/audio_review.json')['threshold']
    return dict(screen_threshold=threshold,screen_flag=s>=threshold,
                review_band=threshold<=s<.5 or not np.any(x),label='abnormal' if s>=.5 else 'normal',score=s,threshold=.5,
                confidence=max(s,1-s),confidence_type='未校准的预测类别概率',model_version=net.meta['model_version'])

if __name__=='__main__':
    rng=np.random.default_rng(20261225)
    summary={}
    for ds in ('D04','D05'):
        rows=lines(HOME/'validation'/f'{ds}-pilot'/'predictions.jsonl')
        for snr in ([None,20,0] if ds=='D04' else [None]):
            batch=[]
            for r in rows:
                x,_=prepare((HOME/r['input_path']).read_bytes())
                if snr is not None:
                    n=rng.standard_normal(len(x))
                    x=x+n*np.linalg.norm(x)/np.linalg.norm(n)*10**(-snr/20)
                batch.append(dict(case_id=r['case_id'],ground_truth=r['ground_truth'],prediction=score(x,ds),
                    data_source='synthetic' if snr!=None else 'public',added_snr_db=snr))
            name=f'{ds}-{snr}'
            write_lines(HOME/'validation'/f'{name}.jsonl',batch)
            summary[name]=audio(batch)
    dump(HOME/'validation/sound.json',summary)
