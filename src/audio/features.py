"""STFT + log Mel representation for fixed 10 s, 16 kHz pump clips."""
from functools import lru_cache
import numpy as np

@lru_cache(None)
def filters(size=1024,bands=64,sr=16000):
    mel_hi=2595*np.log10(1+sr/1400)
    hz=700*(10**(np.linspace(0,mel_hi,bands+2)/2595)-1)
    f=np.linspace(0,sr/2,size//2+1)[None]
    left,mid,right=(hz[:-2,None],hz[1:-1,None],hz[2:,None])
    bank=np.maximum(0,np.minimum((f-left)/(mid-left),(right-f)/(right-mid)))
    return (bank/bank.sum(axis=1,keepdims=True)).astype(np.float32)

def logmel(samples):
    x=np.asarray(samples,dtype=np.float32)
    if x.shape!=(160000,) or not np.isfinite(x).all():raise ValueError('无效的单声道波形')
    frames=np.lib.stride_tricks.sliding_window_view(x,1024)[::320]
    stft=np.fft.rfft(frames*np.hanning(1025)[:-1].astype(np.float32),axis=1)
    power=(stft.real**2+stft.imag**2).astype(np.float32)/1024
    return (10*np.log10(np.maximum(filters()@power.T,1e-12))).astype(np.float32)

def normalize(mel,stats):
    transform=stats.get('transform','base')
    if transform=='cmvn':return ((mel-mel.mean(-1,keepdims=True))/np.maximum(mel.std(-1,keepdims=True),1.0)).astype(np.float32)
    if transform=='center':return ((mel-mel.mean(-1,keepdims=True))/5.).astype(np.float32)
    if transform=='delta':return np.diff(mel,axis=-1,prepend=mel[...,0:1]).astype(np.float32)/5.
    if transform=='contrast':
        x=mel-mel.mean(-1,keepdims=True)
        return (x/np.maximum(x.std(axis=(-2,-1),keepdims=True),1.)).astype(np.float32)
    return ((mel-np.array(stats['mean'],np.float32)[:,None]) /
        np.maximum(np.asarray(stats['std'],np.float32)[:,None],1e-5)).astype(np.float32)

def describe(x,m):
    # Diagnostic evidence; no inference of causal noise or fault severity.
    frames=x.reshape(-1,1600)
    rms=np.sqrt(np.square(frames).mean(1))
    waveform=x.reshape(800,-1)
    return dict(waveform=np.stack((waveform.min(1),waveform.max(1)),axis=1).round(6).tolist(),
        sample_rate=16000,duration_s=10,channel_index=0,window=1024,hop=320,
        rms_dbfs=round(float(20*np.log10(np.sqrt(np.mean(x*x))+1e-10)),3),
        frame_rms_p10_dbfs=round(float(20*np.log10(np.quantile(rms,.1)+1e-10)),3),
        mel_mean_db=round(float(m.mean()),3),mel_std_db=round(float(m.std()),3))
