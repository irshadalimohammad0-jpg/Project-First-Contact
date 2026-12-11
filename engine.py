"""Narrowband track scoring extracted from the local research engine."""
import numpy as np

def scores(a, shifts):
    a=np.asarray(a,float)
    if a.ndim!=2 or min(a.shape)<16 or not np.isfinite(a).all():
        raise ValueError('Invalid spectrum')
    nt,nf=a.shape
    baseline=np.median(a,axis=0)
    z=a-baseline
    channel_scale=1.4826*np.median(np.abs(z),axis=0)
    floor=max(float(np.median(channel_scale))*0.25,1e-12)
    z=z/np.maximum(channel_scale,floor)
    z-=np.median(z,axis=1,keepdims=True)
    scale=1.4826*np.median(np.abs(z-np.median(z)))
    z=z/max(scale,1e-12)
    t=np.arange(nt); f=np.arange(nf)
    result=np.full((len(shifts),nf),-np.inf)
    for j,s in enumerate(shifts):
        offsets=np.rint(t*s/(nt-1)).astype(int)
        lo=max(0,-offsets.min()); hi=min(nf,nf-offsets.max())
        if hi>lo:
            result[j,lo:hi]=z[t[:,None],f[None,lo:hi]+offsets[:,None]].mean(axis=0)*np.sqrt(nt)
    return result
