"""Supervised candidate ranking, not alien-origin classification.
Input: aligned ON/OFF power windows (N,2,32,64).
Only load locally trained, trusted checkpoints.
"""
import argparse,json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib

def features(a):
    a=np.asarray(a,dtype=float)
    if a.shape!=(2,32,64) or not np.isfinite(a).all():
        raise ValueError("Expected finite aligned ON/OFF windows (2,32,64)")
    z=a-np.median(a,axis=2,keepdims=True)
    z/=np.maximum(1e-9,1.4826*np.median(abs(z),axis=(1,2),keepdims=True))
    t=np.linspace(0,1,32); rows=np.arange(32)[:,None]; f=np.arange(13,51)
    tracks=np.array([f[None,:]+np.rint(d*t+q*4*t*(1-t)).astype(int)[:,None] for d in range(-6,7,2) for q in (-4,0,4)])
    tracks=np.clip(tracks,0,63)
    v=z[0,rows,tracks]; j,k=np.unravel_index(v.mean(axis=1).argmax(),(len(tracks),len(f)))
    p=tracks[j,:,k]; on=z[0,np.arange(32),p]
    off=np.array([z[1,np.arange(32),np.clip(p+s,0,63)].mean() for s in range(-8,9)])
    return [on.mean(),np.median(on),on.std(),np.mean(on>1),off.max(),on.mean()-off.max(),off[8],np.max(z[1].mean(axis=0)),np.mean(z[0]>4),np.mean(z[1]>4),abs(p[-1]-p[0]),np.std(np.diff(p))]

def simulate(r,kind,heavy=False):
    a=r.standard_t(5,size=(2,32,64))*.8 if heavy else r.normal(size=(2,32,64))
    t=np.linspace(0,1,32); f=int(r.integers(14,50)); d=r.uniform(-6,6); q=r.uniform(-4,4)
    p=f+np.rint(d*t+q*4*t*(1-t)).astype(int); amp=r.uniform(.65,3.5)
    if kind=='noise': return a
    if kind=='stationary': p[:]=f
    a[0,np.arange(32),p]+=amp*(r.random(32)<.25 if kind=='burst' else 1)
    if kind in ('shared','stationary','offset_rfi'):
        delta=int(r.integers(3,9)) if kind=='offset_rfi' else int(r.integers(-1,2))
        a[1,np.arange(32),np.clip(p+delta,0,63)]+=amp*r.uniform(.7,1.3)
    return a

KINDS=['target','noise','shared','stationary','burst','offset_rfi']
def dataset(seed,n,kinds,heavy=False):
    r=np.random.default_rng(seed); labels=np.repeat(kinds,n)
    return np.array([features(simulate(r,k,heavy)) for k in labels]),labels

def train():
    X,l=dataset(810,200,KINDS)
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=2,random_state=810).fit(X,l=='target')
    C,c=dataset(811,100,KINDS)
    cutoff=float(np.quantile(m.predict_proba(C[c!='target'])[:,1],.99,method='higher'))
    report={'training':len(l),'calibration':len(c),'threshold':cutoff,'evaluation':{},'real_observations':0}
    for name,seed,heavy in [('standard',812,False),('heavy_tail',813,True)]:
        T,y=dataset(seed,100,KINDS+['mimic'],heavy)
        p=m.predict_proba(T)[:,1]
        report['evaluation'][name]={k:{'n':int(sum(y==k)),'retained':int(sum((y==k)&(p>cutoff)))} for k in np.unique(y)}
    joblib.dump({'model':m,'threshold':cutoff},'ai_model.joblib')
    with open('ai_validation.json','w') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

def infer(path,model):
    x=np.load(path,allow_pickle=False)
    if x.ndim!=4 or x.shape[1:]!=(2,32,64) or not 0<len(x)<=10000: raise ValueError('Expected 1 to 10000 windows')
    m=joblib.load(model)
    p=m['model'].predict_proba(np.array([features(a) for a in x]))[:,1]
    print(json.dumps([{'window':i,'ranking_score':float(s),'status':'review' if s>m['threshold'] else 'not_retained','origin':'unknown'} for i,s in enumerate(p)],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input'); p.add_argument('--model',default='ai_model.joblib'); a=p.parse_args()
    infer(a.input,a.model) if a.input else train()
