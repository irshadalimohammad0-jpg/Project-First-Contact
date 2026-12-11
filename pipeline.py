"""Research triage only. Inputs are aligned same-instrument ON/OFF observations.
No candidate is classified as extraterrestrial. AI is optional and synthetic-trained."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import h5py
from survey import search
from ai_ranker import features
import joblib

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def run(on,off,model=None,max_drift=1.,threshold=10.):
    import hdf5plugin
    a=search(on,max_drift,threshold)
    b=search(off,max_drift,threshold)
    if digest(on)==digest(off): raise ValueError('Identical observation inputs')
    m=joblib.load(model) if model else None
    with h5py.File(on,'r') as x,h5py.File(off,'r') as y:
        u,v=x['data'],y['data']
        for k in ['fch1','foff','tsamp']:
            if not np.isclose(float(u.attrs[k]),float(v.attrs[k]),rtol=0,atol=1e-10): raise ValueError('Incompatible grids')
        if u.shape!=v.shape: raise ValueError('Incompatible dimensions')
        nt,_,nf=u.shape
        df=abs(float(u.attrs['foff']))*1e6
        dt=float(u.attrs['tsamp'])
        for c in a['candidates']:
            f=c['frequency_hz']; d=c['drift_hz_s']
            # Without verified time metadata no safe drift propagation across scans.
            c['control_matches']=[q for q in b['candidates'] if abs(q['frequency_hz']-f)<=max(3*df,abs(d)*nt*dt*2) and abs(q['drift_hz_s']-d)<=3*df/((nt-1)*dt)]
            c['status']='possible_shared_interference' if c['control_matches'] else 'unverified_review'
            c['ai_score']=None
            i=c['channel']
            if m and nt==32 and 32<=i<=nf-32:
                w=np.stack([u[:,0,i-32:i+32],v[:,0,i-32:i+32]])
                c['ai_score']=float(m['model'].predict_proba([features(w)])[0,1])
                c['ai_above_threshold']=c['ai_score']>m['threshold']
    return {'on_sha256':digest(on),'off_sha256':digest(off),'on':a,'off':b,'model_sha256':digest(model) if model else None,'limitations':['Control matching heuristic only; capped hit lists and unverified timestamps','AI only for 32-time-sample windows; no real-data calibration','Independent observations, physical verification and wider-band RFI analysis required'],'confirmed_extraterrestrial':0}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('on');p.add_argument('off');p.add_argument('--model');p.add_argument('--output',default='pipeline_report.json');a=p.parse_args()
    Path(a.output).write_text(json.dumps(run(a.on,a.off,a.model),indent=2))
