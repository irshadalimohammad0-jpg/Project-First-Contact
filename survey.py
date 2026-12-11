"""Bounded-memory single-scan narrowband search. Scores are not calibrated p-values."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import h5py
from engine import scores

def search(path, max_drift=1., threshold=10., chunk=8192):
    try:
        import hdf5plugin
    except ImportError: pass
    with h5py.File(path,'r') as h:
        d=h['data']; a=d.attrs; nt,ni,nf=d.shape
        if ni!=1 or nt<16: raise ValueError('Expected at least 16 time samples and one IF')
        f0,df,dt=float(a['fch1'])*1e6,float(a['foff'])*1e6,float(a['tsamp'])
        if not np.isfinite([f0,df,dt,max_drift,threshold]).all() or df==0 or dt<=0 or max_drift<0: raise ValueError('Invalid settings')
        duration=(nt-1)*dt; m=int(max_drift*duration/abs(df)); shifts=np.arange(-m,m+1)
        if m>256 or nt*(chunk+2*m+32)>5_000_000: raise ValueError('Search exceeds configured memory bounds')
        hits=[]; skipped=0; halo=m+16
        for start in range(0,nf,chunk):
            stop=min(nf,start+chunk); lo=max(0,start-halo); hi=min(nf,stop+halo)
            x=np.asarray(d[:,0,lo:hi],float)
            if not np.isfinite(x).all() or min(x.shape)<16: skipped+=1; continue
            s=scores(x,shifts); sub=s[:,start-lo:stop-lo]; inds=np.argwhere(sub>=threshold)
            if len(inds):
                vals=sub[inds[:,0],inds[:,1]]; order=np.argsort(vals)[-100:][::-1]
                for k in order:
                    j,b=inds[k]; idx=int(start+b); hits.append(dict(channel=idx,frequency_hz=f0+idx*df,drift_hz_s=float(shifts[j]*df/duration),score=float(vals[k]),status='unverified_single_scan'))
        hits.sort(key=lambda x:x['score'],reverse=True); distinct=[]
        for v in hits:
            if not any(abs(v['channel']-q['channel'])<=2 and abs(v['drift_hz_s']-q['drift_hz_s'])<=2*abs(df)/duration for q in distinct): distinct.append(v)
            if len(distinct)==50: break
        return dict(source=str(a.get('source_name','unknown')),shape=list(d.shape),max_drift=max_drift,threshold=threshold,skipped_chunks=skipped,candidates=distinct,classification='No origin inference; control observations required')

def main():
    p=argparse.ArgumentParser();p.add_argument('file');p.add_argument('--max-drift',type=float,default=1);p.add_argument('--threshold',type=float,default=10);p.add_argument('--output',default='survey_report.json');a=p.parse_args(); r=search(a.file,a.max_drift,a.threshold); sha=hashlib.sha256()
    with open(a.file,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): sha.update(block)
    r['sha256']=sha.hexdigest();Path(a.output).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
