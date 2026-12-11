import tempfile,json
from pathlib import Path
import numpy as np,h5py
from survey import search
r=np.random.default_rng(9521); results=[]
with tempfile.TemporaryDirectory() as tmp:
 for df in [-2.8,2.8]:
  for shift in [-7,7]:
   for f in [511,512,1000]:
    x=r.normal(size=(32,1,2048)); x[np.arange(32),0,f+np.rint(np.arange(32)*shift/31).astype(int)]+=8
    p=Path(tmp)/'test.h5'
    with h5py.File(p,'w') as h:
     d=h.create_dataset('data',data=x);d.attrs.update(fch1=8419.,foff=df/1e6,tsamp=18.,source_name='SYNTHETIC')
    a=search(p,chunk=512); ok=any(abs(c['channel']-f)<=1 and abs(c['drift_hz_s']-shift*df/558)<=abs(df)/558 for c in a['candidates']);results.append(bool(ok))
report={'synthetic_trials':len(results),'recovered':sum(results),'real_data_trials':0}; print(report);Path('validation.json').write_text(json.dumps(report,indent=2));assert all(results)
