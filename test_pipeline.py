import tempfile,json
from pathlib import Path
import numpy as np,h5py
from pipeline import run
r=np.random.default_rng(12345)
with tempfile.TemporaryDirectory() as tmp:
    paths=[Path(tmp)/s for s in ('on.h5','off.h5')]
    for i,p in enumerate(paths):
        a=r.normal(size=(32,1,512))
        a[np.arange(32),0,200+np.rint(np.arange(32)*7/31).astype(int)]+=10
        if i==0: a[np.arange(32),0,350-np.rint(np.arange(32)*7/31).astype(int)]+=10
        with h5py.File(p,'w') as h:
            d=h.create_dataset('data',data=a)
            d.attrs.update(fch1=1420.,foff=2.8e-6,tsamp=18.,source_name='SYNTHETIC')
    report=run(*paths,model='ai_model.joblib')
    c=report['on']['candidates']
    assert any(abs(x['channel']-200)<=1 and x['status']=='possible_shared_interference' for x in c)
    assert any(abs(x['channel']-350)<=1 and x['status']=='unverified_review' and x['ai_score'] is not None for x in c)
    Path('integration_report.json').write_text(json.dumps(report,indent=2))
    print('Synthetic shared-interference and target-only integration checks passed')
