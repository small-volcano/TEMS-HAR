from pathlib import Path
import re,hashlib
import numpy as np
from scipy.io import loadmat
RAW=None
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def usc():
    p=RAW; rows=[]; hashes={}; fallback=[];excluded=[]
    for sid in range(1,15):
        files=sorted((p/f'Subject{sid}').glob('a*t*.mat'))
        assert len(files)==60
        for rid,f in enumerate(files):
            d=loadmat(f); x=np.asarray(d['sensor_readings'],dtype=np.float32)
            hashes[str(f)]=sha(f)
            label=int(re.fullmatch(r'a(\d+)t(\d+)\.mat',f.name).group(1))-1
            assert int(d['subject'].ravel()[0])==sid
            if 'activity_number' in d:
                numeric=int(d['activity_number'].ravel()[0])
                if numeric!=label+1:
                    excluded.append({'file':str(f),'reason':'Filename activity and MAT numeric activity disagree','filename_activity':label+1,'metadata_activity':numeric,'metadata_name':str(d['activity'].ravel()[0])})
                    continue
            else:
                reference=loadmat(f.parent/f'a{label+1}t1.mat',variable_names=['activity_number','activity'])
                assert int(reference['activity_number'].ravel()[0])==label+1
                assert np.array_equal(reference['activity'],d['activity'])
                fallback.append({'file':str(f),'missing_field':'activity_number','validated_using':'Filename activity ID and activity string matched to trial1 metadata'})
            assert x.ndim==2 and x.shape[1]==6 and np.isfinite(x).all()
            for start in range(0,len(x)-256+1,128):rows.append((x[start:start+256],label,sid,rid,start,start+255))
    return rows, {'fallbacks':fallback,'excluded':excluded}
