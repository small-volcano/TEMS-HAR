"""Portable raw-data preparation for the four paper datasets."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
from sklearn.model_selection import train_test_split
from scipy.signal import butter,sosfiltfilt
from scipy.ndimage import median_filter
import wisdm_loader,usc_loader
ROOT=Path(__file__).resolve().parents[1]
def pamap(raw):
 acts=(1,2,3,4,5,6,7,12,13,16,17,24);cols=list(range(4,16))+list(range(21,33))+list(range(38,50));rows=[]
 for sid in [101,103,104,106,107,108,109,102,105]:
  z=np.loadtxt(raw/f'subject{sid}.dat');lab=z[:,1].astype(int);t=z[:,0]
  edges=np.r_[0,np.flatnonzero((lab[1:]!=lab[:-1])|(np.diff(t)<=0)|(np.diff(t)>.1))+1,len(z)]
  for rid,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
   if lab[a] not in acts:continue
   seg=z[a:b,cols].copy()
   for c in range(36):
    good=np.isfinite(seg[:,c]);pos=np.arange(len(seg));seg[:,c]=np.interp(pos,pos[good],seg[good,c]) if good.any() else 0
   seg=seg[::3].astype(np.float32)
   for s in range(0,len(seg)-170,85):rows.append((seg[s:s+171],acts.index(lab[a]),sid,rid,a+s*3,a+(s+170)*3))
 return rows,{}
def hapt(raw):
 labels=np.loadtxt(raw/'labels.txt',dtype=np.int64);cache={};rows=[]
 low=butter(3,20,fs=50,output='sos');grav=butter(3,.3,fs=50,output='sos')
 for exp,sid in sorted(set(map(tuple,labels[:,:2]))):
  acc=np.loadtxt(raw/f'acc_exp{exp:02d}_user{sid:02d}.txt');gyro=np.loadtxt(raw/f'gyro_exp{exp:02d}_user{sid:02d}.txt')
  total=sosfiltfilt(low,median_filter(acc,size=(3,1),mode='nearest'),axis=0)
  angular=sosfiltfilt(low,median_filter(gyro,size=(3,1),mode='nearest'),axis=0)
  gravity=sosfiltfilt(grav,total,axis=0);cache[exp]=np.ascontiguousarray(np.concatenate([total-gravity,angular,total],axis=1),dtype=np.float32)
 for seg,(exp,sid,label,start,end) in enumerate(labels):
  if label>6:continue
  start=int(start)-1;end=int(end)-1
  for s in range(start,end-126,32):rows.append((cache[exp][s:s+128],int(label)-1,int(sid),int(exp),s,s+127))
 return rows,{'source':'HAPT UCI ID341 continuous signals; six basic activities; full-record offline filtering'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['WISDM','UCI_HAR','USC_HAD','PAMAP2'],required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 if a.dataset=='WISDM':
  wisdm_loader.RAW=a.raw;gs,invalid,breaks=wisdm_loader.segments();x,y,prov=wisdm_loader.windows(gs,200);meta={'invalid_rows':invalid,'segment_breaks':breaks}
 else:
  if a.dataset=='USC_HAD':usc_loader.RAW=a.raw;rows,meta=usc_loader.usc()
  elif a.dataset=='PAMAP2':rows,meta=pamap(a.raw)
  else:rows,meta=hapt(a.raw)
  x=np.stack([r[0] for r in rows]);y=np.array([r[1] for r in rows],np.int64);prov={k:np.array([r[i] for r in rows]) for i,k in enumerate(['subject','record','start','end'],2)}
 seen={};keep=[]
 for i,w in enumerate(x):
  key=hashlib.sha256(w.tobytes()).hexdigest()
  if key in seen:
   if y[seen[key]]!=y[i]:raise ValueError('Conflicting duplicate labels')
  else:seen[key]=i;keep.append(i)
 x=x[keep];y=y[keep];prov={k:v[keep] for k,v in prov.items()}
 tr,rest=train_test_split(np.arange(len(y)),test_size=.30,random_state=20261003,stratify=y);va,te=train_test_split(rest,test_size=.50,random_state=20261003,stratify=y[rest])
 a.out.mkdir(parents=True);np.save(a.out/'x.npy',x);np.save(a.out/'y.npy',y);np.savez_compressed(a.out/'provenance.npz',**prov)
 fold={'dataset':a.dataset,'shape':list(x.shape[1:]),'classes':int(y.max()+1),'indices':{'train':tr.tolist(),'val':va.tolist(),'test':te.tolist()}}
 (a.out/'fold.json').write_text(json.dumps(fold,indent=2));meta.update({'shape':list(x.shape),'split_counts':{k:len(v) for k,v in fold['indices'].items()},'x_sha256':hashlib.sha256((a.out/'x.npy').read_bytes()).hexdigest(),'y_sha256':hashlib.sha256((a.out/'y.npy').read_bytes()).hexdigest()});(a.out/'audit.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
