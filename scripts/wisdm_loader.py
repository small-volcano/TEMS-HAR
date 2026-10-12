"""Reproduce immutable WISDM windows, then change only the sample stride."""
from pathlib import Path
import json,hashlib,numpy as np
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parent
RAW=None
LABELS={'Walking':0,'Jogging':1,'Sitting':2,'Standing':3,'Upstairs':4,'Downstairs':5}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,j):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists(),str(p)
 p.write_text(json.dumps(j,indent=2))
def supports(prov,indices):
 counts={}
 for a,b in [('train','test'),('train','val'),('val','test')]:
  total=0
  for seg in np.unique(prov['segment']):
   aa=np.array(indices[a]);bb=np.array(indices[b]);aa=aa[prov['segment'][aa]==seg];bb=bb[prov['segment'][bb]==seg]
   if not len(aa) or not len(bb):continue
   aa=aa[np.argsort(prov['start'][aa])];prefix=np.maximum.accumulate(prov['end'][aa]);pos=np.searchsorted(prov['start'][aa],prov['end'][bb],side='right')-1;valid=pos>=0
   total+=int(np.sum(prefix[pos[valid]]>=prov['start'][bb[valid]]))
  counts[f'{b}_windows_overlapping_{a}']={'count':total,'denominator':len(indices[b]),'fraction':total/len(indices[b])}
 return counts
def segments():
 out=[];buf=[];prev=None;invalid=0;breaks=0
 for lineno,line in enumerate(RAW.read_text(errors='ignore').splitlines()):
  try:
   f=line.strip().rstrip(';').split(',');s=int(f[0]);a=LABELS[f[1]];t=int(f[2]);v=np.array([float(f[3]),float(f[4]),float(f[5])],np.float32)
   assert t>0 and np.isfinite(v).all()
  except (ValueError,KeyError,IndexError,AssertionError):invalid+=1;continue
  r=(s,a,t,v,lineno)
  if prev and r[:2]==prev[:2] and t<=prev[2]:invalid+=1;continue
  if prev and (r[:2]!=prev[:2] or t-prev[2]>1000000000):out.append(buf);buf=[];breaks+=1
  buf.append(r);prev=r
 if buf:out.append(buf)
 assert invalid==55085 and breaks==438,(invalid,breaks)
 return out,invalid,breaks
def windows(gs,stride):
 xx=[];yy=[];p={k:[] for k in ['subject','record','segment','start','end','start_ns','end_ns','source_line_start','source_line_end']}
 for seg,g in enumerate(gs):
  if len(g)<200:continue
  v=np.stack([r[3] for r in g]);s,a=g[0][:2]
  for i in range(0,len(g)-199,stride):
   xx.append(v[i:i+200]);yy.append(a)
   vals=[s,s,seg,i,i+199,g[i][2],g[i+199][2],g[i][4],g[i+199][4]]
   for k,value in zip(p,vals):p[k].append(value)
 return np.stack(xx),np.array(yy,np.int64),{k:np.array(v,np.int64) for k,v in p.items()}
def keys(x,y,p):
 return [(int(p['subject'][i]),int(p['start_ns'][i]),int(p['end_ns'][i]),int(y[i]),hashlib.sha256(x[i].tobytes()).hexdigest()) for i in range(len(y))]
