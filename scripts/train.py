"""Fixed-recipe CNN/TEMS training; validation-only checkpoint selection."""
from pathlib import Path
import argparse,json,math,random,sys,time,hashlib
import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.strength_models import make_model,count_parameters
def score(y,p,k):return {'ACC':100*accuracy_score(y,p),'Macro_F1':100*f1_score(y,p,labels=list(range(k)),average='macro',zero_division=0)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['WISDM','UCI_HAR','USC_HAD','PAMAP2'],required=True);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--model',choices=['cnn','tems'],required=True);ap.add_argument('--seed',type=int,choices=[42,43,44],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');ap.add_argument('--mode',choices=['fit','evaluate'],default='fit');a=ap.parse_args()
 cfg=json.loads((ROOT/'configs/final.json').read_text());recipe=cfg['datasets'][a.dataset];fold=json.loads((a.data/'fold.json').read_text());assert fold['dataset']==a.dataset and fold['shape']==recipe['shape']
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4)
 device=torch.device(a.device);variant='axis_base' if a.model=='cnn' else 'axis_full';model=make_model(variant,recipe['shape'][1],recipe['classes'],a.seed).to(device)
 xx=np.load(a.data/'x.npy',mmap_mode='r');yy=np.load(a.data/'y.npy',mmap_mode='r');k=recipe['classes'];lr,wd,ls=recipe[a.model]
 if a.mode=='fit':
  if a.out.exists():raise FileExistsError(a.out)
  a.out.mkdir(parents=True);idx=fold['indices']['train'];xt=np.asarray(xx[idx],np.float32);mean=xt.mean((0,1),keepdims=True);std=xt.std((0,1),keepdims=True);std=np.where(std<1e-6,1.,std);np.savez(a.out/'normalization.npz',mean=mean,std=std)
 else:
  norm=np.load(a.out/'normalization.npz');mean,std=norm['mean'],norm['std']
 def loader(split,shuffle=False):
  ids=fold['indices'][split];x=(np.asarray(xx[ids],np.float32)-mean)/std;y=np.asarray(yy[ids],np.int64)
  return DataLoader(TensorDataset(torch.from_numpy(np.ascontiguousarray(x)),torch.from_numpy(y)),batch_size=cfg['batch_size'],shuffle=shuffle)
 def predict(dl):
  model.eval();ys=[];ps=[]
  with torch.no_grad():
   for x,y in dl:ys.append(y.numpy());ps.append(model(x.to(device)).argmax(1).cpu().numpy())
  return np.concatenate(ys),np.concatenate(ps)
 if a.mode=='fit':
  tr=loader('train',True);va=loader('val');torch.manual_seed(a.seed+10000);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd);best=-1;history=[]
  for epoch in range(1,recipe['epochs']+1):
   rate=lr*epoch/5 if epoch<=5 else 1e-5+(lr-1e-5)*(1+math.cos(math.pi*(epoch-5)/(recipe['epochs']-5)))/2
   for group in opt.param_groups:group['lr']=rate
   model.train();loss_total=0;n=0
   for x,y in tr:
    x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(model(x),y,label_smoothing=ls);assert torch.isfinite(loss);loss.backward();opt.step();loss_total+=float(loss.detach())*len(y);n+=len(y)
   y,p=predict(va);metrics=score(y,p,k);row={'epoch':epoch,'lr':rate,'train_loss':loss_total/n,'validation':metrics};history.append(row)
   if metrics['Macro_F1']>best:best=metrics['Macro_F1'];selected=epoch;torch.save(model.state_dict(),a.out/'best.pt')
   (a.out/'history.json').write_text(json.dumps(history,indent=2));print(json.dumps(row),flush=True)
  (a.out/'selection.json').write_text(json.dumps({'epoch':selected,'validation_macro_f1':best,'checkpoint_sha256':hashlib.sha256((a.out/'best.pt').read_bytes()).hexdigest()},indent=2));(a.out/'run.json').write_text(json.dumps({'dataset':a.dataset,'model':a.model,'seed':a.seed,'recipe':recipe,'parameters':count_parameters(model),'torch':torch.__version__},indent=2))
 else:
  if (a.out/'result.json').exists():raise FileExistsError(a.out/'result.json')
  sel=json.loads((a.out/'selection.json').read_text());assert hashlib.sha256((a.out/'best.pt').read_bytes()).hexdigest()==sel['checkpoint_sha256'];model.load_state_dict(torch.load(a.out/'best.pt',map_location=device,weights_only=True));y,p=predict(loader('test'));np.savez_compressed(a.out/'predictions.npz',true=y,pred=p,row_id=fold['indices']['test']);result={**score(y,p,k),'confusion_matrix':confusion_matrix(y,p,labels=list(range(k))).tolist(),'test_windows':len(y)};(a.out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
