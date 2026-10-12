"""Exercise all model shapes and the fit/evaluate CLI on synthetic data."""
from pathlib import Path
import json,subprocess,sys,tempfile
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.strength_models import make_model,count_parameters
torch.set_num_threads(4)
cfg=json.loads((ROOT/'configs/final.json').read_text())
report={'synthetic_only':True,'model_checks':[]}
for dataset,recipe in cfg['datasets'].items():
 base=make_model('axis_base',recipe['shape'][1],recipe['classes'],42)
 full=make_model('axis_full',recipe['shape'][1],recipe['classes'],42)
 assert count_parameters(full)-count_parameters(base)==8149
 for key,value in base.state_dict().items():assert torch.equal(value,full.state_dict()[key]),key
 x=torch.randn(2,*recipe['shape'])
 for model in [base,full]:
  y=model(x);assert y.shape==(2,recipe['classes']) and torch.isfinite(y).all()
  y.sum().backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
 full.eval();perm=torch.randperm(recipe['shape'][1]);assert torch.allclose(full(x),full(x[:,:,perm]),atol=1e-5)
 report['model_checks'].append({'dataset':dataset,'shape':recipe['shape'],'TEMS_added_parameters':8149,'same_seed_common_initialization':True,'finite_forward_backward':True,'axis_permutation_invariance':True})
with tempfile.TemporaryDirectory() as tmp:
 r=Path(tmp);data=r/'data';data.mkdir();rng=np.random.default_rng(42)
 np.save(data/'x.npy',rng.normal(size=(24,200,3)).astype(np.float32));np.save(data/'y.npy',np.tile(np.arange(6,dtype=np.int64),4))
 (data/'fold.json').write_text(json.dumps({'dataset':'WISDM','shape':[200,3],'classes':6,'indices':{'train':list(range(12)),'val':list(range(12,18)),'test':list(range(18,24))}}))
 # The actual fixed 200-epoch recipe is small enough for this synthetic CPU witness.
 for method in ['cnn','tems']:
  out=r/method;args=[sys.executable,str(ROOT/'scripts/train.py'),'--dataset','WISDM','--data',str(data),'--model',method,'--seed','42','--out',str(out),'--device','cpu']
  subprocess.run(args,check=True,stdout=subprocess.DEVNULL)
  assert not (out/'result.json').exists()
  subprocess.run(args+['--mode','evaluate'],check=True,stdout=subprocess.DEVNULL)
  result=json.loads((out/'result.json').read_text());assert result['test_windows']==6
 report['fit_evaluate_cli']={'cnn':True,'tems':True,'validation_only_selection':True,'synthetic_test_windows':6}
report['passed']=True
print(json.dumps(report,indent=2))
