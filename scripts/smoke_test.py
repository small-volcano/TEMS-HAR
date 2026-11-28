"""Exercise all model shapes and gradients on synthetic data."""
from pathlib import Path
import json,sys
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
 assert count_parameters(full)-count_parameters(base)==8137
 for key,value in base.state_dict().items():assert torch.equal(value,full.state_dict()[key]),key
 x=torch.randn(2,*recipe['shape'])
 for model in [base,full]:
  y=model(x);assert y.shape==(2,recipe['classes']) and torch.isfinite(y).all()
  y.sum().backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
 full.eval();perm=torch.randperm(recipe['shape'][1]);assert torch.allclose(full(x),full(x[:,:,perm]),atol=1e-5)
 report['model_checks'].append({'dataset':dataset,'shape':recipe['shape'],'TEMS_added_parameters':8137,'same_seed_common_initialization':True,'finite_forward_backward':True,'axis_permutation_invariance':True})
print(json.dumps(report, indent=2))
