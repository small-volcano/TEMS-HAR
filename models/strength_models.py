"""Explicit distinction between sensor-channel Conv1d and sensor-axis Conv2d."""
import copy,torch
from torch import nn
from .frozen_models import MSTE
VARIANTS=('k3_base','k3_full','axis_base','axis_full')
class KernelHAR(nn.Module):
 def __init__(self,in_channels,classes,layout):
  super().__init__();self.layout=layout
  conv=nn.Conv1d if layout=='sensor_channels' else nn.Conv2d
  bn=nn.BatchNorm1d if layout=='sensor_channels' else nn.BatchNorm2d
  kernel=3 if layout=='sensor_channels' else (3,1);padding=1 if layout=='sensor_channels' else (1,0)
  incoming=in_channels if layout=='sensor_channels' else 1
  self.features=nn.Sequential(conv(incoming,64,kernel,padding=padding),bn(64),nn.ReLU(),conv(64,128,kernel,padding=padding),bn(128),nn.ReLU(),conv(128,128,kernel,padding=padding),bn(128),nn.ReLU())
  self.head=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(128,classes))
  self.mste=nn.Identity()
 def forward(self,x):
  if self.layout=='sensor_channels':
   z=self.features(x.transpose(1,2));return self.head(self.mste(z))
  # B,T,S -> B,1,T,S. Width-one kernels preserve each sensor's time stream.
  z=self.features(x.unsqueeze(1));b,f,t,s=z.shape
  # One shared MSTE, separately applied to each sensor, never mixing sensor width.
  z=z.permute(0,3,1,2).reshape(b*s,f,t);z=self.mste(z)
  z=z.reshape(b,s,f,t).mean(1)
  return self.head(z)
def make_model(variant,in_channels,classes,seed):
 if variant not in VARIANTS:raise ValueError(variant)
 layout='sensor_channels' if variant.startswith('k3_') else 'sensor_axis'
 torch.manual_seed(seed);common=KernelHAR(in_channels,classes,layout)
 if variant.endswith('_base'):return common
 model=copy.deepcopy(common);torch.manual_seed(seed+1000);model.mste=MSTE(128)
 return model
def count_parameters(m):return sum(p.numel() for p in m.parameters() if p.requires_grad)
