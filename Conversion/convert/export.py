import torch,torch.nn as nn
from safetensors.torch import load_file
from maggie.network.encoder.resnet import res_shortcut_embed_29
from maggie.network.module import ASPP,ConvGRU
from maggie.network.decoder.dense import *
torch.set_num_threads(4)
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.encoder=res_shortcut_embed_29(num_embed=3,num_mask=10)
  self.aspp=ASPP(512,512)
  self.decoder=ResShortCut_InstMattSpconv_Dec(BasicBlock,[2,3,3,2],final_channel=64)
  self.decoder.os8_temp_module=ConvGRU(128,dilation=1,padding=1)
 def forward(self,input):
  x,mid=self.encoder(input)
  d=self.decoder
  x=d.layer1(self.aspp(x))+mid['shortcut'][4]
  x=d.layer2(x)+mid['shortcut'][3]
  def agg(feat):return d.os8_temp_module.propagate_features(feat,3,temp_method='bi')
  a=d.refine_OS8(x,input[:,3:].unsqueeze(0),use_mask_atten=False,aggregate_mem_fn=agg)[0]
  return torch.tanh(a[:,:1])*.5+.5
net=Net().eval()
state=load_file('../mag.safetensors')
print(list(state)[:3])
res=net.load_state_dict(state,strict=False)
print(res.missing_keys[:8])
assert not res.missing_keys
x=torch.randn(3,4,384,224);x[:,3]=0;x[:,3,100:300,50:150]=1
with torch.no_grad():
 print(net(x).shape)
 torch.onnx.export(net,x,'../models/maggie.onnx',opset_version=18,input_names=['frames'],output_names=['alpha'])
