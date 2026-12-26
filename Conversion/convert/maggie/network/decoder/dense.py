import random

import torch
from torch import nn
from torch.nn import functional as F


from .resnet import BasicBlock
from ..module import SpectralNorm, conv1x1, InstanceMatteDecoder
from ..module.mask_attention import FFNLayer
from ...utils.utils import resizeAnyShape

class ResShortCut_InstMattSpconv_Dec(nn.Module):
    def __init__(self, block, layers, 
                 norm_layer=None, large_kernel=False, late_downsample=False, 
                 atten_stride=1, atten_dim=128, atten_block=2, atten_head=1, final_channel=32,  max_inst=10, use_id_pe=True, 
                 warmup_mask_atten_iter=4000, warmup_detail_iter=3000, use_query_temp=False, use_detail_temp=False, detail_mask_dropout=0.2, **kwargs):
        super(ResShortCut_InstMattSpconv_Dec, self).__init__()
        
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.large_kernel = large_kernel
        self.kernel_size = 5 if self.large_kernel else 3
        self.use_query_temp = use_query_temp
        self.use_detail_temp = use_detail_temp
        self.max_inst = max_inst

        self.inplanes = 512 if layers[0] > 0 else 256
        self.late_downsample = late_downsample
        self.midplanes = 64 if late_downsample else 32
        self.warmup_mask_atten_iter = warmup_mask_atten_iter
        self.warmup_detail_iter = warmup_detail_iter

        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)

        # Instance-Spec features
        self.inst_spec_layer = FFNLayer(final_channel, final_channel, 0.1)

        self.upsample = nn.UpsamplingNearest2d(scale_factor=2)
        self.tanh = nn.Tanh()
        self.layer1 = self._make_layer(block, 256, layers[0], stride=2)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)

        ## 1/8 scale
        self.refine_OS8 = InstanceMatteDecoder(
            input_dim=128,
            atten_stride=atten_stride,
            attention_dim=atten_dim,
            n_block=atten_block,
            n_head=atten_head,
            output_dim=final_channel,
            max_inst=max_inst,
            return_feat=True,
            use_temp_pe=False,
            use_id_pe=use_id_pe
        )
        
    def _make_layer(self, block, planes, blocks, stride=1):
        if blocks == 0:
            return nn.Sequential(nn.Identity())
        norm_layer = self._norm_layer
        upsample = None
        if stride != 1:
            upsample = nn.Sequential(
                nn.UpsamplingNearest2d(scale_factor=2),
                SpectralNorm(conv1x1(self.inplanes, planes * block.expansion)),
                norm_layer(planes * block.expansion),
            )
        elif self.inplanes != planes * block.expansion:
            upsample = nn.Sequential(
                SpectralNorm(conv1x1(self.inplanes, planes * block.expansion)),
                norm_layer(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, upsample, norm_layer)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, norm_layer=norm_layer))

        return nn.Sequential(*layers)
    
    
