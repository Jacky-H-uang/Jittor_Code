import os
import models
from typing import Dict, List
from collections import OrderedDict

import jittor as jt
from jittor import nn
from jittor.models import resnet
from jittor.models import densenet
from jittor import nn


# 在DDP的模式下去除 'module.' 前缀
def clean_state_dict(state_dict):
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k[:7] == 'module.':
            k = k[7:]  # remove `module.`
        new_state_dict[k] = v
    return new_state_dict


def get_model_path(modelname):
    """
        Config your pretrained model path here!
    """
    # raise NotImplementedError("Please config your pretrained modelpath!")
    pretrained_dir = '/config/to/your/pretrained/model/dir/if/needed'
    PTDICT = {
        'CvT_w24': 'CvT-w24-384x384-IN-22k.pth',
        'swin_L_384_22k': 'swin_large_patch4_window12_384_22k.pth',
        'tresnetl': 'tresnet_l_448.pth',
        'tresnetxl': 'tresnet_xl_448.pth',
        'tresnetl_v2': 'tresnet_l_v2_miil_21k.pth',
    }
    return os.path.join(pretrained_dir, PTDICT[modelname]) 






class Backbone(nn.Module):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()

        if name in ['resnet18', 'resnet50', 'resnet34', 'resnet101']:
            if name == 'resnet18':
                self.backbone = resnet.resnet18(pretrained=pretrained)
            elif name == 'resnet34':
                self.backbone = resnet.resnet34(pretrained=pretrained)
            elif name == 'resnet50':
                self.backbone = resnet.resnet50(pretrained=pretrained)
            elif name == 'resnet101':
                self.backbone = resnet.resnet101(pretrained=pretrained)
                

        elif name == 'densenet121':
            self.backbone = densenet.densenet121(pretrained=pretrained)
            self.backbone.classifier = nn.Identity()
        else:
            raise NotImplementedError("Unknow name: %s" % name)
            
        NCDICT = {
            'resnet18': 512,
            'resnet34': 512,
            'resnet50': 2048,
            'resnet101': 2048,
            'densenet121': 1024,
        }
        self.num_channels = NCDICT[name]
        
    def execute(self, x):
        
        x = self.backbone.features(x)

        return x





def build_backbone(args):
    
    backbone = Backbone(args.backbone, args.pretrained)

    return backbone
