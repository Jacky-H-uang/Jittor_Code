# --------------------------------------------------------
# LDRNet
# Written by Jie Huang
# --------------------------------------------------------


import jittor as jt
import math
import argparse

from jittor import nn

from .decoupling import build_transformer
from .backbone import build_backbone




class GroupWiseLinear(nn.Module):
    # could be changed to: 
    # output = torch.einsum('ijk,zjk->ij', x, self.W)
    # or output = torch.einsum('ijk,jk->ij', x, self.W[0])
    def __init__(self, num_class, hidden_dim, bias=True):
        super().__init__()
        self.num_class = num_class
        self.hidden_dim = hidden_dim
        self.bias = bias

        self.W = nn.Parameter(jt.zeros(1, num_class, hidden_dim))
        if bias:
            self.b = nn.Parameter(jt.zeros(1, num_class))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.shape[2])
        for i in range(self.num_class):
            self.W[0, i] = (jt.rand(self.hidden_dim) * 2 - 1) * stdv  # [-stdv, stdv]
        if self.bias:
            for i in range(self.num_class):
                self.b[0, i] = (jt.rand(1) * 2 - 1) * stdv  # [-stdv, stdv]
    
    def execute(self, x):
        x = (self.W * x).sum(-1)
        if self.bias:
            x = x + self.b
        return x



class LDRNet(nn.Module):
    def __init__(self, args, backbone, transformer, num_class=14):
        super().__init__()
        self.args = args
        self.backbone = backbone
        self.transformer = transformer
        self.num_class = num_class

        hidden_dim = transformer.d_model
        self.input_proj_img = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
        self.input_proj_text = nn.Linear(args.text_dim, hidden_dim)
        self.query_embed = nn.Embedding(num_class, hidden_dim)
        self.query_embed_pos = nn.Embedding(num_class, hidden_dim)
        self.fc = GroupWiseLinear(num_class, hidden_dim, bias=True)

    def execute(self, img, text) : 
        src = self.backbone(img)        

        query_input = self.query_embed.weight               # Label Query
        query_input_pos = self.query_embed_pos.weight       # Label Query Pos
        query_input = query_input + query_input_pos

        hs = self.transformer(self.input_proj_img(src), self.input_proj_text(text), query_input)
        
        out = self.fc(hs)

        return hs, out



def build_model(args):
    backbone = build_backbone(args)
    transformer = build_transformer(args)

    model = LDRNet(args, backbone, transformer, num_class=args.num_class,)

    if not args.keep_input_proj : 
        model.input_proj = nn.Identity()
        print("set model.input_proj to Indentity!")
    
    return model