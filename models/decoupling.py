import copy

from typing import Optional, List
from .jittor_transformer import Transformer
from jittor import nn
import jittor as jt



class Transformer_Encoder(nn.Module):
    def __init__(self, args):
        super().__init__()   

        self.args = args
        self.num_class = args.num_class
        self.d_model = args.hidden_dim
        self.transformer = Transformer(
            dim=args.hidden_dim,
            depth=args.depth,
            heads=args.nheads,
            dim_head=args.dim_head,
            mlp_dim=args.dim_feedforward,
            dropout=args.dropout
        )


    def execute(self, img, text, q):
        bs , c, h, w = img.shape

        img = img.flatten(2).permute(0, 2, 1)

        q = q.unsqueeze(0).repeat(bs, 1, 1)

        text = text.unsqueeze(0).repeat(bs, 1, 1)

        transformer_input = jt.concat([q, img, text], dim=1)

        transformer_output = self.transformer(transformer_input)

        return transformer_output[:, :self.num_class, :]




def build_transformer(args):
    
    return Transformer_Encoder(args=args)