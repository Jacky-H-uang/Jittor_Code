from jittor import nn
import jittor as jt
from einops import rearrange


# 残差连接
class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def execute(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


# LayerNorm
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def execute(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)



# 注意力机制
class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5           # 缩放因子

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()
    
    def execute(self, x, mask = None):
        b, n, _, h = *x.shape, self.heads

        qkv = self.to_qkv(x).chunk(3, dim = -1)     # 获得 qkv 维度：[b, n , inner_dim]

        q, k, v = map(lambda t: t.reshape(b, n, h, -1).permute(0, 2, 1, 3), qkv)        # [b, n, h*d] -> [b, h, n, d]

        # dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale         # Q*K^T  [b, h, n, n]
        dots = jt.matmul(q, k.transpose(0,1,3,2)) * self.scale

        mask_value = -jt.finfo(dots.dtype).max

        if mask is not None:
            mask = nn.pad(mask.flatten(1), (1, 0), value = True)
            assert mask.shape[-1] == dots.shape[-1], 'mask has incorrect dimensions'
            mask = rearrange(mask, 'b i -> b () i ()') * rearrange(mask, 'b j -> b () () j')
            dots.masked_fill_(~mask, mask_value)
            del mask

        attn = dots.softmax(dim=-1)         # 归一化    [b, h, n, n]
        
        # out = einsum('b h i j, b h j d -> b h i d', attn, v)    # [b, h, n, d]
        out = jt.matmul(attn, v)

        # out = rearrange(out, 'b h n d -> b n (h d)')    # [b, n, h*d]
        out = out.permute(0, 2, 1, 3).reshape(out.shape[0], out.shape[2], -1)


        out = self.to_out(out)      # [b, n, dim]

        return out


# FFN
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            # nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def execute(self, x):
        return self.net(x)



# Transformer Encoder
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout))),
                Residual(PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout)))
            ]))
    
    def execute(self, x, mask = None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask)
            x = ff(x)
        return x