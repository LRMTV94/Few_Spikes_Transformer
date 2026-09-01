import math
import torch
import torch.nn as nn

# ===============================================
#            SURROGATE GRADIENT
# ===============================================

class TriangularSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, width):
        ctx.save_for_backward(x)
        ctx.width = width
        return (x >= 0).float()

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        w = ctx.width
        surrogate = torch.clamp(1.0 - x.abs() / w, min=0.0)
        return grad_out * surrogate, None

spike = TriangularSpike.apply


# ===============================================
#               FS-NEURON
# ===============================================

class FSNeuron(nn.Module):
    def __init__(self, K, surrogate_width):
        super().__init__()

        self.K = K
        self.width = surrogate_width
        g = 2.0 ** -(torch.arange(K, dtype=torch.float32))
        self.register_buffer("T", g.clone())
        self.register_buffer("d", g.clone())
        self.register_buffer("h", g.clone())

    def forward(self, x):
        v = x
        out = torch.zeros_like(x)
        spike_count = torch.zeros_like(x)

        for i in range(self.K):
            s = spike(v - self.T[i], self.width)
            out = out + s * self.d[i]
            v = v - s * self.h[i]

            spike_count = spike_count + s
        self.last_spike_count = spike_count.detach()

        return out

# ===============================================
#                 HELPER
# ===============================================

def make_activation(kind, K, width):
    if kind == "gelu":
        return nn.GELU()
    elif kind == "relu":
        return nn.ReLU()
    elif kind == "fs":
        return FSNeuron(K=K, surrogate_width=width)
    raise ValueError(f"unknown activation: {kind}")


# ===============================================
#                TRASFORMER
# ===============================================

class MultiHeadSelfAttention(nn.Module):
        
    def __init__(self, d_model, n_heads): 
        super().__init__()
       
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x, key_mask):
    
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        att = att.softmax(dim=-1)

        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        
        return self.proj(out)

        
class NormedSoftmaxAttention(nn.Module):
 
    """Softmax attention with BatchNorm on Q, K, V """
 
    def __init__(self, d_model, n_heads):
        super().__init__()
 
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
 
        self.norm_q = nn.BatchNorm1d(d_model)
        self.norm_k = nn.BatchNorm1d(d_model)
        self.norm_v = nn.BatchNorm1d(d_model)
 
    def _bn(self, norm, t):
        return norm(t.transpose(1, 2)).transpose(1, 2)
 
    def forward(self, x, key_mask):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
 
        q = self._bn(self.norm_q, q)
        k = self._bn(self.norm_k, k)
        v = self._bn(self.norm_v, v)
 
        def heads(t):
            return t.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
 
        q, k, v = heads(q), heads(k), heads(v)
 
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        att = att.softmax(dim=-1)
 
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        
        return self.proj(out)
 

class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, mlp_ratio, activation, K, width):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)

        hidden = d_model * mlp_ratio

        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            make_activation(activation, K, width),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x, key_mask):
        x = x + self.attn(self.norm1(x), key_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class HitTransformer(nn.Module):

    def __init__(self, in_dim, n_classes, d_model, n_heads, depth, max_hits, mlp_ratio, activation, K, width):
        super().__init__()

        self.embed = nn.Linear(in_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_hits + 1, d_model))

        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, mlp_ratio, activation, K, width)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, seq, mask):                       # (B,T,3), (B,T) bool
    
        B, T, _ = seq.shape
        x = self.embed(seq)
        x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1)
        x = x + self.pos[:, : T + 1]

        cls_mask = torch.ones(B, 1, dtype=torch.bool, device=seq.device)
        key_mask = torch.cat([cls_mask, mask], dim=1)

        for blk in self.blocks:
            x = blk(x, key_mask)
        return self.head(self.norm(x)[:, 0])

    def fs_layers(self):
        return [m for m in self.modules() if isinstance(m, FSNeuron)]


if __name__ == "__main__":

    B, T = 8, 120
    seq = torch.randn(B, T, 3)
    mask = torch.zeros(B, T, dtype=torch.bool)
    
    for b in range(B):
        mask[b, : 30 + 5 * b] = True

    def build(act):
        return HitTransformer(in_dim=3, n_classes=3, d_model=64, n_heads=4, depth=2, max_hits=T, mlp_ratio=4, activation=act, K=4, width=0.25)

    for act in ["gelu", "fs", "relu"]:
        model = build(act)
        out = model(seq, mask)
        out.sum().backward()
        print(f"{act:>4}: out {tuple(out.shape)} | "
              f"{sum(p.numel() for p in model.parameters()):,} params | "
              f"{len(model.fs_layers())} FS layers | "
              f"grad={model.embed.weight.grad is not None}")

    # Test (padding) 
    model = build("fs").eval()
    
    with torch.no_grad():
        o1 = model(seq, mask)
        seq2 = seq.clone()
        seq2[~mask] = 999.0
        o2 = model(seq2, mask)
    diff = (o1 - o2).abs().max()
    
    print(f"\npadding invariance: max diff = {diff:.2f} ")
