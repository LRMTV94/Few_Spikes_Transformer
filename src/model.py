import torch
import math
import torch.nn as nn

torch.manual_seed(42)
device='cuda' if torch.cuda.is_available() else "cpu"
print(device)

# FS Neuron+Helpers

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

def make_activation(kind, K=4, width=0.25):
    if kind == "gelu":
        return nn.GELU()
    elif kind == "relu":
        return nn.ReLU()
    elif kind == "fs":
        return FSNeuron(K=K, surrogate_width=width)
    raise ValueError(f"unknown activation: {kind}")


# Trasformer (Architecture)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
    
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.softmax(dim=-1)
        
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio=4, activation="gelu", K=4, width=0.25):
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

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerClassifier(nn.Module):
    def __init__(self, seq_len, in_dim, n_classes, d_model=64, n_heads=4,
                 depth=2, activation="gelu", K=4, width=0.25):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, seq_len + 1, d_model))
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, activation=activation, K=K, width=width)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        B = x.shape[0]
        x = self.embed(x)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos[:, : x.shape[1] + 1]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.head(x[:, 0])

    def fs_layers(self):
        return [m for m in self.modules() if isinstance(m, FSNeuron)]


if __name__ == "__main__":

    B, T, D, C = 8, 20, 1, 3
    x = torch.randn(B, T, D)
    
    for act in ["gelu", "fs"]:
        model = TransformerClassifier(seq_len=T, in_dim=D, n_classes=C, d_model=64, n_heads=4, depth=2, activation=act)
        out = model(x)
        n_par = sum(p.numel() for p in model.parameters())
        loss = out.sum(); loss.backward()
        grad_ok = model.embed.weight.grad is not None
        print(f"{act:>4}: out {tuple(out.shape)} | {n_par:,} params | "
              f"{len(model.fs_layers())} FS layers | grad_flows={grad_ok}")
    
