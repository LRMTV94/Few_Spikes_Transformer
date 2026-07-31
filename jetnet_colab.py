!pip install jetnet

# =====================================================================
#  FS Transformer on JetNet — real LHC jet data
#  Single-file Colab script: dataset + FS neuron + transformer + sweep
#  Sweep: activation (GELU / FS at several K) x seeds
#  Runtime > Change runtime type > GPU
# =====================================================================
import math
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")


# =====================================================================
#  1. Dataset — JetNet particle clouds
# =====================================================================

class JetNetDataset(Dataset):
    """Each jet is a cloud of particles with features (etarel, phirel, ptrel),
    padded to num_particles and masked. Same structure as the synthetic
    (x, y, t) hit sequences, so the transformer works unchanged.
    Task: classify the jet's origin."""

    def __init__(self, jet_types, num_particles, split, data_dir, seed):
        from jetnet.datasets import JetNet

        # particle_data: (N, num_particles, 4) = etarel, phirel, ptrel, mask
        # jet_data:      (N, 5) = type, pt, eta, mass, num_particles
        pdata, jdata = JetNet.getData(
            jet_type=jet_types, data_dir=data_dir, num_particles=num_particles,
            split=split, seed=seed, download=True)

        pdata = torch.from_numpy(np.asarray(pdata)).float()
        jdata = torch.from_numpy(np.asarray(jdata)).float()

        self.seq = pdata[:, :, :3]
        self.mask = pdata[:, :, 3] > 0.5
        y = jdata[:, 0].long()

        uniq = sorted(torch.unique(y).tolist())
        remap = {t: i for i, t in enumerate(uniq)}
        self.y = torch.tensor([remap[int(t)] for t in y]).long()
        self.n_classes = len(uniq)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.seq[i], self.mask[i], self.y[i]


# =====================================================================
#  2. FS neuron + surrogate gradient
# =====================================================================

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


def make_activation(kind, K, width):
    if kind == "gelu":
        return nn.GELU()
    elif kind == "relu":
        return nn.ReLU()
    elif kind == "fs":
        return FSNeuron(K=K, surrogate_width=width)
    raise ValueError(f"unknown activation: {kind}")


# =====================================================================
#  3. Transformer with padding-aware attention
# =====================================================================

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


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio, activation, K, width):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)

        hidden = d_model * mlp_ratio

        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            make_activation(activation, K, width),     # <-- unica differenza
            nn.Linear(hidden, d_model),
        )

    def forward(self, x, key_mask):
        x = x + self.attn(self.norm1(x), key_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class HitTransformer(nn.Module):
    def __init__(self, in_dim, n_classes, d_model, n_heads, depth, max_hits,
                 mlp_ratio, activation, K, width):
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

    def forward(self, seq, mask):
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


# =====================================================================
#  4. Config
# =====================================================================

JET_TYPES = ["g", "q"]          # gluon vs light quark
NUM_PART  = 30                  # standard JetNet

DATA_DIR  = "./datasets/jetnet/"
K_VALUES  = [1, 2, 4, 8]
SEEDS     = [0, 1, 2, 3, 4]
EPOCHS    = 20
LR        = 1e-3
WIDTH     = 0.25
BATCH     = 128

CONFIGS = [("gelu", None)] + [("fs", k) for k in K_VALUES]
NAMES   = [a.upper() + (f" K={k}" if k else "") for a, k in CONFIGS]


# --- carica una volta sola: i dati non dipendono da attivazione o seed ---
train_ds = JetNetDataset(JET_TYPES, NUM_PART, "train", DATA_DIR, seed=42)
test_ds  = JetNetDataset(JET_TYPES, NUM_PART, "test",  DATA_DIR, seed=42)
N_CLASSES = train_ds.n_classes

train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
test_dl  = DataLoader(test_ds,  batch_size=512, shuffle=False)

print(f"\nJetNet {JET_TYPES}: train {len(train_ds)} | test {len(test_ds)} | "
      f"{N_CLASSES} classes")
print(f"  sequence shape: {tuple(train_ds[0][0].shape)}")
print(f"  particles per jet: mean {train_ds.mask.sum(1).float().mean():.1f} / {NUM_PART}")
print(f"  train label distribution: {torch.bincount(train_ds.y).tolist()}")
print(f"  chance level: {100/N_CLASSES:.1f}%\n")


def build_model(activation, K):
    return HitTransformer(in_dim=3, n_classes=N_CLASSES, d_model=64, n_heads=4,
                          depth=2, max_hits=NUM_PART, mlp_ratio=4,
                          activation=activation, K=(K if K else 1), width=WIDTH)


def train_and_eval(activation, K, seed, desc):
    torch.manual_seed(seed)                  # stessa init a parita' di seed
    model = build_model(activation, K).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for ep in range(EPOCHS):
        running = 0.0
        for seq, mask, y in train_dl:
            opt.zero_grad()
            seq, mask, y = seq.to(device), mask.to(device), y.to(device)
            loss = F.cross_entropy(model(seq, mask), y)
            loss.backward()
            opt.step()
            running += loss.item()
        if (ep + 1) % 10 == 0:
            print(f"      {desc} ep {ep+1}/{EPOCHS} loss {running/len(train_dl):.4f}",
                  flush=True)

    model.eval()
    fs = model.fs_layers()
    correct = total = nb = 0
    spk = torch.zeros(max(len(fs), 1))
    with torch.no_grad():
        for seq, mask, y in test_dl:
            seq, mask, y = seq.to(device), mask.to(device), y.to(device)
            correct += (model(seq, mask).argmax(1) == y).sum().item()
            total += y.shape[0]
            for i, m in enumerate(fs):
                spk[i] += m.last_spike_count.mean().item()
            nb += 1

    spikes = float("nan") if not fs else (spk / nb).mean().item()
    return correct / total, spikes


# =====================================================================
#  5. Sweep: CONFIGS x SEEDS
# =====================================================================

nC, nS = len(CONFIGS), len(SEEDS)
acc = torch.zeros(nC, nS)
spk = torch.zeros(nC, nS)

print("=" * 70)
print(f"JetNet {JET_TYPES}: {nC} configs x {nS} seeds = {nC*nS} runs")
print("=" * 70)

for j, (act, K) in enumerate(CONFIGS):
    print(f"\n--- {NAMES[j]} ---", flush=True)
    for s, seed in enumerate(SEEDS):
        tag = act + (f"-K{K}" if K else "")
        a, sp = train_and_eval(act, K, seed, f"{tag} s{seed}")
        acc[j, s], spk[j, s] = a, sp
        print(f"    seed {seed}: {a*100:.2f}%", flush=True)
    extra = "" if torch.isnan(spk[j]).any() else f" | spikes {spk[j].mean():.3f}/{K}"
    print(f"  {NAMES[j]}: {acc[j].mean()*100:.2f}% +/- {acc[j].std()*100:.2f}{extra}",
          flush=True)


# =====================================================================
#  6. Summary + plots
# =====================================================================

print("\n" + "=" * 70)
print(f"Summary — JetNet {JET_TYPES} (mean +/- std over {nS} seeds)")
print("=" * 70)
print(f"{'config':>10} | {'accuracy':>16} | {'spikes/neuron':>14} | {'% budget':>9}")
print("-" * 70)
for j, (act, K) in enumerate(CONFIGS):
    if act == "gelu":
        print(f"{NAMES[j]:>10} | {acc[j].mean()*100:6.2f}% +/- {acc[j].std()*100:4.2f} | "
              f"{'--':>14} | {'--':>9}")
    else:
        print(f"{NAMES[j]:>10} | {acc[j].mean()*100:6.2f}% +/- {acc[j].std()*100:4.2f} | "
              f"{spk[j].mean():14.3f} | {100*spk[j].mean()/K:8.1f}%")

print(f"\nGap GELU - FS:")
for j in range(1, nC):
    print(f"  {NAMES[j]:>8}: {(acc[0].mean()-acc[j].mean())*100:+.2f} pp")

means = acc[1:].mean(1)
noise = acc[1:].std(1).mean()
spread = (means.max() - means.min()) * 100
print(f"\nSpread across K: {spread:.2f} pp | seed noise {noise*100:.2f} pp -> "
      f"{'K MATTERS' if spread > 2*noise*100 else 'flat'}")


fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

xs = range(nC)
colors = ["tab:green"] + ["tab:blue"] * len(K_VALUES)
ax[0].bar(xs, (acc.mean(1)*100).tolist(), yerr=(acc.std(1)*100).tolist(),
          capsize=4, color=colors, alpha=0.85)

ax[0].axhline(acc[0].mean().item()*100, color='k', ls='--', lw=1,
              label="GELU baseline")

ax[0].axhline(100/N_CLASSES, color='r', ls=':', lw=1, label="chance")
ax[0].set_xticks(list(xs))
ax[0].set_xticklabels(NAMES, rotation=20, fontsize=8)
ax[0].set_ylabel("test accuracy [%]")
ax[0].set_ylim(min(45, 100/N_CLASSES - 5), max((acc.mean(1)*100).tolist()) + 3)
ax[0].set_title(f"JetNet {'/'.join(JET_TYPES)} ({nS} seeds)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, axis='y')

# accuracy vs attivita' (energy proxy)
fs_idx = list(range(1, nC))
ax[1].errorbar(spk[fs_idx].mean(1).tolist(), (acc[fs_idx].mean(1)*100).tolist(),
               yerr=(acc[fs_idx].std(1)*100).tolist(), marker='s', capsize=4,
               color="tab:blue")
for j in fs_idx:
    ax[1].annotate(f"K={CONFIGS[j][1]}", (spk[j].mean().item(), acc[j].mean().item()*100),
                   textcoords="offset points", xytext=(6, -10), fontsize=9)
ax[1].axhline(acc[0].mean().item()*100, color='k', ls='--', lw=1, label="GELU")
ax[1].set_xlabel("mean spikes per neuron")
ax[1].set_ylabel("test accuracy [%]")
ax[1].set_title("Accuracy vs activity (energy proxy)")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("jetnet_fs_vs_gelu.png", dpi=150, bbox_inches="tight")
plt.show()

with open("results_jetnet.json", "w") as f:
    json.dump({"jet_types": JET_TYPES, "num_particles": NUM_PART,
               "n_classes": N_CLASSES, "n_train": len(train_ds),
               "n_test": len(test_ds), "configs": [[a, k] for a, k in CONFIGS],
               "seeds": SEEDS, "epochs": EPOCHS,
               "accuracy": acc.tolist(), "spikes": spk.tolist()}, f, indent=2)

print("\nSaved: jetnet_fs_vs_gelu.png, results_jetnet.json")
