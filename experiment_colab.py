# =====================================================================
#  FS Transformer — temporal ring counting
#  Single-file Colab script: dataset + FS neuron + transformer + sweep
#  Sweep: time separation x activation (GELU / FS at several K) x seeds
#  Runtime > Change runtime type > GPU
# =====================================================================

import math
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")


# =====================================================================
#  1. Dataset — sequences of hits (x, y, t)
# =====================================================================

class TemporalRingDataset(Dataset):
    """Each event is a time-ordered sequence of (x, y, t) hits, zero-padded
    to max_hits. Hits of the same ring share a base time (Cherenkov photons
    arrive together); consecutive rings are separated by `time_sep`.
    Detector geometry and parameters are deliberately generic."""

    def __init__(self, n_events, max_rings, hits_per_ring, r_range, spatial_smear, time_sep, time_smear, noise_rate, max_hits, seed, device='cpu'):

        g = torch.Generator(device=device).manual_seed(seed)
        self.max_hits = max_hits

        seq = torch.zeros(n_events, max_hits, 3, device=device)
        msk = torch.zeros(n_events, max_hits, dtype=torch.bool, device=device)
        y = torch.randint(1, max_rings + 1, (n_events,), generator=g, device=device)

        for i in range(n_events):
            k = int(y[i])
            xs, ys, ts = [], [], []

            for r in range(k):

                c = 0.25 + 0.5 * torch.rand(2, generator=g, device=device)
                rad = r_range[0] + (r_range[1] - r_range[0]) * torch.rand(1, generator=g, device=device)
                nh = int(torch.randint(hits_per_ring[0], hits_per_ring[1], (1,), generator=g, device=device))

                th = 2 * math.pi * torch.rand(nh, generator=g, device=device)
                xs.append(c[0] + rad * torch.cos(th) + spatial_smear * torch.randn(nh, generator=g, device=device))
                ys.append(c[1] + rad * torch.sin(th) + spatial_smear * torch.randn(nh, generator=g, device=device))
                ts.append(r * time_sep + time_smear * torch.randn(nh, generator=g, device=device))

            # dark noise: random position AND random time
            n_noise = int(noise_rate * 1024)
            if n_noise > 0:
                t_hi = max((k - 1) * time_sep, time_smear)
                xs.append(torch.rand(n_noise, generator=g, device=device))
                ys.append(torch.rand(n_noise, generator=g, device=device))
                ts.append(-time_smear + (t_hi + 2 * time_smear) * torch.rand(n_noise, generator=g, device=device))

            X, Y, T = torch.cat(xs), torch.cat(ys), torch.cat(ts)
            keep = (X >= 0) & (X <= 1) & (Y >= 0) & (Y <= 1)      # inside detector
            X, Y, T = X[keep], Y[keep], T[keep]

            order = T.argsort()                                    # time-ordered
            X, Y, T = X[order][:max_hits], Y[order][:max_hits], T[order][:max_hits]
            n = len(X)
            if n:
                T = (T - T.min()) / (T.max() - T.min() + 1e-8)     # normalise time
                seq[i, :n] = torch.stack([X, Y, T], dim=1)
                msk[i, :n] = True

        self.seq, self.mask, self.y = seq.cpu(), msk.cpu(), (y - 1).long().cpu()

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
        # key_mask: (B, T) bool, True = token reale, False = padding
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

TIME_SEPS = [0.0, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6]
K_VALUES  = [1, 2, 4, 6, 8]
SEEDS     = [0, 1, 2, 3, 4, 5, 7, 8, 9]
EPOCHS    = 15
LR        = 1e-3
WIDTH     = 0.25
MAX_HITS  = 120
N_TRAIN   = 5000
N_TEST    = 2000
BATCH     = 64

CONFIGS = [("gelu", None)] + [("fs", k) for k in K_VALUES]
NAMES   = [a.upper() + (f" K={k}" if k else "") for a, k in CONFIGS]


def make_loaders(time_sep):

    kw = dict(max_rings=3, hits_per_ring=(5, 15), r_range=(0.1, 0.4), spatial_smear=0.01, time_sep=time_sep, time_smear=0.05, noise_rate=0.08, max_hits=MAX_HITS)

    tr = TemporalRingDataset(n_events=N_TRAIN, seed=0, **kw)
    te = TemporalRingDataset(n_events=N_TEST,  seed=1, **kw)

    return (DataLoader(tr, batch_size=BATCH, shuffle=True),
            DataLoader(te, batch_size=256, shuffle=False))


def build_model(activation, K):
    return HitTransformer(in_dim=3, n_classes=3, d_model=64, n_heads=4, depth=2, max_hits=MAX_HITS, mlp_ratio=4, activation=activation, K=(K if K else 1), width=WIDTH)


def train_and_eval(activation, K, seed, train_dl, test_dl, desc):

    torch.manual_seed(seed)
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

        #if (ep + 1) % 15 == 0:
        #  print(f"{desc} ep {ep+1}/{EPOCHS} loss {running/len(train_dl):.4f}", flush=True)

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
#  5. Sweep: TIME_SEPS x CONFIGS x SEEDS
# =====================================================================

nT, nC, nS = len(TIME_SEPS), len(CONFIGS), len(SEEDS)
acc = torch.zeros(nT, nC, nS)
spk = torch.zeros(nT, nC, nS)

print("=" * 74)
print(f"Sweep: {nT} time_sep x {nC} configs x {nS} seeds = {nT*nC*nS} runs")
print("=" * 74)

for i, ts in enumerate(TIME_SEPS):

    train_dl, test_dl = make_loaders(ts)
    print(f"\n--- time_sep = {ts} ---")

    for j, (act, K) in enumerate(CONFIGS):

        for s, seed in enumerate(SEEDS):

            tag = act + (f"-K{K}" if K else "")
            a, sp = train_and_eval(act, K, seed, train_dl, test_dl, f"ts{ts} {tag} s{seed}")
            acc[i, j, s], spk[i, j, s] = a, sp

        extra = "" if torch.isnan(spk[i, j]).any() else \
                f" | spikes {spk[i,j].mean():.2f}/{K}"
        print(f"  {NAMES[j]:>10}: {acc[i,j].mean()*100:6.2f}% "
              f"+/- {acc[i,j].std()*100:4.2f}{extra}")


# =====================================================================
#  6. Summary + plots
# =====================================================================

print("\n" + "=" * 74)
print(f"Summary (mean +/- std over {nS} seeds)")
print("=" * 74)
header = f"{'time_sep':>9} | " + " | ".join(f"{n:>14}" for n in NAMES)

print(header)
print("-" * len(header))

for i, ts in enumerate(TIME_SEPS):
    row = " | ".join(f"{acc[i,j].mean()*100:6.2f} +/-{acc[i,j].std()*100:5.2f}"
                     for j in range(nC))
    print(f"{ts:9.2f} | {row}")

print("\nSpread across K (FS only), per time_sep:")
fs_idx = [j for j, (a, k) in enumerate(CONFIGS) if a == "fs"]

for i, ts in enumerate(TIME_SEPS):
    means = acc[i, fs_idx].mean(1)
    spread = (means.max() - means.min()) * 100
    noise = acc[i, fs_idx].std(1).mean() * 100
    verdict = "flat" if spread < 2 * noise else "K MATTERS"
    print(f"  time_sep={ts:4.2f}: spread {spread:5.2f} pp | "
          f"seed noise {noise:4.2f} pp -> {verdict}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
cmap = plt.cm.viridis

for j, (a, k) in enumerate(CONFIGS):
    if a == "gelu":
        color, style = "tab:green", dict(ls="--", lw=2)
    else:
        color = cmap(0.15 + 0.7 * K_VALUES.index(k) / max(len(K_VALUES) - 1, 1))
        style = dict(ls="-")
    ax[0].errorbar(TIME_SEPS, (acc[:, j].mean(1) * 100).tolist(), yerr=(acc[:, j].std(1) * 100).tolist(), marker='o', capsize=3, color=color, label=NAMES[j], **style)

ax[0].set_xlabel("time separation between rings")
ax[0].set_ylabel("test accuracy [%]")
ax[0].set_title(f"Accuracy vs temporal separation ({nS} seeds)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

for j, (a, k) in enumerate(CONFIGS):
    if a == "gelu":
        continue
    gap = ((acc[:, 0].mean(1) - acc[:, j].mean(1)) * 100).tolist()
    color = cmap(0.15 + 0.7 * K_VALUES.index(k) / max(len(K_VALUES) - 1, 1))
    ax[1].plot(TIME_SEPS, gap, marker='s', color=color, label=f"K={k}")
    
ax[1].axhline(0, color='k', ls='--', lw=1)
ax[1].set_xlabel("time separation between rings")
ax[1].set_ylabel("accuracy gap: GELU - FS [pp]")
ax[1].set_title("Cost of the quantised activation, by K")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("accuracy_vs_time_sep_K.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n")

with open("results_time_sep_K.json", "w") as f:
    json.dump({"time_seps": TIME_SEPS, "configs": [[a, k] for a, k in CONFIGS],
               "seeds": SEEDS, "epochs": EPOCHS,
               "accuracy": acc.tolist(), "spikes": spk.tolist()}, f, indent=2)

print("\nSaved: accuracy_vs_time_sep_K_colab.png, results_time_sep_K_colab.json")
