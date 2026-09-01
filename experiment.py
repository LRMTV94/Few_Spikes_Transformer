import json
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from src.data.temporal_rings import TemporalRingDataset
from src.model import HitTransformer, FSNeuron
from tqdm import tqdm


device = 'cuda' if torch.cuda.is_available() else "cpu"
print(f"Device: {device}\n")


# ==============================================
#              EXPERIMENTAL SETUP
# ==============================================

TIME_SEPS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
K_VALUES  = [1, 2, 3, 6, 8]
SEEDS     = [0, 1, 2]
EPOCHS    = 15
LR        = 1e-3
WIDTH     = 0.25
MAX_HITS  = 120
N_TRAIN   = 5000
N_TEST    = 2000

CONFIGS = [("gelu", None)] + [("fs", k) for k in K_VALUES]
NAMES   = [a.upper() + (f" K={k}" if k else "") for a, k in CONFIGS]

DATASET_KW = dict(max_rings=3, grid_size=32, hits_per_ring=(5, 15), r_range=(0.10, 0.40),
                  spatial_smear=0.01, time_smear=0.05, noise_rate=0.08,
                  max_hits=MAX_HITS)


# ===============================================
#                     DATA
# ===============================================

def make_datasets(time_sep):
    train_ds = TemporalRingDataset(n_events=N_TRAIN, time_sep=time_sep,
                                   seed=0, **DATASET_KW)

    test_ds = TemporalRingDataset(n_events=N_TEST, time_sep=time_sep,
                                  seed=1, **DATASET_KW)

    return (DataLoader(train_ds, batch_size=64, shuffle=True),
            DataLoader(test_ds, batch_size=128, shuffle=False))


def build_model(activation, K):
    return HitTransformer(in_dim=3, n_classes=3, d_model=64, n_heads=4, depth=2, max_hits=MAX_HITS, mlp_ratio=4, activation=activation, K=(K if K else 1), width=WIDTH)


def train_and_eval(activation, K, seed, train_dl, test_dl, desc):

    torch.manual_seed(seed)
    model = build_model(activation, K).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()

    for epoch in range(EPOCHS):
        for seq, mask, y in tqdm(train_dl, desc=f"{desc} ep {epoch+1}/{EPOCHS}", leave=False):
            optimizer.zero_grad()
            seq, mask, y = seq.to(device), mask.to(device), y.to(device)
            F.cross_entropy(model(seq, mask), y).backward()
            optimizer.step()

    model.eval()
    fs_layers = model.fs_layers()
    correct = total = n_batches = 0
    spike_sum = torch.zeros(max(len(fs_layers), 1))

    with torch.no_grad():
        for seq, mask, y in test_dl:
        
            seq, mask, y = seq.to(device), mask.to(device), y.to(device)
            correct += (model(seq, mask).argmax(dim=1) == y).sum().item()
            
            total += y.shape[0]
            
            for i, m in enumerate(fs_layers):
                spike_sum[i] += m.last_spike_count.mean().item()
            n_batches += 1

    spikes = float("nan") if not fs_layers else (spike_sum / n_batches).mean().item()
    return correct / total, spikes

# ====================================================
#         Sweep: TIME_SEPS x CONFIGS x SEEDS
# ====================================================

nT, nC, nS = len(TIME_SEPS), len(CONFIGS), len(SEEDS)
acc = torch.zeros(nT, nC, nS)
spk = torch.zeros(nT, nC, nS)

print("=" * 74)
print(f"Accuracy vs time separation: {nT} time_sep x {nC} configs x {nS} seeds "
      f"= {nT*nC*nS} runs")
print("=" * 74)

for i, ts in enumerate(TIME_SEPS):

    train_dl, test_dl = make_datasets(TIME_SETUP)
    print(f"\n--- time_sep = {ts} ---")
    
    for j, (act, K) in enumerate(CONFIGS):
    
        for s, seed in enumerate(SEEDS):
        
            tag = act + (f"-K{K}" if K else "")
            a, sp = train_and_eval(act, K, seed, train_dl, test_dl, f"ts{ts} {tag} s{seed}")
            acc[i, j, s], spk[i, j, s] = a, sp
            
        spk_str = "" if torch.isnan(spk[i, j]).any() else \
                  f" | spikes {spk[i, j].mean():.2f}/{K}"
        print(f"  {NAMES[j]:>10}: {acc[i, j].mean()*100:6.2f}% +/- {acc[i, j].std()*100:4.2f}{spk_str}")

# =====================================================
#                     SUMMARY
# =====================================================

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

# K conta di piu' quando il task e' difficile?
print("\nSpread across K (FS only), per time_sep:")
fs_idx = [j for j, (a, k) in enumerate(CONFIGS) if a == "fs"]

for i, ts in enumerate(TIME_SEPS):
    means = acc[i, fs_idx].mean(1)
    spread = (means.max() - means.min()) * 100
    noise = acc[i, fs_idx].std(1).mean() * 100
    
    verdict = "flat" if spread < 2 * noise else "K MATTERS"
    print(f"  time_sep={ts:4.2f}: spread {spread:5.2f} pp | seed noise {noise:4.2f} pp -> {verdict}")


# =====================================================
#                     PLOT
# =====================================================

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
cmap = plt.cm.viridis

for j, (act, K) in enumerate(CONFIGS):

    if act == "gelu":
        color, style = "tab:green", dict(ls="--", lw=2)
        
    else:
        color = cmap(0.15 + 0.7 * K_VALUES.index(K) / max(len(K_VALUES) - 1, 1))
        style = dict(ls="-")
    ax[0].errorbar(TIME_SEPS, (acc[:, j].mean(1) * 100).tolist(), yerr=(acc[:, j].std(1) * 100).tolist(), marker='o', capsize=3, color=color, label=NAMES[j], **style)

ax[0].set_xlabel("time separation between rings")
ax[0].set_ylabel("test accuracy [%]")
ax[0].set_title(f"Accuracy vs temporal separation (mean +/- std, {nS} seeds)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

for j, (act, K) in enumerate(CONFIGS):
    if act == "gelu":
        continue
    gap = ((acc[:, 0].mean(1) - acc[:, j].mean(1)) * 100).tolist()
    color = cmap(0.15 + 0.7 * K_VALUES.index(K) / max(len(K_VALUES) - 1, 1))
    ax[1].plot(TIME_SEPS, gap, marker='s', color=color, label=f"K={K}")

ax[1].axhline(0, color='k', ls='--', lw=1)
ax[1].set_xlabel("time separation between rings")
ax[1].set_ylabel("accuracy gap: GELU - FS [pp]")
ax[1].set_title("Cost of the quantised activation, by K")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("figures/accuracy_vs_time_sep.png", dpi=150, bbox_inches="tight")
plt.close(fig)

results = {
    "time_seps": TIME_SEPS,
    "configs": [[a, k] for a, k in CONFIGS],
    "seeds": SEEDS,
    "epochs": EPOCHS,
    "accuracy": acc.tolist(),
    "spikes": spk.tolist(),
}
with open("results_time_sep.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved: figures/accuracy_vs_time_sep.png, results/results_time_sep.json")
