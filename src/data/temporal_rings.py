import math
import torch
import matplotlib
import matplotlib.pyplot as plt

from torch.utils.data import Dataset
from pathlib import Path

# ===============================================
#        OCTAGON MASK (RING's GEOMETRY)
# ===============================================

def octagon_mask(n):
    cut = n // 4
    m = torch.ones(n, n, dtype=torch.bool)
    for i in range(cut):
        m[i, :cut - i] = m[i, n - cut + i:] = False
        m[n - 1 - i, :cut - i] = m[n - 1 - i, n - cut + i:] = False
    return m

# ===============================================
#        DATA SYNTHETIC GENERATOR (RING)
# ===============================================

class TemporalRingDataset(Dataset):
    def __init__(self, n_events, grid_size, max_rings, hits_per_ring, r_range, spatial_smear, time_sep, time_smear, noise_rate, max_hits, seed):
    
        g = torch.Generator().manual_seed(seed)
        self.max_hits = max_hits
        self.grid = grid_size
        self.mask_grid = octagon_mask(grid_size)

        seqs, masks, labels = [], [], []
        
        for _ in range(n_events):
            k = int(torch.randint(1, max_rings + 1, (1,), generator=g))
            hits = []
            base_times = [r * time_sep for r in range(k)]

            for r in range(k):
            
                cx, cy = 0.25 + 0.5 * torch.rand(2, generator=g)
                rad = r_range[0] + (r_range[1] - r_range[0]) * torch.rand(1, generator=g)
                nh = int(torch.randint(hits_per_ring[0], hits_per_ring[1], (1,), generator=g))
                
                th = 2 * math.pi * torch.rand(nh, generator=g)
                px = cx + rad * torch.cos(th) + spatial_smear * torch.randn(nh, generator=g)
                py = cy + rad * torch.sin(th) + spatial_smear * torch.randn(nh, generator=g)
                pt = base_times[r] + time_smear * torch.randn(nh, generator=g)
                
                for xi, yi, ti in zip(px, py, pt):
                    if 0 <= xi <= 1 and 0 <= yi <= 1:
                        hits.append((float(xi), float(yi), float(ti)))

            n_noise = int(noise_rate * grid_size * grid_size)
            t_lo, t_hi = -time_smear, max(base_times) + time_smear
            for _ in range(n_noise):
                hits.append((float(torch.rand(1, generator=g)),
                             float(torch.rand(1, generator=g)),
                             float(t_lo + (t_hi - t_lo) * torch.rand(1, generator=g))))

            hits.sort(key=lambda h: h[2])
            hits = hits[:max_hits]

            seq = torch.zeros(max_hits, 3)
            m = torch.zeros(max_hits, dtype=torch.bool)
            
            if hits:
                arr = torch.tensor(hits)
                tmin, tmax = arr[:, 2].min(), arr[:, 2].max()
                arr[:, 2] = (arr[:, 2] - tmin) / (tmax - tmin + 1e-8)
                
                seq[:len(hits)] = arr
                m[:len(hits)] = True

            seqs.append(seq); 
            masks.append(m); 
            labels.append(k - 1)

        self.seq = torch.stack(seqs)
        self.mask = torch.stack(masks)
        self.y = torch.tensor(labels).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.seq[i], self.mask[i], self.y[i]


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[2]
    FIG_DIR = ROOT / "figures"
    FIG_DIR.mkdir(exist_ok=True)

    ds = TemporalRingDataset(n_events=2000, grid_size=32, max_rings=3,
                             hits_per_ring=(15, 30), r_range=(0.15, 0.5),
                             spatial_smear=0.01, time_sep=1.0, time_smear=0.05,
                             noise_rate=0.02, max_hits=120, seed=42)
                             
    print(f"{len(ds)} events | seq shape {tuple(ds[0][0].shape)}")
    print(f"hits per event (mean): {ds.mask.sum(1).float().mean():.1f}")
    print(f"Label distribution: {torch.bincount(ds.y).tolist()}")

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, i in zip(axes.flatten(), range(8)):
        seq, m, lbl = ds[i]
        h = seq[m]
        sc = ax.scatter(h[:, 0], h[:, 1], c=h[:, 2], cmap="viridis", s=20, vmin=0, vmax=1)
        ax.set_title(f"{int(lbl)+1} ring" + ("s" if lbl else "") + f", {int(m.sum())} hits", fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        
    fig.colorbar(sc, ax=axes, label="arrival time (normalised)", shrink=0.6)
    fig.suptitle("Synthetic temporal ring events — colour = arrival time")
    fig.savefig(FIG_DIR / "sample_events.png", dpi=150, bbox_inches="tight")
    print(f"Saved {FIG_DIR / 'sample_events.png'}")
