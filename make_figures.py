import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

JETNET_JSON = RES / "results_jetnet.json"
TIMESEP_JSON = RES / "results_time_sep_K_colab.json"

for f in (JETNET_JSON, TIMESEP_JSON):
    if not f.exists():
        raise FileNotFoundError(f"{f} not found -- check the filenames in results/")

jn = json.load(open(JETNET_JSON))
ts = json.load(open(TIMESEP_JSON))

# ================================================================
# JetNet: accuracy per configuration + accuracy vs spike activity
# ================================================================

acc = np.array(jn["accuracy"]) * 100
spk = np.array(jn["spikes"])
cfg = jn["configs"]
names = [c[0].upper() + (f" K={c[1]}" if c[1] else "") for c in cfg]
x = np.arange(len(cfg))
colors = ["tab:green"] + [plt.cm.viridis(0.15 + 0.7 * i / 3) for i in range(len(cfg) - 1)]

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))

ax[0].bar(x, acc.mean(1), yerr=acc.std(1, ddof=1), capsize=4, color=colors, alpha=0.85, edgecolor="k", linewidth=0.6)

for i in range(len(cfg)):
    ax[0].scatter([x[i]] * acc.shape[1], acc[i], color="k", s=10, zorder=3, alpha=0.6)
    
ax[0].axhline(acc[0].mean(), color="tab:green", ls="--", lw=1, zorder=0)
ax[0].set_xticks(x)
ax[0].set_xticklabels(names, fontsize=9)
ax[0].set_ylim(acc.min() - 0.4, acc.max() + 0.5)
ax[0].set_ylabel("test accuracy [%]")
ax[0].set_title(f"JetNet: {' vs '.join(jn['jet_types'])} "
                f"({len(jn['seeds'])} seeds)")
ax[0].grid(alpha=0.3, axis="y")

Ks = [c[1] for c in cfg if c[1]]
sp_mean = [spk[j].mean() for j in range(1, len(cfg))]
sp_std = [spk[j].std(ddof=1) for j in range(1, len(cfg))]
ac_mean = [acc[j].mean() for j in range(1, len(cfg))]
ac_std = [acc[j].std(ddof=1) for j in range(1, len(cfg))]

ax[1].errorbar(sp_mean, ac_mean, yerr=ac_std, xerr=sp_std, fmt="o", capsize=4, color="tab:blue", markersize=8)

for K, s, a in zip(Ks, sp_mean, ac_mean):
    ax[1].annotate(f"K={K}", (s, a), textcoords="offset points", xytext=(8, -12), fontsize=9)
    
ax[1].axhline(acc[0].mean(), color="tab:green", ls="--", lw=1.5, label="GELU")
ax[1].axhspan(acc[0].mean() - acc[0].std(ddof=1), acc[0].mean() + acc[0].std(ddof=1), color="tab:green", alpha=0.12)
ax[1].set_xlabel("spikes per neuron")
ax[1].set_ylabel("test accuracy [%]")
ax[1].set_title("Accuracy vs activity — more spikes buy nothing")
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(FIG / "jetnet_accuracy.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------
# Cross-task summary: gap distribution + spike budget usage
# ---------------------------------------------------------------

tacc = np.array(ts["accuracy"]) * 100          # (n_time_sep, n_configs, n_seeds)
tspk = np.array(ts["spikes"])
tcfg = ts["configs"]
tKs = [c[1] for c in tcfg if c[1]]

syn_gaps = [tacc[i, 0].mean() - tacc[i, j].mean()
            for i in range(tacc.shape[0]) for j in range(1, tacc.shape[1])]
            
jn_gaps = [acc[0].mean() - acc[j].mean() for j in range(1, len(cfg))]
pooled_std = acc.std(1, ddof=1).mean()

rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))

ax[0].axhline(0, color="k", lw=1)
ax[0].axhspan(-pooled_std, pooled_std, color="grey", alpha=0.18,
              label="±1 pooled seed std")
ax[0].scatter(rng.normal(0, 0.06, len(syn_gaps)), syn_gaps, s=28,
              color="tab:blue", alpha=0.65, label=f"synthetic (n={len(syn_gaps)})")
ax[0].scatter(rng.normal(1, 0.04, len(jn_gaps)), jn_gaps, s=70,
              color="tab:red", marker="D", label=f"JetNet (n={len(jn_gaps)})")
ax[0].set_xticks([0, 1])
ax[0].set_xticklabels(["synthetic rings", "JetNet"])
ax[0].set_ylabel("accuracy gap: GELU − FS [pp]")
ax[0].set_title("Cost of the quantised activation")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, axis="y")

syn_spk = [tspk[:, j, :].mean() for j in range(1, tspk.shape[1])]
kmax = max(max(tKs), max(Ks))

ax[1].plot(tKs, syn_spk, marker="o", color="tab:blue", label="synthetic rings")
ax[1].plot(Ks, sp_mean, marker="D", color="tab:red", label="JetNet")
ax[1].plot([1, kmax], [1, kmax], ls=":", color="grey", lw=1, label="full budget (K)")
ax[1].set_xscale("log", base=2)
ax[1].set_yscale("log", base=2)
ax[1].set_xticks(sorted(set(tKs + Ks)))

ax[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax[1].set_xlabel("K (time steps available)")
ax[1].set_ylabel("spikes actually emitted per neuron")
ax[1].set_title("The network never spends its spike budget")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")

fig.tight_layout()
fig.savefig(FIG / "summary_gaps.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# Log

print(f"Saved {FIG / 'jetnet_accuracy.png'}")
print(f"Saved {FIG / 'summary_gaps.png'}")
print()
print(f"synthetic: mean gap {np.mean(syn_gaps):+.3f} pp | "
      f"mean |gap| {np.mean(np.abs(syn_gaps)):.3f} pp | "
      f"FS ahead in {sum(g < 0 for g in syn_gaps)}/{len(syn_gaps)}")
print(f"JetNet   : mean gap {np.mean(jn_gaps):+.3f} pp | "
      f"FS ahead in {sum(g < 0 for g in jn_gaps)}/{len(jn_gaps)}")
