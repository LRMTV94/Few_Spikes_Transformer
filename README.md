# Few-Spikes Transformer

Can a **spiking activation with no temporal dynamics** compete with a
full-precision one inside a transformer, where the attention already carries the
sequential load?

Few-spikes (FS) neurons quantise an activation into at most K binary spikes.
They have no membrane state and no notion of time — an unusual choice for
sequence models, which normally use LIF neurons. This repository tests that
choice directly: the same transformer, with only the feed-forward activation
swapped, on two point-cloud tasks — a synthetic detector benchmark with a
controllable difficulty knob, and **real LHC jet data**.

**Answer: yes, at a cost of at most a third of a percentage point.** On the
synthetic task the two activations are indistinguishable across 7 difficulty
levels; on real data GELU leads by 0.20–0.34 pp. A neuron emitting **a single
binary spike, firing roughly once every ten inputs**, is enough. K is irrelevant
everywhere.

![Sample events](figures/sample_events.png)

---

## Model

A standard transformer encoder over point clouds: linear embedding per point,
CLS token, learned positional embeddings, `depth=2` pre-norm blocks of masked
attention + feed-forward, classification from the CLS token. `d_model=64`,
4 heads, ~103k parameters.

Two details make the comparison meaningful:

- **The activation is the only difference.** `make_activation()` returns either
  `nn.GELU()` or `FSNeuron(K)`, in the same position inside the feed-forward.
  Both variants have identical parameter counts and, for a given seed, identical
  initialisation.
- **The attention softmax is left at full precision.** Replacing it is a
  different project; the question here is specifically about the activation.

Gradients pass the spike step via a **triangular surrogate**. FS parameters are
fixed to their geometric values (`T_k = d_k = h_k = 2^-k`). Padding is handled
with an attention mask — verified by checking that perturbing padded positions
leaves the output bit-identical.

---

## Task 1 — Synthetic temporal ring counting

Each event is a **time-ordered sequence of hits** `(x, y, t)` on a sparse sensor
grid; the model counts how many Cherenkov-like rings produced them. Hits from
the same ring share a base arrival time; consecutive rings are separated by
**`time_sep`**, the difficulty knob. Dark noise adds hits at random position
*and* random time.

At `time_sep = 0` the rings are simultaneous and the task is purely geometric;
as it grows, arrival time alone starts to separate them. The meaningful quantity
is the ratio `time_sep / time_smear` (`time_smear = 0.05`), so the sweep spans
ratios from 0 to 12.

> Detector geometry and all parameters are deliberately generic and do not
> correspond to any specific experiment. The dataset is fully synthetic and
> reproducible from a seed.

![Accuracy vs time separation](figures/accuracy_vs_time_sep_K_colab.png)

Hard configuration (`noise_rate = 0.08`, `hits_per_ring = (5, 15)`,
`r_range = (0.10, 0.40)`), 9 seeds, 15 epochs — tuned so accuracy stays well
below ceiling and differences have room to appear:

<div align="center">

| `time_sep` | GELU | FS K=1 | FS K=2 | FS K=4 | FS K=8 |
|---|---|---|---|---|---|
| 0.00 | 81.04 ± 0.52 | 80.71 ± 0.64 | 80.99 ± 0.49 | 80.78 ± 0.40 | 80.74 ± 0.90 |
| 0.10 | 82.68 ± 0.74 | 83.12 ± 0.75 | 82.82 ± 0.99 | 82.58 ± 0.70 | 82.72 ± 0.66 |
| 0.25 | 84.43 ± 1.86 | 84.09 ± 1.48 | 84.29 ± 1.70 | 83.64 ± 1.37 | 84.50 ± 1.40 |
| 0.60 | 89.42 ± 1.44 | 88.57 ± 2.99 | 89.53 ± 1.70 | 88.99 ± 2.72 | 88.59 ± 3.46 |

</div>

<sub>Abridged; the full 7-point sweep (including K=6) is in `results/`.</sub>

The two activations are **genuinely indistinguishable**: across all 35
GELU-vs-FS comparisons the mean absolute gap is 0.32 pp and the sign is not
consistent — FS is ahead in 16 of them. This holds at both ends of the range,
including `time_sep = 0`, where there is no temporal information at all and the
model must work from geometry alone.

### K does not matter, at any difficulty

The original hypothesis was that K would matter *more* when the task is hard:
finer activation resolution should help when the signal is ambiguous. It does
not. At every difficulty, the spread across K=1…8 is smaller than the seed noise
at that difficulty:

<div align="center">

| `time_sep` | spread across K | seed noise | verdict |
|---|---|---|---|
| 0.00 | 0.28 pp | 0.69 pp | flat |
| 0.25 | 0.86 pp | 1.47 pp | flat |
| 0.60 | 2.16 pp | 2.92 pp | flat |

</div>

<details>
<summary>Secondary run: easier configuration (local, CPU)</summary>

`noise_rate = 0.02`, `hits_per_ring = (15, 30)`, K=4 only, 3 seeds:

<div align="center">

| `time_sep` | GELU | FS K=4 | gap |
|---|---|---|---|
| 0.00 | 94.77 ± 0.46 | 94.33 ± 0.18 | +0.43 |
| 0.25 | 97.95 ± 1.30 | 96.12 ± 3.56 | +1.83 |
| 1.00 | 99.85 ± 0.13 | 99.93 ± 0.08 | −0.08 |
| 2.00 | 100.00 ± 0.00 | 98.87 ± 1.88 | +1.13 |

</div>

The task saturates above `time_sep = 0.5`, which is why the hard configuration
was run. The two are **not directly comparable** (different dataset parameters
and seed counts), but the agreement across regimes is reassuring.
</details>

---

## Task 2 — JetNet (real LHC data)

[JetNet](https://github.com/jet-net/JetNet) stores each jet as a cloud of
particles with features `(η_rel, φ_rel, p_T_rel)` plus a mask — the same
structure as the synthetic hit sequences, so the model runs **unchanged**.

Task: **gluon vs light-quark discrimination**, the standard hard benchmark
(these jets are notoriously similar). 30 particles per jet, 243,551 training and
52,190 test jets, 5 seeds, 20 epochs.

![JetNet accuracy](figures/jetnet_accuracy.png)

<div align="center">

| Config | Accuracy | Gap vs GELU | Spikes / neuron | % of K budget |
|---|---|---|---|---|
| GELU | **78.86% ± 0.25** | — | — | — |
| FS K=1 | 78.61% ± 0.30 | +0.25 pp | 0.119 | 11.9% |
| FS K=2 | 78.65% ± 0.25 | +0.20 pp | 0.239 | 12.0% |
| FS K=4 | 78.53% ± 0.42 | +0.33 pp | 0.278 | 7.0% |
| FS K=8 | 78.52% ± 0.64 | +0.34 pp | 0.461 | 5.8% |

</div>

<sub>Mean ± std over 5 paired seeds. Absolute accuracy is in line with published
results for this task at 30 constituents.</sub>

**Here there is a small but systematic cost.** GELU leads at every K, by
0.20–0.34 pp. The gap is within seed variability in *magnitude* (pooled std
0.37 pp) but consistent in *sign* across all four configurations — a weaker
claim than "identical", and worth stating as such.

**K is again irrelevant**: 0.14 pp spread from K=1 to K=8, while the spike count
rises four-fold. Note also that the fraction of budget used *falls* with K
(11.9% at K=1, 5.8% at K=8): the network does not spend the extra capacity.

<details>
<summary>A note on statistical significance</summary>

Paired t-tests across the 5 seeds mark **K=2 as significant** (t = 6.80,
p < 0.05) and the other three as not — yet K=2 has the *smallest* gap of the
four (+0.20 pp). Its p-value is low only because the per-seed differences
happened to be unusually consistent, not because the effect is larger. With
n = 5 this is a textbook case of statistical significance without practical
relevance; the effect sizes (all ≤ 0.34 pp) are the meaningful quantity.
</details>

---

## Summary across both tasks

![Gap summary](figures/summary_gaps.png)

The left panel makes the difference between the two tasks visible: on the
synthetic benchmark the gaps scatter around zero (FS ahead in 16 of 35
comparisons), while on JetNet all four sit above it. The effect is small either
way — most points fall inside one pooled seed standard deviation — but on real
data the sign is systematic.

The right panel shows something the tables hide: **the network never spends its
spike budget.** Given K time steps it could emit up to K spikes per neuron; it
emits an order of magnitude fewer, and the curve flattens as K grows. On JetNet,
going from K=1 to K=8 multiplies the available budget eightfold and the emitted
spikes by less than four — for no accuracy gain at all.

<div align="center">

| | Task | GELU | FS K=1 | Spikes / neuron |
|---|---|---|---|---|
| Synthetic | rings, `time_sep`=0 | 81.04% | 80.71% | 0.06 |
| Real data | JetNet g vs q | 78.86% | 78.61% | 0.12 |

</div>

A neuron emitting **a single binary spike, and firing on roughly one input in
ten**, performs within a fraction of a percentage point of a full-precision GELU
inside a transformer. The attention carries the structure; the activation only
has to be a nonlinearity.

This replicates, on a transformer and now on real measurements, the same
conclusion found for MLPs and CNNs in the
[ring-counting repository](https://github.com/LRMTV94/Few_Spikes_SNN).

---

## Usage

The full sweeps are self-contained single-file scripts, intended for Colab with
a GPU — the synthetic sweep alone is 378 runs (minutes on an A100, days on a
laptop CPU), and the JetNet run downloads and trains on ~300k jets:

```bash
# Colab: open experiment_colab.py (synthetic) or jetnet_colab.py (real data),
# Runtime > Change runtime type > GPU, then run
```

The modular version is for local development and quick checks:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/data/temporal_rings.py   # generate and preview sample events
python src/model.py                 # parameter parity + padding-invariance checks
python experiment.py                # time_sep x K sweep (reduce sizes to run on CPU)
python make_figures.py              # regenerate all plots from results/*.json
```

The JetNet experiment exists only as a Colab script: it needs the dataset
download and a GPU to be practical.

`results/*.json` are included, so every figure and table can be regenerated
without retraining.

## Repository structure

```
src/
├── model.py                 # FS neuron, surrogate, masked-attention transformer
└── data/
    └── temporal_rings.py    # synthetic (x, y, t) hit sequences
experiment.py                # synthetic time_sep x K sweep (modular, local)
experiment_colab.py          # same sweep, self-contained for Colab
jetnet_colab.py              # JetNet g vs q sweep, self-contained for Colab
make_figures.py              # plots from stored results
results/                     # raw results (JSON)
figures/                     # generated plots
```

## Limitations and future work

- **FS is not a temporal neuron.** That is the point of the experiment, not an
  oversight: the attention handles the sequence, the activation only needs to be
  a nonlinearity. A LIF variant — which *does* integrate over time — is the
  natural comparison and would test whether membrane dynamics add anything here.
- **The attention softmax is full precision.** A fully spiking transformer would
  have to address it; that is a separate project.
- **Spike counts are a proxy for energy**, not a measurement. Unstructured
  activity sparsity translates into savings only on hardware built to exploit it.
- **One architecture size.** All results use `d_model=64`, `depth=2`. Whether the
  small systematic gap on real data grows or vanishes with scale is untested.

## References

- Stöckl & Maass, *Optimized spiking neurons can classify images with high
  accuracy through temporal coding with two spikes*, Nature Machine
  Intelligence 3, 230–238 (2021).
- Kansal et al., *JetNet: A Python package for accessing open datasets and
  benchmarking machine learning methods in high energy physics*, JOSS 8(90),
  5789 (2023).
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
