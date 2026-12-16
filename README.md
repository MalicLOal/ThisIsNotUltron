# Field Sphere Net

**English** · [한국어](README.ko.md)

> **A 12k-parameter network whose connections are never stored beats a same-size MLP on MNIST by 3.2 points (97.33% vs 94.11%, 3 seeds, ranges don't overlap). It nearly matches an MLP with 8× more parameters.**

![Same-size comparison](docs/same_size_comparison.png)

Field Sphere Net is an experimental, non-layered neural network. Nodes sit inside a 3D sphere. Each node carries a learned **field**: a rotated, flashlight-like ellipsoid with an excitatory part and an inhibitory part. The connection from node A to node B is **computed on the fly** from how much A's field overlaps B's position, so it is never stored as a weight.

As a result, **parameters grow with the number of nodes, not the number of connections**. A 1,280-node sphere has about 1.6 million possible connections but only 48,650 parameters.

This is an undergraduate research project. It is early and small, and it is honest about where it loses (see [Limitations](#limitations)).

![Structure](docs/sphere_structure_en.svg)

## How it works

1. **Eyes.** Every node looks at the image through its own learned 2D blob. The blob's position, size, angle and strength are all learned.
2. **Waves.** For a few steps (4 works best), each node sends its activity through its field to the nodes the field covers. Excitation minus inhibition gives the push each receiver gets.
3. **Refractory fatigue.** Nodes that fired a lot get tired and are braked for a while. This turns a signal that just piles up into a moving wave. Tired nodes also use a narrower field.
4. **Readout.** The time-averaged state of *all* nodes (surface, middle and core) goes through one linear layer to the class scores.

Surface, middle and core regions differ only in node density. There are no walls between them.

## Results

All numbers are test accuracy: mean of 3 seeds (min–max), 5 epochs, Adam lr 3e-3, batch 128. Every MLP is a one-hidden-layer MLP with its width chosen to match the sphere's parameter count.

### Same parameter budget

| Data | Params | Field Sphere Net | MLP | Verdict |
|---|---|---|---|---|
| MNIST | ~12k | **97.33** (97.32–97.36), 320 nodes | 94.11 (93.18–94.81), h=15 | **win, ranges don't overlap** |
| MNIST | ~49k | **97.44** (97.22–97.56), 1,280 nodes | 96.83 (96.50–97.12), h=61 | **win, ranges don't overlap** |
| MNIST | ~97k | 97.60 (97.39–97.82), 2,560 nodes* | 97.41 (97.35–97.50), h=122 | tie (ranges overlap) |
| Fashion | ~12k | 84.33 (84.08–84.46) | 84.98 (84.23–85.58) | loss |
| Fashion | ~49k | 85.84 (85.64–86.15) | 86.01 (85.61–86.35) | tie |
| Fashion | ~97k | 85.14 (84.45–85.79)* | 86.85 (86.50–87.19) | loss |

\* For the 2,560-node sphere, the initial field strength is scaled by 1280/N. Without that scaling, training was unstable (96.55–97.89 on MNIST).

### What we learned along the way

![Version progress](docs/version_progress.png)

(v6 and v6.1 are single-seed runs. v6.2 and v6.3 are 3-seed means.)

- **Ablation (v6.3).** Removing the whole-sphere readout hurt the most (−0.28 points). Removing the narrowing fields or changing 4 steps to 8 changed little. → [results/ablation_v6_3.txt](results/ablation_v6_3.txt)
- **More nodes ≠ better on MNIST.** 320, 640, 1,280 and 2,560 nodes all landed around 97.2–97.6%. MNIST looks saturated at this budget.
- **Long recurrence was a backprop problem, and step-local learning fixes it.** At 12 steps, full backprop-through-time drops to 95.62%. Cutting the gradient at every step (each step learns only from its own direct contribution to the readout, no rewinding) gives **97.58%** (97.54–97.66), which is better than any 6-step method. Truncating to 2 steps gives 97.49%. Direct feedback alignment (fixed random feedback) does not collapse either, but stays at MLP level (96.67%). → [results/learning_v6_3.txt](results/learning_v6_3.txt)
![Learning methods vs steps](docs/learning_steps.png)

- **v6.5 = v6.4 + step-local learning.** Long recurrence no longer collapses on either dataset. Fashion-MNIST at 12 steps goes from 83.14% (backprop) to 85.84%, and 24 steps holds at 85.88% (MNIST: 97.63% at 12 steps, 97.58% at 24). It ties the MLP on Fashion but does not beat it. At 4 steps, full backprop is still slightly better (MNIST 97.69% vs 97.53%). → [results/v6_5.txt](results/v6_5.txt)
- **v6.6: separate excitatory and inhibitory nodes (Dale's principle).** Giving each node only one kind of field (8:2 excitatory:inhibitory, like cortex) matches the two-field version with **17% fewer parameters** (43.5k vs 52.5k) and ~25% faster training: MNIST 97.67% vs 97.60%, Fashion 85.85% vs 85.91% (ties). With fewer parameters than the 48.5k MLP, it still beats it on MNIST with non-overlapping ranges (97.54–97.77 vs 96.50–97.12) and ties on Fashion. The ratio (8:2, 7:3, 5:5) barely matters. → [results/v6_6.txt](results/v6_6.txt)
- **More steps hurt (with full backprop).** 12 steps drops to 95.88%. Adding a vortex flow that reshuffles neighbors (up to 46% of nearest neighbors change) did not fix this. That points to backprop-through-time signal decay rather than fixed neighborhoods. → [results/flow_v6_3.txt](results/flow_v6_3.txt)
- **Higher-dimensional "spheres" make Fashion-MNIST worse, not better.** 4D 85.99%, 8D 85.09%, 16D 83.20% (single seed), even though 16D has twice the parameters; a same-size MLP gets 86.96%. As dimensions grow, every node becomes roughly equally far from every other, the fields lose their local structure, and accuracy drops. A low-dimensional space (3–4D) seems to be a useful prior, not the bottleneck. → [results/dims_v6_3.txt](results/dims_v6_3.txt)
- **Suspected Fashion bottleneck: the eyes?** Each eye blob has a single sign, so it only measures average brightness in a patch. v6.4 added Gabor (striped) eyes to test this. In practice they changed almost nothing (Fashion 85.93 vs 85.89 with plain blobs), so the hypothesis is not confirmed yet. **Correction (overnight run 1):** inspecting the trained eyes showed 0% of nodes ever formed a stripe (the starting frequency was too low and barely moved), so the Gabor idea was never actually tested. A retest with dense starting stripes is queued (`run_overnight2.py`).
- **Overnight run 1 (`run_overnight.py`).** → [results/overnight_1.txt](results/overnight_1.txt)
  - **The "86% Fashion wall" was mostly under-training.** At 20 epochs, v6.6 reaches Fashion 88.28% (MLP h=61 87.94%, tie) and MNIST **98.53%** vs MLP 97.36% (win) and a same-size small CNN 98.72%, without any convolution. The sphere gains more from longer training than the MLP does.
  - Fashion results vary a lot across seeds (87.36–89.29%); the best seed is close to the CNN's worst (89.39%).
  - A 320-node v6.6 (10.9k params) beats a same-size MLP on MNIST by 3.6 points (97.38% vs 93.75%) and now edges it on Fashion (84.80% vs 84.03%, overlapping ranges).
  - Multi-channel nodes (each node holds several numbers) did not beat simply adding nodes at the same parameter count.
  - Small CNN (42k params, 5 epochs): MNIST 98.75%, Fashion 88.66%.
- **Overnight run 2 (`run_overnight2.py`): the eyes WERE the Fashion bottleneck.** → [results/overnight_2.txt](results/overnight_2.txt)
  - Fashion, v6.6, only 5 epochs: plain blob eyes 85.43% → Gabor eyes with dense starting stripes (start frequency 3, random phase) **89.79%** (89.68–90.01), above a same-size small CNN at 5 epochs (88.66%). Even keeping the old low frequency but randomizing the phase gives 88.26%: a random phase splits each blob into a bright-side/dark-side edge detector.
  - A cosine learning-rate schedule removes most seed-to-seed variance (Fashion std 0.63 → 0.14 points) but barely moves the mean.
  - A 320-node sphere (10.9k params, 20 epochs, cosine) beats an MLP twice its size on both datasets (Fashion 87.20% vs 86.75%, MNIST 98.30% vs 96.50%, non-overlapping ranges), and on MNIST even beats the 48.5k MLP (97.37%).
- **Overnight run 3 (`run_overnight3.py`): head-to-head with small CNNs, 20 epochs, cosine.** → [results/overnight_3.txt](results/overnight_3.txt)
  - Fashion: sphere wins at both sizes (43k: 91.37% vs 90.54%; 11k: 89.94% vs 88.24%). MNIST: tie.
  - Sphere degrades less under translation (MNIST 4 px shift: 48.7% vs 42.9%); CNN is equal or better under rotation and noise. No advantage with 1k training images. A modality-free "position + value" input is below Gabor eyes. Sequential MNIST: LSTM 98.77% vs sphere best 95.65%.
- **Overnight run 4 (`run_overnight4.py`): V6_CC growing sphere.** → [results/overnight_4.txt](results/overnight_4.txt)
  - Growing 320 → 640 nodes is below a sphere born with 640 on Fashion (90.50% vs 90.69%), tie on MNIST. Splitting busy nodes ties random splitting. Schedule-Free AdamW does not beat Adam + cosine.
- **Strong CNN baseline (`run_strong_cnn.py`): BatchNorm + dropout, ±2 px shift augmentation for every model.** → [results/strong_cnn.txt](results/strong_cnn.txt)
  - Fashion: sphere still wins at both sizes (43k: 90.19% vs 89.85%; 11k: 88.42% vs 87.10%; non-overlapping ranges). MNIST: tie (99.20% vs 99.30%; 98.86% vs 98.78%).
  - Shift augmentation slightly hurt every model at 20 epochs. The sphere trains ~3× slower than a same-size CNN (2.3 vs 0.8 min per model).
- **CIFAR-10 (`run_cifar10.py`): color sphere (3 color weights per node) vs parameter-matched strong CNN.** → [results/cifar10.txt](results/cifar10.txt)
  - Small (12k): sphere wins clearly (no aug 60.61% vs 57.60%; flip+shift 61.46% vs 57.33%).
  - Large (47k): sphere loses without augmentation (66.53% vs 67.49%), ties with it (68.22% vs 67.79%).
  - Color weights matter: color sphere 66.53% vs grayscale sphere 60.14%.
- **v6.4: a leaky state rescues long recurrence on MNIST.** Keeping ~27% of the previous state each step (learned per node) lifts 12-step MNIST from 95.88% to 97.00%. At 4 steps, v6.4 reaches 97.62% (all 3 seeds above v6.3 rerun in the same session). On Fashion-MNIST, 4-step v6.4 now ties the MLP (85.93 vs 86.01), but 12 steps still collapse (83.14%). → [results/v6_4.txt](results/v6_4.txt)

## Limitations

- Only MNIST and Fashion-MNIST so far. MNIST is easy, so margins at ~49k params are small.
- On Fashion-MNIST with plain blob eyes, the sphere only ties a same-size MLP. Gabor eyes fix this at 5 epochs; the 20-epoch Gabor + cosine run against the CNN (90.55%) is still to be done. Note that Gabor eyes are a hand-designed image prior, like convolution in a CNN.
- Computing fields for all N² pairs makes training slower than an MLP of the same size (about 3× at 1,280 nodes).
- Long recurrence (12+ steps) degrades with full backprop. Step-local learning removes the collapse, but longer thinking does not (yet) add accuracy.
- This is nowhere near a language model. Scaling to language is the long-term goal, not a claim.

## Files

| File | What it is |
|---|---|
| **`make_viewer.py`** | **Live viewer.** Draw a digit (or pick a test image) and watch the sphere's nodes light up step by step in 3D while the answer forms. Writes a self-contained `viewer.html`; the model runs in the browser (template: `viewer_template.html`) |
| `field_net_v6_6.py` | v6.6 (current model): separate excitatory / inhibitory nodes (Dale's principle), 12 steps, step-local learning |
| `field_net_v6_5.py` | v6.5: v6.4 + step-local learning (no backprop through time) |
| `field_net_v6_4.py` | v6.4: Gabor eyes + leaky state + learned step weights |
| `field_net_v6_3.py` | v6.3: the backbone (node layout, fields, training loop) |
| `run_overnight.py` | overnight run 1: small sphere, CNN baseline, Gabor check, multi-channel nodes, 20 epochs |
| `field_net_v6_cc.py` | V6_CC: a sphere that grows during training by splitting its busiest nodes (Growing-Neural-Gas-style selection, function-preserving splits, optimizer state copied to the children; optional Schedule-Free AdamW) |
| `run_overnight4.py` | overnight run 4: V6_CC (grown vs born-large, busy vs random placement, Adam+cosine vs Schedule-Free AdamW) |
| `run_overnight3.py` | overnight run 3: head-to-head vs CNN, corrupted images, small size, few data, a single modality-agnostic input, sequential MNIST (memory), with automatic verdicts |
| `run_overnight2.py` | overnight run 2: cosine LR schedule, Gabor retest, small sphere at 20 epochs |
| `test_v6_3_efficiency.py` | small sphere vs same-size MLP, field-strength scaling, Fashion-MNIST |
| `test_v6_3_nodes.py` | node-count scaling (320 to 2,560) vs a parameter-matched MLP |
| `test_v6_3_learning.py` | backprop vs truncated BPTT vs step-local learning vs direct feedback alignment |
| `test_v6_3_flow.py` | vortex flow inside the sphere |
| `test_v6_3_dims.py` | 4D / 8D / 16D spheres |
| `test_v6_3_ablation.py` | ablation of v6.3's three changes |
| `replay.py` | older replay page (10 fixed digits); superseded by `make_viewer.py` |
| `results/` | all result tables |
| `legacy/` | v1–v6.2 and other earlier versions |

Every Python file is commented line by line (in Korean).

## Run it

```bash
pip install torch torchvision        # use the CUDA command from pytorch.org for GPU
python make_viewer.py                # writes viewer.html → open it in a browser
python run_overnight2.py             # rerun the latest experiments
```

MNIST and Fashion-MNIST download automatically into `data/`.

## Help wanted

I'm an undergraduate with one consumer GPU, so I can only test small models on small datasets. If any of these interest you, issues, PRs and forks are all very welcome:

- **Stronger baselines.** A small CNN and longer training (15–20 epochs) for both the sphere and the MLP. Is the MNIST advantage real, or does it disappear?
- **The Fashion-MNIST ceiling.** Every variant lands at 85.5–86%, tied with a same-size MLP. Gabor eyes, 4/8/16-D spaces and flow did not move it. What is the real bottleneck?
- **Cheaper fields.** Field overlaps are computed for all N² pairs. A cutoff radius or a spatial index could make large spheres affordable.
- **Learning rules.** Step-local learning beats backprop-through-time at 12+ steps. e-prop or equilibrium propagation might fit the sphere even better.
- **Language.** Can a sphere that receives one token per step learn something like TinyStories? (Long-term goal.)
- **Prior work.** This looks related to RBF/kernel attention, neural fields, and HyperNEAT-style indirect encodings. Pointers are appreciated.

## Status

This is an active, solo undergraduate project. Feedback, criticism and ideas are very welcome. Please open an issue.

The code was written with help from Claude (Anthropic).
