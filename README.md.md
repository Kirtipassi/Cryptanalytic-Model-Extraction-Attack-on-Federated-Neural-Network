# Cryptanalytic Model-Extraction Attack on Federated Neural Networks

Implementation and extension of a **hard-label, polynomial-time neural network extraction
attack** (Carlini et al., EUROCRYPT 2025) — reproduced on a centralized CIFAR-10 classifier,
then extended into a **federated learning (FedAvg) threat model** to study whether and why
extraction difficulty changes when the target model is trained collaboratively across
clients rather than centrally.

## Problem

Model extraction attacks ask: given only black-box, hard-label query access to a trained
neural network (no gradients, no confidence scores — just the predicted class), how much of
the model's internal parameters can an attacker recover? This matters directly for deployed
ML systems, where an API that only returns predictions is often assumed to be "safe" from
parameter theft — an assumption this line of work challenges.

This project asks a further question that the original paper doesn't directly address: **does
the same attack still work when the target model was trained via federated learning**, where
model updates are aggregated (via FedAvg) across many clients holding private, possibly
non-identically-distributed data — rather than trained centrally on pooled data? Federated
learning is often assumed to offer some implicit protection since no single party has full
access to training data or a fully "clean" copy of the model at every point in training; this
project tests that assumption empirically.

## Background: how the attack works

The attack exploits the geometry of ReLU networks:
- Each ReLU neuron defines a **critical hyperplane** in input space — the boundary where the
  neuron switches from inactive to active.
- By querying the model along carefully chosen directions and observing where the predicted
  **label** flips (hard-label access only, no logits), an attacker can locate points lying
  exactly on these hyperplanes (**dual points**).
- Collecting enough dual points per neuron allows recovering that neuron's weight vector up
  to sign and scale via **SVD (singular value decomposition)** on the collected boundary
  points — this recovers the neuron's **signature**.
- The remaining sign ambiguity is resolved via **statistical sign recovery**, using Hoeffding
  confidence bounds over repeated boundary queries to determine the correct sign with high
  probability.
- Repeating this per-neuron, layer-by-layer, allows reconstructing the full network weights
  from black-box hard-label access alone — no gradients or confidence scores required.

## Approach

1. **Centralized baseline:** implemented the attack from scratch on a CIFAR-10 classifier
   (architecture: 3072 → 256 → 256 → 256 → 64 → 10), successfully extracting Layer 1 neurons
   and achieving **97.7% sign-recovery accuracy**.
2. **Federated extension:** trained the same architecture under **FedAvg** (20 clients, 100
   communication rounds) under two data-distribution regimes:
   - **IID** — data uniformly shuffled across clients
   - **Non-IID** — Dirichlet-distributed splits (α = 0.5), simulating realistic client-level
     data heterogeneity
3. **Attack re-run on federated targets:** applied the identical extraction pipeline (dual
   point search → SVD signature recovery → Hoeffding sign recovery) to the resulting FedAvg-
   trained models in both regimes.
4. **Controlled comparison:** since both IID and Non-IID federated settings produced similar
   extraction accuracy despite differing data heterogeneity, the experiment isolates
   **FedAvg's parameter-averaging dynamics** — not data heterogeneity — as the likely cause of
   any accuracy change, by holding the attack methodology fixed and varying only the training
   regime.

## Results

| Setting | Sign-recovery accuracy |
|---|---|
| Centralized | **97.7%** |
| Federated — IID | **~71%** |
| Federated — Non-IID (Dirichlet α=0.5) | **~71%** |

The near-identical accuracy between IID and Non-IID federated settings, despite very
different data distributions, points to **FedAvg's iterative weight-averaging across client
updates** — rather than data heterogeneity — as the primary factor degrading extraction
accuracy in the federated setting. Averaging blurs the sharp decision boundaries the attack
relies on, making dual-point localization noisier.

## Research positioning

Before settling on the federated extension, several other directions were investigated and
explicitly ruled out as already covered in prior published work (2026): CNN, RNN, and GNN
architecture extensions, and PReLU activation extensions. Two directions were identified as
comparatively open:
- **Mixed ReLU / Leaky ReLU within the same layer** — a narrower, citable architectural gap
- **Federated learning, client-level local model extraction** — attacking an individual
  client's local model update rather than the globally aggregated model, which this project
  did not pursue but flags as a natural next step (see Limitations)

## Repo structure

```
.
├── notebooks/              # attack implementation, centralized + federated experiments
├── src/                     # standalone attack pipeline (dual-point search, SVD, sign recovery)
├── figures/                 # Manim/Blender visualizations of dual points, hyperplanes, SVD recovery
├── report.pdf               # full write-up
├── slides.pdf                # presentation deck
└── requirements.txt
```

*(Adjust the above to match your actual folder layout before publishing.)*

## How to reproduce

1. `pip install -r requirements.txt`
2. Run the centralized baseline notebook first to reproduce the 97.7% sign-recovery result.
3. Run the federated training notebook to produce the FedAvg-trained IID and Non-IID models
   (20 clients, 100 rounds each).
4. Run the extraction attack notebook against each trained model to reproduce the
   before/after (centralized vs. federated) comparison above.

## Limitations & next steps

- Extraction was demonstrated on Layer 1; extending signature and sign recovery through
  deeper layers compounds noise and is a natural robustness test.
- The federated-vs-centralized comparison isolates FedAvg averaging as the likely cause of
  degraded extraction accuracy, but doesn't yet mechanistically decompose *how much* of the
  drop comes from which communication round(s) — a round-by-round extraction-accuracy curve
  would strengthen this claim.
- **Client-level local model extraction** (attacking an individual client's update before
  aggregation, rather than the global aggregated model) is a plausible open direction this
  project did not pursue, flagged above as a citable gap.
- This is a reproduction and extension of a peer-reviewed attack (Carlini et al., EUROCRYPT
  2025); please review the original paper's ethical considerations regarding responsible
  disclosure before applying this attack to any production system you do not own.

## Reference

Carlini, N. et al. "Polynomial Time Cryptanalytic Extraction of Neural Network Models."
EUROCRYPT 2025.
