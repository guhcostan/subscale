# Research & Engineering Roadmap

Subscale follows a strict, hypothesis-driven progression: **lock down the measurement apparatus first, then test one major axis at a time against the exact same baseline, then compose the winning axes.**

Each phase below specifies its **hypothesis**, **deliverables**, **target metrics**, and **"done means" exit criteria**.

---

## Overview

```text
Phase 1: Foundation & Research Protocol (Current)
   └── Phase 2: Reproducible Benchmark Lab (EXP-000 Dense Baseline on MLX)
          └── Phase 3: Core Research Tracks
                 ├── Exp #1 (EXP-001): Native BitNet b1.58 & Training-Time Memory
                 ├── Exp #2 (EXP-002): DiLoCo / Streaming DiLoCo & Sub-Bit × Low-Comm
                 └── Exp #3+ (EXP-003+): Sub-Quadratic Backbones & Controlled Local Learning
                        └── Phase 4: Community Distributed Runs (Heterogeneous Consumer Nodes)
```

---

## Phase 1 — Foundation & Research Protocol *(Current)*

**Objective:** Establish Subscale's scientific identity, zero-hype technical framing, contribution rules, standardized experiment log format, and lightweight Python package scaffold.

### Deliverables
- Repository documentation: [README.md](README.md), [MANIFESTO.md](MANIFESTO.md), [ROADMAP.md](ROADMAP.md), [EXPERIMENTS.md](EXPERIMENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md).
- Apache-2.0 [LICENSE](LICENSE), clean `.gitignore`, and Python 3.11+ [pyproject.toml](pyproject.toml).
- Clean package skeleton (`src/subscale/{data,models,training,bench}`, `configs/`, `scripts/`, `results/`, `tests/`).

### Done Means
- All core documentation is internally consistent, technically rigorous, and free of unsubstantiated claims.
- Package imports and smoke tests pass cleanly with zero heavy runtime dependencies required for Phase 1.
- Foundation is committed and pushed to `main`.

---

## Phase 2 — Reproducible Benchmark Lab *(Next)*

**Objective:** Build a clean, automated, single-command training and profiling harness on Apple Silicon (**Apple MLX**), structured so additional backends (PyTorch/CUDA/CPU) can be implemented behind clean interfaces.

### Reference Baseline Specification (`EXP-000`)
- **Architecture:** Modern dense causal Transformer (~15M–30M parameters) with RoPE, RMSNorm, SwiGLU, tied or untied embeddings explicitly documented, trained in BF16.
- **Data:** Deterministic, versioned split of **TinyStories** and/or a compact **FineWeb-Edu** slice with a fixed tokenizer and fixed token budget.
- **Reference Hardware:** Apple Silicon (e.g., Apple M1 Pro, 16 GB unified memory).

### Deliverables
- `src/subscale/data/`: Deterministic dataset download/caching, tokenization, and fixed train/val split loader.
- `src/subscale/models/`: Clean dense Transformer baseline implementation + backend-neutral config schema.
- `src/subscale/training/`: Reproducible training loop with fixed seeds, cosine LR schedule, gradient clipping, and checkpointing.
- `src/subscale/bench/`: Automated profiler capturing `tokens/s`, peak unified RAM/VRAM, wall-clock time, hardware/software metadata, and validation loss curves, emitting versioned **JSON + Markdown** reports into `results/`.
- `configs/` & `scripts/`: Declarative config and CLI entrypoint to reproduce `EXP-000` end-to-end.
- Completed `EXP-000` entry in [EXPERIMENTS.md](EXPERIMENTS.md).

### Target Metrics to Establish (Baseline Reference)
- Validation loss curve (at regular token intervals across the full budget).
- Sustained end-to-end `tokens/s`.
- Peak unified memory footprint (GB).
- Total wall-clock time to complete the fixed token budget.

### Done Means
- Running the `EXP-000` script twice with the same seed on the reference machine produces consistent loss curves and valid JSON + Markdown artifacts in `results/`.
- Unit and integration tests cover tokenization splits, forward/backward shapes, checkpoint resumption, and report schema validation.
- `EXP-000` is recorded in [EXPERIMENTS.md](EXPERIMENTS.md) with reproducible config and hardware metadata.

---

## Phase 3 — Core Research Experiments

Every Phase 3 experiment runs on the **exact same dataset split, tokenizer, and token budget** as `EXP-000`.

### Experiment #1 (`EXP-001`) — Native BitNet b1.58 Training & Memory Cost

**Hypothesis:**
1. *Honest Baseline Check:* Native BitNet b1.58 (`BitLinear` with absmean ternary weight quantization + 8-bit absmax activation quantization + SubLN + ReLU² + STE) trained with standard FP32/BF16 master weights and AdamW will initially incur measurable wall-clock overhead and little or no peak-RAM reduction compared to `EXP-000`.
2. *Optimization Target:* Replacing standard full-precision AdamW states (and/or testing low-precision optimizer states, factored moments, or SGD-like low-memory variants tailored to STE) can materially shrink **training-time peak RAM** on 16 GB Apple Silicon while keeping validation loss competitive with `EXP-000`.

**Deliverables:**
- `BitLinear`, SubLN, and ReLU² modules in `src/subscale/models/`.
- Controlled head-to-head run (`EXP-001a`: standard QAT + AdamW) quantifying honest training-time overhead vs. `EXP-000`.
- Low-memory optimizer ablations (`EXP-001b+`) targeting peak training RAM reduction.
- Versioned JSON + Markdown reports in `results/` and full analysis (including negative results) in [EXPERIMENTS.md](EXPERIMENTS.md).

**Target Metrics:**
- Validation loss delta vs. `EXP-000` at equal token budget.
- Peak unified RAM delta (%) vs. `EXP-000` during training.
- Wall-clock `tokens/s` ratio vs. `EXP-000` (explicitly isolating quantization overhead).

**Done Means:**
- Both the vanilla BitNet QAT cost profile and at least two memory-saving optimizer variants are benchmarked cleanly and logged in [EXPERIMENTS.md](EXPERIMENTS.md), regardless of whether they beat the dense baseline.

---

### Experiment #2 (`EXP-002`) — DiLoCo / Streaming DiLoCo & `Sub-Bit × Low-Comm`

**Hypothesis:**
1. Local multi-worker simulation of **DiLoCo** (infrequent outer Nesterov momentum over worker pseudo-gradients every $H$ local steps) and **Streaming DiLoCo** (overlapping per-layer/chunk syncs) can reduce simulated communication volume by ~50×–100× with minimal validation loss penalty relative to matched single-worker or frequent-sync baselines.
2. **Signature Subscale Thesis (`Sub-Bit × Low-Comm`):** Combining native 1.58-bit models (`EXP-001`) with compressed pseudo-gradient synchronization (`EXP-002`) yields a viable training regime whose memory footprint *and* network bandwidth both fit consumer laptops on home internet connections.

**Deliverables:**
- Local simulated $K$-worker DiLoCo and Streaming DiLoCo harness in `src/subscale/training/`.
- Ablations over worker count $K$, local step horizon $H$, outer learning rate/momentum, and pseudo-gradient compression (e.g., FP16/INT8/top-k/quantized deltas).
- Joint `BitNet b1.58 + DiLoCo` experiment comparing validation loss, simulated bytes transferred per token, and memory per worker.

**Target Metrics:**
- Validation loss vs. total tokens processed across workers (compared against compute-matched `EXP-000` and `EXP-001`).
- Total simulated communication volume (MB transferred per 100M tokens) and effective bandwidth requirement (Mbps).
- Convergence stability across sync intervals $H \in \{50, 100, 250, 500\}$.

**Done Means:**
- Reproducible multi-worker DiLoCo simulation runs on a single consumer machine, emits communication-volume telemetry alongside loss curves, and clearly documents where `Sub-Bit × Low-Comm` works and where it breaks.

---

### Experiment #3+ (`EXP-003+`) — Sub-Quadratic Backbones & Controlled Local Learning

**Hypothesis:**
1. *Pragmatic Track:* Sub-quadratic sequence backbones (SSM/Mamba-style and/or RWKV-style) can reduce activation-memory scaling and maintain throughput at longer context lengths on 16 GB unified memory compared to `EXP-000`.
2. *Exploratory Track:* Targeted activation-memory reduction techniques and controlled backprop-alternative experiments (e.g., block-wise local learning / LoPT, NoProp, Forward-Forward, or JEPA-style latent objectives) can be rigorously evaluated for memory-vs.-perplexity trade-offs without moving the goalposts.

**Deliverables:**
- At least one clean sub-quadratic backbone implemented and benchmarked across multiple sequence lengths (`512`, `1024`, `2048`, `4096`) against `EXP-000`.
- Controlled exploratory benchmark(s) on activation-memory reduction or local learning rules, honestly reporting the exact perplexity gap vs. end-to-end backprop.

**Target Metrics:**
- Peak unified RAM scaling vs. sequence length $L$.
- Sustained `tokens/s` vs. sequence length $L$.
- Validation loss at matched parameter count and token budget.

**Done Means:**
- Head-to-head context-scaling curves (RAM, `tokens/s`, validation loss) are published in `results/` and [EXPERIMENTS.md](EXPERIMENTS.md), with clear documentation of trade-offs.

---

## Phase 4 — Community Distributed Runs

**Objective:** Move from local simulation to real multi-machine decentralized training across heterogeneous consumer hardware contributed by the community.

### Hypothesis
A heterogeneous pool of consumer machines (Apple Silicon MLX nodes + PyTorch/CUDA/CPU nodes) running Subscale's `Sub-Bit × Low-Comm` protocol over residential internet can collaboratively train a reproducible open checkpoint with verifiable per-node telemetry and graceful tolerance for peers joining or dropping.

### Deliverables
- Multi-backend parity: PyTorch (CUDA/MPS/CPU) backend validated against the MLX reference baseline on `EXP-000`.
- Lightweight peer/coordinator synchronization layer for real WAN Streaming DiLoCo runs (with authentication, checkpoint verification, and drop-in/drop-out resilience).
- Community runbook, live/archived telemetry reports, and open weights + training logs for the first community-trained Subscale model.

### Target Metrics
- Effective multi-node throughput scaling efficiency over real WAN links (<100 Mbps upstream per peer).
- Recovery and convergence stability under simulated or real peer churn.
- End-to-end validation loss parity with local baseline curves.

### Done Means
- At least one end-to-end community distributed training run completes across multiple independent consumer devices, with full reproducible configs, telemetry reports, and open checkpoints published under Apache-2.0.
