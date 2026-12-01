# Subscale

**Open-source AI research and systems engineering for training capable language models in the sub-scale regime: sub-bit weights, sub-quadratic architectures, and sub-cluster distributed optimization.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/phase-1%20foundation-informational.svg)](ROADMAP.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

---

## Why Subscale Exists

Modern open-source AI has made **inference** accessible on laptops, phones, and commodity CPUs. **Training** remains locked inside billion-dollar GPU clusters built around HBM bandwidth, FP16/BF16 tensor cores, and InfiniBand all-reduce fabrics.

Subscale challenges the assumption that capable language model training is exclusively a datacenter problem. Instead of asking *"how do we scale dense Transformers across 10,000 H100s?"*, we ask:

> **What architectures, numerical representations, optimizers, and synchronization protocols maximize validation loss reduction per gigabyte of unified RAM, per second of consumer wall-clock time, and per megabyte of wide-area network bandwidth?**

Our initial reference lab targets **Apple Silicon** (e.g., Apple M1 Pro, 16 GB unified memory) via **[Apple MLX](https://github.com/ml-explore/mlx)**, with clean abstractions separating data pipelines, experiment configs, and benchmark telemetry from backend kernels so contributors can plug in **PyTorch, CUDA, ROCm, and CPU** backends cleanly.

For the full technical argument—covering scaling laws, Sara Hooker's Hardware Lottery, and the inference-vs.-training mirage—read the **[Manifesto](MANIFESTO.md)**.

---

## Research Pillars

Subscale is organized around three composable axes, framed honestly against the current state of the art:

### 1. Sub-Bit Training (`BitNet b1.58` & Beyond)
- **What is proven:** Ternary / 1.58-bit weights (`{-1, 0, +1}`) are proven at inference scale. Models such as Microsoft's BitNet b1.58 2B4T match FP16 models in their size class while enabling dramatic inference speedups and memory reductions via kernels like `bitnet.cpp`.
- **The honest gap:** Standard BitNet training is **still not truly 1.58-bit**. Quantization-Aware Training (QAT) with Straight-Through Estimators (STE) maintains full-precision FP32/BF16 master weights and Adam optimizer states, while adding forward/backward quantization overhead.
- **Subscale's focus:** First measure the true training-time memory and wall-clock overhead of native `BitLinear` + SubLN + ReLU² + STE against a matched dense baseline; then systematically attack **training-time** RAM and throughput through low-memory optimizer variants and reduced-precision master/state representations.

### 2. Low-Communication Decentralized Training (`DiLoCo` / `Streaming DiLoCo`)
- **What is proven:** DeepMind's DiLoCo and Streaming DiLoCo, along with Prime Intellect's OpenDiLoCo and INTELLECT-1 (10B), demonstrate that infrequent or overlapped outer-optimizer pseudo-gradient synchronizations can cut inter-node communication bandwidth by roughly **~100×** compared to synchronous data-parallel all-reduce.
- **Subscale's focus:** Simulate multi-worker DiLoCo and Streaming DiLoCo locally under controlled token budgets before scaling across heterogeneous consumer nodes.
- **Signature thesis — Sub-Bit × Low-Comm:** Combine native 1.58-bit models with compressed, infrequent pseudo-gradient synchronization so consumer laptops and workstations can train collaboratively over residential internet connections.

### 3. Memory-Efficient Architectures & Learning Rules
- **Pragmatic track (sub-quadratic backbones):** Evaluate sub-quadratic sequence models (SSM/Mamba-style and RWKV-style architectures) against the exact same dense Transformer baseline, focusing on activation memory, context-length scaling, and wall-clock `tokens/s` on unified memory.
- **Exploratory track (backprop alternatives & latent objectives):** Nascent alternatives to end-to-end backpropagation—such as Forward-Forward, Local Learning (e.g., LoPT), NoProp, and latent-space prediction (JEPA)—offer compelling long-term memory properties, **but do not yet match standard autoregressive pre-training perplexity at scale**. Subscale treats them honestly: they belong in controlled later tracks only after the reproducible benchmark harness is locked down.

---

## Current Status & First Experiments

Subscale is currently in **Phase 1 (Foundation & Research Protocol)**. Phase 2 implements the reproducible benchmark lab and runs `EXP-000` to establish the reference baseline against which every subsequent claim is measured.

| ID | Phase | Experiment | Status | Val Loss | `tokens/s` | Peak RAM | Report |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `EXP-000` | Phase 2 | Dense Transformer Baseline (15M–30M, RoPE, RMSNorm, SwiGLU, BF16, MLX) | `PLANNED` | — | — | — | [EXPERIMENTS.md](EXPERIMENTS.md#exp-000-dense-transformer-baseline) |
| `EXP-001` | Phase 3 | Native BitNet b1.58 (`BitLinear` + SubLN + ReLU² + STE) & Low-Memory Optimizers | `PLANNED` | — | — | — | [EXPERIMENTS.md](EXPERIMENTS.md#exp-001-native-bitnet-b158-vs-dense-baseline) |
| `EXP-002` | Phase 3 | Simulated Multi-Worker DiLoCo / Streaming DiLoCo & Sub-Bit × Low-Comm | `PLANNED` | — | — | — | [ROADMAP.md](ROADMAP.md#experiment-2-exp-002--diloco--streaming-diloco--sub-bit--low-comm) |
| `EXP-003` | Phase 3 | Sub-Quadratic Sequence Backbones (SSM/RWKV-style) & Activation Memory | `PLANNED` | — | — | — | [ROADMAP.md](ROADMAP.md#experiment-3-exp-003--sub-quadratic-backbones--controlled-local-learning) |

> **Benchmark discipline:** Every experiment—positive or negative—is logged in [EXPERIMENTS.md](EXPERIMENTS.md) with identical dataset splits, fixed seeds, full validation loss curves, `tokens/s`, peak unified RAM/VRAM, wall-clock time, and hardware specifications.

---

## Repository Structure

```text
subscale/
├── README.md                 # Project overview and quickstart
├── MANIFESTO.md              # Technical thesis, literature framing, and 5 engineering principles
├── ROADMAP.md                # Phased research plan, hypotheses, metrics, and exit criteria
├── EXPERIMENTS.md            # Scientific lab notebook and standardized result log
├── CONTRIBUTING.md           # Hypothesis proposals, benchmark rules, and code standards
├── LICENSE                   # Apache License 2.0
├── pyproject.toml            # Python 3.11+ package, optional MLX/dev extras, ruff & pytest config
├── configs/                  # Declarative experiment configurations (Phase 2+)
├── results/                  # Versioned benchmark JSON & Markdown reports (tracked in git)
├── scripts/                  # Training, profiling, and dataset preparation entrypoints (Phase 2+)
├── src/
│   └── subscale/
│       ├── __init__.py       # Package metadata (__version__)
│       ├── data/             # Dataset preparation, tokenization, deterministic splits
│       ├── models/           # Dense baseline, BitNet b1.58, sub-quadratic backbones
│       ├── training/         # Training loops, low-memory optimizers, DiLoCo sync
│       └── bench/            # Hardware telemetry, throughput/RAM profiler, report emitters
└── tests/
    └── test_smoke.py         # Package scaffold smoke tests
```

---

## Quickstart

Phase 1 provides the lightweight package scaffold (`pyproject.toml` + `src/subscale`). The reproducible training and profiling harness will land in **Phase 2** (`scripts/` and `configs/`).

### Local Development Setup (Python 3.11+)

```bash
git clone https://github.com/guhcostan/subscale.git
cd subscale

python3 -m venv .venv
source .venv/bin/activate

# Install editable package with dev tools (and Apple MLX on Apple Silicon)
pip install -e ".[mlx,dev]"

# Or without MLX (CPU / contributor setup)
# pip install -e ".[dev]"

# Verify installation and run smoke tests
pytest
ruff check src tests
```

Once Phase 2 lands, running the reference baseline (`EXP-000`) and emitting a versioned JSON + Markdown report under `results/` will be a single reproducible command driven by a declarative config in `configs/`.

---

## Documentation

- **[MANIFESTO.md](MANIFESTO.md)** — Why scaling laws and the Hardware Lottery obscure sub-scale training, and the 5 principles governing this lab.
- **[ROADMAP.md](ROADMAP.md)** — Concrete execution plan from Phase 1 foundation through Phase 4 community distributed runs.
- **[EXPERIMENTS.md](EXPERIMENTS.md)** — Lab notebook format and planned/completed experiment records.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — How to propose a hypothesis, contribute backends or experiments, and meet our benchmark standards.

---

## License

Subscale is open-source software licensed under the **[Apache License 2.0](LICENSE)**.
