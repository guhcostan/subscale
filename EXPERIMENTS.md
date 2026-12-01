# Subscale Experiments Log

This file is Subscale's **scientific lab notebook**. Every benchmark run—whether it succeeds, breaks even, or fails—is recorded here in a standardized format backed by versioned JSON + Markdown artifacts in `results/`.

We publish **negative results** openly alongside wins. See [CONTRIBUTING.md](CONTRIBUTING.md) for the non-negotiable benchmark rules every entry must satisfy.

---

## Status Lifecycle

- **`PLANNED`** — Hypothesis and experimental protocol defined; awaiting implementation or execution.
- **`RUNNING`** — Experiment currently in progress on reference hardware.
- **`COMPLETED`** — Finished and verified with reproducible artifacts in `results/`.
- **`NEGATIVE`** — Finished cleanly, but falsified the hypothesis (e.g., worse validation loss, higher peak RAM, or unstable training). Kept permanently as a scientific record.
- **`SUPERSEDED`** — Replaced by a cleaner or corrected protocol (kept for auditability, linked to successor).

---

## Experiment Index

| ID | Phase | Title | Status | Baseline | Val Loss | `tokens/s` | Peak RAM | Wall Clock | Artifact |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| [`EXP-000`](#exp-000-dense-transformer-baseline) | Phase 2 | Dense Transformer Baseline (MLX, BF16) | `PLANNED` | — | — | — | — | — | *Pending Phase 2* |
| [`EXP-001`](#exp-001-native-bitnet-b158-vs-dense-baseline) | Phase 3 | Native BitNet b1.58 & Low-Memory Optimizers | `PLANNED` | `EXP-000` | — | — | — | — | *Pending Phase 3* |

---

## Standardized Experiment Entry Template

Copy this template when adding a new experiment:

```markdown
## EXP-XXX: <Short Descriptive Title>

- **Status:** `PLANNED` | `RUNNING` | `COMPLETED` | `NEGATIVE` | `SUPERSEDED`
- **Phase:** Phase X
- **Baseline:** `EXP-000` (or `None — Reference Baseline`)
- **Config:** `configs/<experiment>.yaml`
- **Results Artifact:** `results/<exp_id>_<run_date>.json` / `.md`
- **Commit SHA:** `<git-sha>`

### Hypothesis
Clear, falsifiable statement of what is being tested and why.

### Setup & Protocol
- **Model:** Architecture, parameter count, precision.
- **Dataset & Tokenizer:** Dataset version/slice, tokenizer, sequence length, fixed token budget.
- **Optimizer & Schedule:** Optimizer, precision of states, LR schedule, batch size, fixed seed.
- **Hardware & Software:** Exact device/chip, RAM/VRAM, OS, Python & backend version.

### Results
| Metric | Baseline (`EXP-000`) | This Experiment | Delta |
| :--- | :---: | :---: | :---: |
| Final Validation Loss | — | — | — |
| Sustained Throughput (`tokens/s`) | — | — | — |
| Peak Unified RAM / VRAM (GB) | — | — | — |
| Total Wall-Clock Time | — | — | — |
| Simulated / Real Comm Volume (if applicable) | — | — | — |

**Validation Loss Curve:** Link to versioned JSON/Markdown report in `results/` and summary checkpoints (e.g., 10%, 25%, 50%, 75%, 100% of token budget).

### Honest Takeaways & Failure Modes
What worked, what broke, unexpected bottlenecks, and what this implies for the next experiment.
```

---

## EXP-000: Dense Transformer Baseline

- **Status:** `PLANNED`
- **Phase:** Phase 2 — Reproducible Benchmark Lab
- **Baseline:** `None — Reference Baseline`
- **Config:** `configs/exp000_dense_baseline.yaml` *(to be created in Phase 2)*
- **Results Artifact:** `results/exp000_dense_baseline.json` *(pending execution)*
- **Commit SHA:** *Pending Phase 2*

### Hypothesis
A clean, modern dense causal Transformer (~15M–30M parameters) implemented in Apple MLX establishes a fast, deterministic, low-variance reference baseline on 16 GB Apple Silicon unified memory, with automated profiling reliable enough to detect real memory, throughput, and validation-loss trade-offs in all subsequent Phase 3 tracks.

### Setup & Protocol *(Planned)*
- **Model:** Pre-norm decoder-only Transformer (~15M–30M params), RoPE, RMSNorm, SwiGLU, BF16 compute.
- **Dataset & Tokenizer:** Deterministic TinyStories and/or compact FineWeb-Edu slice with a fixed tokenizer, fixed sequence length, and fixed token budget.
- **Optimizer & Schedule:** AdamW with cosine decay + linear warmup, gradient clipping, pinned random seed.
- **Hardware & Software:** Apple Silicon reference machine (e.g., Apple M1 Pro, 16 GB unified memory), macOS, Python 3.11+, Apple MLX.

### Results
| Metric | Target / Reference | Measured |
| :--- | :---: | :---: |
| Final Validation Loss | *Establish baseline* | *Pending* |
| Sustained Throughput (`tokens/s`) | *Establish baseline* | *Pending* |
| Peak Unified RAM (GB) | *Establish baseline* | *Pending* |
| Total Wall-Clock Time | *Establish baseline* | *Pending* |

### Honest Takeaways & Failure Modes
*To be recorded upon completion of Phase 2. Special attention will be paid to MLX lazy-evaluation timing pitfalls, memory-reporting accuracy (`mx.get_peak_memory` vs. OS RSS), and seed reproducibility across runs.*

---

## EXP-001: Native BitNet b1.58 vs. Dense Baseline

- **Status:** `PLANNED`
- **Phase:** Phase 3 — Experiment #1
- **Baseline:** `EXP-000`
- **Config:** `configs/exp001_bitnet_b158.yaml` *(to be created in Phase 3)*
- **Results Artifact:** `results/exp001_bitnet_b158.json` *(pending execution)*
- **Commit SHA:** *Pending Phase 3*

### Hypothesis
1. **Part A (Vanilla QAT Honest Audit):** Native BitNet b1.58 (`BitLinear` with absmean ternary weight quantization + 8-bit activation quantization + SubLN + ReLU² + STE) trained with standard FP32/BF16 master weights and AdamW will match or approach `EXP-000` validation loss on the same token budget, **but** will show realistic training-time wall-clock overhead and little or no peak-RAM savings because master weights and Adam moments remain in full precision.
2. **Part B (Low-Memory Training Attack):** Substituting low-memory optimizer variants (e.g., reduced-precision optimizer states, factored second moments, or momentum-only / memory-lean updates tuned for STE) can materially reduce **peak training unified RAM** relative to `EXP-000` without catastrophic validation-loss degradation.

### Setup & Protocol *(Planned)*
- **Model:** Matched parameter count to `EXP-000`, replacing linear projections with `BitLinear` + SubLN + ReLU² (keeping embeddings and LM head explicitly documented).
- **Dataset & Tokenizer:** Identical dataset split, tokenizer, sequence length, and token budget as `EXP-000`.
- **Optimizer & Schedule:**
  - `EXP-001a`: Standard AdamW + STE (control audit of vanilla QAT training cost).
  - `EXP-001b+`: Controlled low-memory optimizer ablations with identical token budget and fixed seeds.
- **Hardware & Software:** Same reference Apple Silicon machine and MLX version as `EXP-000`.

### Results
| Metric | Baseline (`EXP-000`) | `EXP-001a` (BitNet + AdamW) | `EXP-001b` (BitNet + Low-Mem Opt) |
| :--- | :---: | :---: | :---: |
| Final Validation Loss | *Pending* | *Pending* | *Pending* |
| Sustained Throughput (`tokens/s`) | *Pending* | *Pending* | *Pending* |
| Peak Unified RAM (GB) | *Pending* | *Pending* | *Pending* |
| Total Wall-Clock Time | *Pending* | *Pending* | *Pending* |

### Honest Takeaways & Failure Modes
*To be recorded upon completion of Phase 3 Experiment #1. Key failure modes to watch: STE gradient noise at small scale, LR sensitivity of ternary weights, quantization kernel overhead in MLX, and whether low-memory optimizers stall late-stage convergence.*
