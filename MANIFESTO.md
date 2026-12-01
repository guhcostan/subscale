# The Subscale Manifesto

> **Inference is consumption. Training is agency.**

Over the last three years, open-source AI has achieved something remarkable: anyone with a laptop can now run surprisingly capable language models locally via 4-bit quantization (`llama.cpp`, MLX) or ternary inference kernels (`bitnet.cpp`). That progress is real, and it matters.

Yet it has also created an illusion. When people celebrate running a 7B or 70B checkpoint on a MacBook, they often call it "democratized AI." It is not. It is democratized *playback*. The ability to **train** capable foundation models—to decide their data distributions, inductive biases, languages, values, and architectural trajectories—remains concentrated inside a handful of institutions capable of financing multi-thousand-GPU clusters linked by InfiniBand.

Subscale exists to work on the harder, less glamorous side of the problem: **democratizing training itself**, by systematically researching and benchmarking training-time efficiency on accessible consumer hardware.

---

## 1. The Scaling Laws Trap

Empirical scaling laws—most prominently Kaplan et al. (2020) and Hoffmann et al. / Chinchilla (2022)—transformed language modeling into a quantitative discipline. By modeling cross-entropy loss as a power law in parameter count $N$, dataset tokens $D$, and compute budget $C$, they gave frontier labs a reliable compass.

But every optimization problem depends on its constraint set. Classical scaling laws were formulated for a very specific hardware regime:

- **Primary bottleneck:** aggregate datacenter FLOPs ($C \approx 6ND$).
- **Implicit assumptions:** homogeneous HBM-backed accelerators, abundant per-node memory (80+ GB per chip), high-radix NVLink/InfiniBand fabrics supporting synchronous all-reduce every step, and dense FP16/BF16 matrix multiplication pipelines.

When you move outside a hyperscaler datacenter—onto a 16 GB Apple Silicon laptop, a workstation with a single consumer GPU, a commodity CPU, or a volunteer mesh connected over 50–300 Mbps residential links—those assumptions collapse:

1. **Memory capacity and bandwidth dominate before FLOPs.** Optimizer states, master weights, and activation checkpoints—not raw multiply-accumulate counts—determine what fits in 16 GB of unified memory.
2. **Communication latency and bandwidth dominate distributed scale.** Synchronous data-parallel all-reduce becomes unusable across wide-area networks long before compute saturates.
3. **Theoretical FLOPs hide real systems cost.** An algorithm that halves theoretical FLOPs while tripling memory traffic or stalling on uncoalesced kernels is slower on real hardware.

Optimizing loss per hyperscaler FLOP is not the same problem as optimizing **loss per gigabyte of consumer RAM, per wall-clock second on unified memory, or per megabyte sent over a WAN**. Subscale operates in that second optimization regime—the **sub-scale regime**.

---

## 2. The Hardware Lottery

In her 2020 essay *The Hardware Lottery*, Sara Hooker argued that research ideas frequently win not because they are mathematically superior in the abstract, but because they happen to match the hardware and software stack available at the moment.

The modern pre-training stack—dense BF16/FP16 Transformers trained with AdamW and synchronous all-reduce—is the canonical winner of the GPU-cluster lottery:

- Dense attention and FFN projections map cleanly onto GPU tensor cores.
- Backpropagation through deep residual stacks is well supported by mature autograd compilers and high-bandwidth HBM.
- Synchronous gradient averaging works effortlessly when every worker sits on the same optical fabric.

This does not mean dense Transformers are bad; they are an extraordinary engineering achievement. It means we should stop mistaking **hardware-aligned incumbency** for **physical inevitability**.

When the target hardware shifts to unified-memory SoCs (like Apple Silicon), commodity CPUs, or loosely coupled peer-to-peer networks, different algorithmic properties suddenly become decisive:

- **Sub-bit weights (`{-1, 0, +1}`)** trade floating-point multipliers for additions and drastically compress weight footprints.
- **Low-communication outer optimizers (DiLoCo / Streaming DiLoCo)** trade frequent synchronous gradient exchange for rare, overlapped pseudo-gradient updates.
- **Sub-quadratic sequence models (SSMs / RWKV-style recurrences)** bound memory growth with sequence length instead of paying quadratic attention costs.

Subscale does not reject Transformers out of ideology; in fact, our very first deliverable is a rock-solid dense Transformer baseline. Instead, we deliberately explore algorithmic designs matched to *accessible* hardware rather than hyperscaler hardware.

---

## 3. The Inference vs. Training Mirage

A recurring trap in efficient-ML discourse is conflating **inference efficiency** with **training efficiency**. Nowhere is this clearer than in 1.58-bit language models:

- At **inference**, BitNet b1.58 is already a proven breakthrough. Microsoft's BitNet b1.58 2B4T demonstrated that native ternary models can match comparable FP16 models while running at remarkable speeds on CPUs via `bitnet.cpp`.
- At **training**, however, standard BitNet b1.58 is **not yet truly 1.58-bit**. Quantization-Aware Training (QAT) using the Straight-Through Estimator (STE) still holds FP32/BF16 shadow (master) weights and full-precision Adam first and second moments in memory, while adding quantization/dequantization work on every forward and backward pass. In practice, naive QAT often consumes *as much or more* memory and wall-clock time during training than the dense model it aims to replace.

A similar honesty check applies across the rest of the field:

- **Low-communication distributed training (DiLoCo, Streaming DiLoCo, OpenDiLoCo, INTELLECT-1 10B)** *has* crossed the proof-of-concept threshold: ~100× communication reduction with competitive convergence is real and reproducible. The open systems challenge is making it composable with memory-compressed models and heterogeneous consumer nodes.
- **Backpropagation alternatives and alternative learning objectives** (Forward-Forward, Local Learning / LoPT, NoProp, JEPA) address real structural bottlenecks of end-to-end backprop (activation storage, backward locking), **but none of them currently match standard autoregressive backprop perplexity at scale**. Pretending otherwise wastes everyone's time. They deserve controlled, falsifiable experiments *after* a rigorous benchmark baseline exists—not breathless hype before one.

Naming these gaps plainly is not pessimism. It is the prerequisite for solving them.

---

## 4. Subscale's Five Engineering Principles

Every pull request, experiment design, and benchmark report in this repository is governed by five non-negotiable principles:

### 1. Reproducible Baselines First
No architectural idea, quantization trick, or optimizer modification is meaningful in isolation. Before claiming any improvement, we build and lock down a clean, modern dense Transformer baseline (`EXP-000`) with deterministic data splits, fixed seeds, and declarative configurations. Every subsequent experiment is evaluated head-to-head against that baseline on the exact same token budget.

### 2. Measure Wall-Clock and Peak RAM, Not Just FLOPs
Theoretical FLOP counts and parameter-compression ratios routinely mislead on real machines. Every Subscale experiment must report empirical hardware telemetry:
- **`tokens/s`** (end-to-end training throughput, including data loading and optimizer step)
- **Peak unified RAM / VRAM** (actual resident/allocated peak, not back-of-the-envelope weight math)
- **Full validation loss curve** across the token budget (not cherry-picked checkpoints)
- **Total wall-clock time** and exact hardware/software versions

### 3. Publish Negative Results Openly
Most ambitious efficiency ideas fail on the first attempt—STE variance stalls convergence, low-precision optimizer states diverge, custom kernels lose to vendor GEMMs, or infrequent outer syncs hurt generalization. In Subscale, a clean, reproducible **negative result** is a first-class scientific contribution. We merge negative results into [EXPERIMENTS.md](EXPERIMENTS.md) with the same rigor as breakthroughs so the community maps the terrain accurately instead of repeating dead ends.

### 4. Consumer Hardware as a First-Class Target
Accessible hardware is not a stripped-down toy version of a datacenter; it is our primary research platform. We start with **Apple Silicon unified memory** (e.g., M1 Pro 16 GB via Apple MLX) because millions of developers and researchers already own these machines, while maintaining clean module boundaries so contributors can bring **PyTorch, CUDA, ROCm, and CPU** backends into the same benchmark suite.

### 5. Composable Research Axes: `Sub-Bit × Low-Comm`
Single-axis optimizations hit diminishing returns quickly. Shrinking model weights alone does not let 16 laptops collaborate over home broadband; reducing communication alone does not let a 16 GB laptop hold a larger model and optimizer state in memory. Subscale's north-star thesis is **composability**—specifically intersecting **native sub-bit training** with **low-communication decentralized optimization** (compressed, infrequent pseudo-gradients across consumer devices), plus memory-lean backbones where they earn their keep empirically.

---

## Join the Lab

Subscale is built for ML researchers, systems programmers, and skeptical engineers who prefer falsifiable hypotheses and clean profiler traces over hype cycles.

- Read **[ROADMAP.md](ROADMAP.md)** to see the exact sequence of phases and exit criteria.
- Inspect **[EXPERIMENTS.md](EXPERIMENTS.md)** to see how we log every run.
- Read **[CONTRIBUTING.md](CONTRIBUTING.md)** to propose a hypothesis or help build the Phase 2 benchmark lab.
