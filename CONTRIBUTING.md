# Contributing to Subscale

Subscale welcomes ML researchers, systems engineers, kernel hackers, and skeptical builders who care about honest measurements and reproducible science.

Because our goal is to separate real training-time gains from hardware-lottery illusions, our contribution workflow is structured around **falsifiable hypotheses** and **non-negotiable benchmark rules**.

---

## 1. Proposing a New Hypothesis

Before writing a large patch or running a multi-hour experiment, open a GitHub Issue (or include this block in your PR description) using the following structure:

```markdown
### Hypothesis
A concrete, falsifiable claim and its underlying mechanism.
Example: "Replacing FP32 AdamW moments with 8-bit block-wise states in BitNet b1.58
reduces peak training unified RAM by >=25% on 16 GB Apple Silicon with <=0.03
validation loss degradation relative to EXP-000."

### Expected Win
Quantified target metric(s):
- Peak unified RAM / VRAM:
- Throughput (`tokens/s`):
- Communication volume (if distributed):
- Validation loss delta vs. baseline:

### Risk / Failure Mode
What could realistically break or disappoint?
Example: "Quantized optimizer states may amplify STE gradient noise in early steps,
causing loss spikes or slower convergence; dequantization overhead could reduce tokens/s."

### Hardware Tested
- Device / Accelerator (e.g., Apple M1 Pro 16 GB, RTX 4090 24 GB, Ryzen 9 7950X):
- OS & Backend Version (e.g., macOS 15.x, MLX 0.2x / PyTorch 2.x):
```

Clear failure-mode thinking is a signal of strong engineering, not weakness.

---

## 2. Non-Negotiable Benchmark Rules

To keep results comparable across contributors and hardware, every experiment PR submitted to [EXPERIMENTS.md](EXPERIMENTS.md) and `results/` **must** follow these rules:

1. **Matched Data & Budget:** Use the exact same dataset split, tokenizer, sequence length, and total token budget as the reference baseline (`EXP-000`)—unless the experiment explicitly isolates sequence-length or scale curves, in which case run the matched `EXP-000` control alongside it.
2. **Fixed Random Seed:** Pin and log all random seeds in the declarative config under `configs/`. Document any backend-level nondeterminism (e.g., Metal/CUDA reduction order) explicitly.
3. **Complete Telemetry:** Every run must emit the standardized versioned JSON + Markdown report in `results/` containing:
   - Exact hardware specifications (chip/GPU, total unified RAM or VRAM, OS, Python + backend version).
   - Sustained end-to-end **`tokens/s`** (including data loading and optimizer updates, excluding one-time compile/warmup steps which must be reported separately if skipped).
   - **Peak unified RAM / VRAM** observed during training.
   - **Full validation loss curve** evaluated at standardized token checkpoints (never report only the single best checkpoint).
   - **Total wall-clock time** for the run.
4. **No Silent Hyperparameter Tuning:** If you tune learning rate, warmup, weight decay, or batch size for a new method, log the exact config and note any extra tuning budget clearly.
5. **Negative Results Are First-Class Citizens:** If an experiment fails to beat `EXP-000`, slows down wall-clock time, or diverges—and the implementation and measurements are clean and reproducible—**submit it anyway**. Clean negative results are merged into [EXPERIMENTS.md](EXPERIMENTS.md) with status `NEGATIVE` so the community learns what actually fails in practice.

---

## 3. Code & Style Standards

### Environment & Tooling
- **Python:** 3.11+ (see [pyproject.toml](pyproject.toml)).
- **Formatting & Linting:** `ruff` (`ruff check src tests` and `ruff format --check src tests`).
- **Testing:** `pytest` covering core tensor/model invariants, deterministic data loading, and benchmark report schemas.

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run checks before opening a PR
ruff check src tests
ruff format --check src tests
pytest
```

### Architecture & Config Discipline
- **Declarative Configs:** Place experiment configurations in `configs/` (YAML/TOML). Avoid undocumented CLI overrides or hardcoded local file paths.
- **Backend Cleanliness:** Keep data loading (`src/subscale/data`), configuration schemas, and benchmark reporting (`src/subscale/bench`) decoupled from MLX-specific primitives so PyTorch, CUDA, ROCm, and CPU backends can share the exact same evaluation pipeline.
- **Keep `results/` Lightweight:** Commit versioned JSON telemetry summaries and Markdown reports in `results/`, never raw model checkpoints, dataset caches, or large binary dumps (see `.gitignore`).
- **Small, Focused PRs:** Prefer one well-scoped change per PR (e.g., a single module, a single backend port, or a single experiment + its report).

---

## 4. Pull Request Checklist

Before requesting review, confirm:

- [ ] Scope is clear and aligns with [ROADMAP.md](ROADMAP.md) or an approved hypothesis issue.
- [ ] `ruff check src tests`, `ruff format --check src tests`, and `pytest` pass locally.
- [ ] Any new experiment uses a declarative config in `configs/` with a fixed seed.
- [ ] If reporting results: standardized JSON + Markdown report added under `results/` and entry updated in [EXPERIMENTS.md](EXPERIMENTS.md).
- [ ] Trade-offs, hardware details, and negative findings are stated honestly.

---

## 5. License

By contributing to Subscale, you agree that your contributions will be licensed under the **[Apache License 2.0](LICENSE)**.
