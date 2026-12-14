<p align="center">
  <img src="docs/assets/logo.svg" alt="ActiveLoopLab Logo" width="420">
</p>

<p align="center">
  A label-efficient active learning framework featuring uncertainty sampling, Bayesian acquisition, committee disagreement, Core-Set selection, iterative model training, and reproducible annotation budget benchmarks.
</p>

> **Naming Note:** Published under `ActiveLoopLab` (`import activelooplab`, CLI `activelooplab`) to avoid colliding with the pre-existing `waybe123/ActiveLoop` GitHub repository.

---

## Architecture

```mermaid
flowchart LR
    Pool["DatasetPool (Labeled / Unlabeled / Val / Test)"] -->|"SampleView (Features Only)"| Acq["AcquisitionStrategy (Uncertainty / BALD / QBC / Core-Set / BADGE)"]
    Pool -->|"Labeled X, y"| Model["ModelAdapter (SklearnAdapter / TorchAdapter)"]
    Model -->|"Probabilities / Embeddings / MC Dropout"| Acq
    Acq -->|"Selected sample_ids"| Budget["BudgetManager"]
    Budget -->|"SimulationOracle or AnnotationManager (CSV/JSON)"| Oracle["Label Oracle"]
    Oracle -->|"Verified Labels"| Pool
    Model -->|"Val / Test Predictions"| Eval["ActiveLearningEvaluator & Calibration"]
    Eval --> Tracker["ExperimentTracker (SQLite + JSON + SHA-256)"]
```

## Key Features

- **Strict Data Leakage Prevention**: Unlabeled pool features are exposed via `SampleView` with zero label attributes; ground-truth labels for simulation are isolated in `_HiddenLabelVault` and protected by `DataLeakageError` checks against `VALIDATION`/`TEST` split querying.
- **Direct Mathematical Implementations (Zero AL Wrappers)**:
  - `RandomSampling` (uniform baseline without replacement)
  - `LeastConfidenceSampling`, `MarginSampling`, `EntropySampling` (with probability normalization & deterministic tie-breaking)
  - `MCDropoutEntropySampling` & `BALDSampling` (mutual information $H(\mathbb{E}[p]) - \mathbb{E}[H(p)]$, preserving BatchNorm running stats during stochastic dropout passes)
  - `QueryByCommittee` (vote entropy, prediction disagreement, Jensen-Shannon divergence across genuinely trained independent/bootstrap/heterogeneous committees)
  - `CoreSetSampling` (chunked greedy $k$-center over Euclidean/Cosine embeddings without $O(N^2)$ dense matrices)
  - `DiversitySampling` (uncertainty-weighted diversity + $k$-means representatives + cosine redundancy filtering)
  - `BADGESampling` (pseudo-label last-layer gradient embeddings + $k$-means++ seeding)
  - `OutlierPenalizedStrategy` ($k$-NN feature-space outlier penalties)
- **Classical ML & Optional Deep Learning**:
  - `SklearnAdapter`: `logistic_regression`, `random_forest`, `gradient_boosting`, `svc` (calibrated), `sgd_classifier`, or custom estimators.
  - `TorchAdapter` (optional `[torch]`): `MLPClassifierNet`, `SmallCNN`, `LightResNet`, CPU/CUDA execution, AMP option, OOM fallback, and `safetensors` + SHA-256 serialization (zero untrusted `pickle` auto-loading).
- **Real Workflows & Reporting**: `SimulationOracle`, offline `AnnotationManager` (CSV/JSON templates + rejection tracking), `BudgetManager`, SQLite/JSON `ExperimentTracker` with pause/resume, validation-only `TemperatureScaler`, calibration evaluation (ECE, Brier, NLL, error AUROC, risk-coverage), and static JSON/CSV/Markdown/PNG report generation.

---

## Installation

### From GitHub

```bash
# Core CPU framework (NumPy, SciPy, Pandas, Scikit-learn, Matplotlib, psutil, Safetensors)
pip install "git+https://github.com/waybe123/ActiveLoopLab.git"

# With PyTorch deep learning support
pip install "activelooplab[torch] @ git+https://github.com/waybe123/ActiveLoopLab.git"
```

### Local Development / Wheel Install

```bash
git clone https://github.com/waybe123/ActiveLoopLab.git
cd ActiveLoopLab
pip install -e ".[torch,dev]"
```

Tested on **Python 3.12.9** (Windows 11 x64, Intel Core i7-12700H, 16 GB RAM, NVIDIA GeForce RTX 3060 Laptop GPU 6 GB VRAM) and configured for **Python 3.10–3.12** in CI.

---

## Quick Start

### Python SDK

```python
from activelooplab import (
    ActiveLearner,
    EntropySampling,
    SimulationOracle,
    SklearnAdapter,
    load_benchmark_dataset,
)

dataset = load_benchmark_dataset("digits")

learner = ActiveLearner(
    model=SklearnAdapter("logistic_regression", seed=42),
    strategy=EntropySampling(),
    initial_budget=40,
    acquisition_batch_size=30,
    total_budget=340,
    seed=42,
)

learner.initialize(dataset)
result = learner.run(oracle=SimulationOracle())

print("AULC:", result.summary["aulc_accuracy"])
print("Final Test Metrics:", result.final_test_metrics)
print("Acquired Samples:", len(result.selected_samples))
```

### CLI

```bash
activelooplab --version
activelooplab inspect --dataset digits
activelooplab run --dataset digits --strategy margin --initial-budget 40 --batch-size 30 --budget 340
activelooplab benchmark --dataset digits --strategies random,least_confidence,margin,entropy,coreset,badge --initial-budget 40 --batch-size 30 --budget 340 --output-dir benchmarks/results/cli_demo
```

Available CLI subcommands: `inspect`, `initialize`, `train`, `acquire`, `annotate`, `import-labels`, `run`, `resume`, `evaluate`, `compare`, `benchmark`, `report`, `--version`.

---

## Real Benchmark Results

All experiments below were executed end-to-end on real datasets using identical train/validation/test splits, initial labeled budgets, batch sizes, and evaluation protocols across strategies. Budget-normalized **AULC** integrates the validation accuracy curve over `[initial_budget, total_budget]` via the trapezoidal rule divided by `(total_budget - initial_budget)`.

### 1. Scikit-learn Digits — LogisticRegression (3 Seeds: `42, 123, 777`, Budget `40 -> 340`, Batch `30`, 10 Rounds)

Fully supervised upper bound (`1,167` labeled training samples): **0.9667** test accuracy (**0.9665** Macro F1).

| Strategy | AULC (Acc) | Final Test Acc | Final Test Macro F1 | Samples to 0.92 | Label Efficiency vs Random | Labels Saved | ECE (Raw -> Temp Scaled) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **BADGE** | **0.9197** (±0.0138) | 0.9648 | 0.9645 | **160** | **1.5625x** | **90** | 0.0333 -> **0.0150** |
| **Margin** | 0.9177 (±0.0129) | **0.9694** | **0.9693** | **160** | **1.5625x** | **90** | 0.0349 -> 0.0185 |
| **Diversity** | 0.9112 (±0.0095) | 0.9676 | 0.9675 | **160** | **1.5625x** | **90** | 0.0282 -> 0.0208 |
| Least Confidence | 0.9100 (±0.0061) | 0.9676 | 0.9675 | 190 | 1.3158x | 60 | 0.0347 -> 0.0224 |
| Core-Set | 0.9017 (±0.0194) | 0.9556 | 0.9550 | 190 | 1.3158x | 60 | 0.0465 -> 0.0305 |
| Entropy | 0.9011 (±0.0023) | 0.9657 | 0.9656 | 190 | 1.3158x | 60 | 0.0340 -> 0.0222 |
| Random (Baseline) | 0.8867 (±0.0210) | 0.9407 | 0.9398 | 250 | 1.0000x | 0 | 0.0507 -> 0.0390 |
| QBC (Bootstrap) | 0.8640 (±0.0019) | 0.9454 | 0.9452 | 310 | 0.8065x | -60 | 0.0504 -> 0.0258 |
| BALD (Ensemble) | 0.8640 (±0.0019) | 0.9454 | 0.9452 | 310 | 0.8065x | -60 | 0.0504 -> 0.0258 |

<p align="center">
  <img src="benchmarks/results/digits_logreg/learning_curves.png" alt="Digits LogisticRegression Learning Curves" width="95%">
</p>
<p align="center">
  <img src="benchmarks/results/digits_logreg/calibration_diagrams.png" alt="Digits LogisticRegression Calibration" width="90%">
</p>

### 2. Scikit-learn Digits — PyTorch MLP on RTX 3060 CUDA (3 Seeds, Budget `40 -> 340`, Batch `30`, 10 Rounds)

Fully supervised upper bound (`1,167` samples): **0.9778** test accuracy (**0.9776** Macro F1). Peak VRAM: **16.87 MB**.

| Strategy | AULC (Acc) | Final Test Acc | Final Test Macro F1 | Samples to 0.90 | Label Efficiency vs Random | Labels Saved | ECE (Raw -> Temp Scaled) | Error AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **BADGE** | **0.9275** (±0.0083) | 0.9824 | 0.9823 | **130** | **1.4615x** | **60** | 0.0376 -> 0.0160 | 0.9844 |
| Margin | 0.9255 (±0.0130) | 0.9769 | 0.9766 | **130** | **1.4615x** | **60** | 0.0219 -> **0.0103** | 0.9692 |
| Least Confidence | 0.9233 (±0.0056) | 0.9815 | 0.9814 | **130** | **1.4615x** | **60** | 0.0235 -> 0.0150 | 0.9756 |
| **Core-Set** | 0.9214 (±0.0069) | **0.9833** | **0.9831** | **130** | **1.4615x** | **60** | 0.0268 -> 0.0148 | 0.9775 |
| Entropy | 0.9180 (±0.0036) | 0.9759 | 0.9757 | 160 | 1.1875x | 30 | 0.0233 -> 0.0130 | 0.9745 |
| MC Dropout Entropy | 0.9162 (±0.0023) | 0.9750 | 0.9747 | **130** | **1.4615x** | **60** | **0.0164** -> 0.0129 | 0.9582 |
| BALD (MC Dropout) | 0.9025 (±0.0047) | 0.9778 | 0.9775 | 160 | 1.1875x | 30 | 0.0245 -> 0.0134 | **0.9877** |
| Random (Baseline) | 0.8920 (±0.0145) | 0.9537 | 0.9530 | 190 | 1.0000x | 0 | 0.0239 -> 0.0237 | 0.9645 |

<p align="center">
  <img src="benchmarks/results/digits_mlp_cuda/learning_curves.png" alt="Digits PyTorch MLP Learning Curves" width="95%">
</p>

### 3. MNIST (4,000-Sample Pool) — PyTorch SmallCNN on RTX 3060 CUDA (2 Seeds, Budget `100 -> 700`, Batch `100`, 6 Rounds)

Fully supervised upper bound (`2,600` training samples): **0.9656** test accuracy (**0.9654** Macro F1). Peak VRAM: **136.56 MB**.

| Strategy | AULC (Acc) | Final Test Acc | Final Test Macro F1 | Samples to 0.90 | Label Efficiency vs Random | Labels Saved | ECE (Raw -> Temp Scaled) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Margin** | **0.8694** (±0.0202) | 0.9594 | 0.9593 | **300** | **1.3333x** | **100** | 0.0446 -> **0.0102** |
| **BADGE** | 0.8642 (±0.0135) | 0.9594 | 0.9593 | **300** | **1.3333x** | **100** | 0.0675 -> 0.0131 |
| Core-Set | 0.8609 (±0.0127) | 0.9594 | 0.9594 | 400 | 1.0000x | 0 | 0.0806 -> 0.0171 |
| Random (Baseline) | 0.8540 (±0.0101) | 0.9487 | 0.9486 | 400 | 1.0000x | 0 | 0.0278 -> 0.0135 |
| Entropy | 0.8426 (±0.0076) | **0.9606** | **0.9603** | 400 | 1.0000x | 0 | 0.0496 -> 0.0118 |
| BALD (MC Dropout) | 0.8326 (±0.0267) | 0.9450 | 0.9448 | 500 | 0.8000x | -100 | 0.0685 -> 0.0171 |

### 4. Scikit-learn Wine — RandomForest (3 Seeds, Budget `15 -> 75`, Batch `10`, 6 Rounds)

Fully supervised upper bound (`115` samples): **0.9907** test accuracy (**0.9914** Macro F1). **Least Confidence** achieved highest AULC (**0.9805** vs Random **0.9630**); **Entropy** and **Diversity** matched the fully supervised **0.9907** test accuracy using 75 labels.

### 5. CPU & CUDA Scaling Benchmark (`1,000` to `50,000` Unlabeled Samples)

| Backend | Pool Size | Strategy | P50 Latency (s) | P95 Latency (s) | Throughput (samples/s) | Peak RAM (MB) | Peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sklearn_cpu` | 10,000 | Entropy | 0.0037 | 0.0060 | 2,737,850.8 | 1395.98 | 0.0 |
| `sklearn_cpu` | 10,000 | Core-Set | 0.1444 | 0.1475 | 69,243.1 | 1397.21 | 0.0 |
| `sklearn_cpu` | 10,000 | BADGE | 0.3668 | 0.3689 | 27,263.5 | 1397.82 | 0.0 |
| `sklearn_cpu` | 50,000 | Entropy | 0.0252 | 0.0301 | 1,982,184.1 | 1425.51 | 0.0 |
| `sklearn_cpu` | 50,000 | Core-Set | 0.7468 | 0.7559 | 66,955.1 | 1431.62 | 0.0 |
| `sklearn_cpu` | 50,000 | BADGE | 1.8313 | 1.8839 | 27,303.5 | 1429.97 | 0.0 |
| `torch_cpu` | 10,000 | BALD (15 passes) | 0.5555 | 0.5614 | 18,002.9 | 1397.66 | 0.0 |
| `torch_cuda` | 10,000 | BALD (15 passes) | **0.2907** | **0.4030** | **34,394.6** | 1396.67 | 16.47 |
| `torch_cuda` | 10,000 | Core-Set | 0.1659 | 0.1722 | 60,280.1 | 1399.40 | 16.48 |

---

## Known Limitations

See [docs/known_limitations.md](docs/known_limitations.md) and [docs/architecture.md](docs/architecture.md) for detailed notes on calibration vs. predictive confidence, MC Dropout assumptions, negative active learning cases, and leakage isolation guarantees.

## License

MIT License — see [LICENSE](LICENSE).
