# Changelog

All notable changes to ActiveLoopLab will be documented in this file.

## [1.0.0] - 2026-12-14

### Added
- **Dataset Engine & Leakage Isolation (`activelooplab.datasets`)**:
  - Loaders for CSV, JSON, JSONL, NumPy `.npz`, Pandas DataFrames, local image directories, PyTorch Datasets, and custom adapters.
  - Pool lifecycle states (`LABELED`, `UNLABELED`, `VALIDATION`, `TEST`, `PENDING_ANNOTATION`, `REJECTED`), SHA-256 dataset fingerprinting, exact duplicate detection, and `_HiddenLabelVault` isolation raising `DataLeakageError` on unauthorized split queries.
  - Controlled synthetic datasets (`overlapping_boundaries`, `clustered`, `redundant`, `imbalanced`, `outlier`) and real benchmark loaders (`digits`, `wine`, `breast_cancer`, `mnist`, `fashion_mnist`).
- **Acquisition Strategies (`activelooplab.acquisition`)**:
  - Implemented mathematically from scratch: `RandomSampling`, `LeastConfidenceSampling`, `MarginSampling`, `EntropySampling`, `MCDropoutEntropySampling`, `BALDSampling`, `QueryByCommittee`, `CoreSetSampling` (chunked greedy k-center), `DiversitySampling`, `BADGESampling`, and `OutlierPenalizedStrategy`.
- **Model Adapters & Embeddings (`activelooplab.models`, `activelooplab.embeddings`)**:
  - `SklearnAdapter` (`logistic_regression`, `random_forest`, `gradient_boosting`, `svc`, `sgd_classifier`) and optional PyTorch `TorchAdapter` (`MLPClassifierNet`, `SmallCNN`, `LightResNet`) with CPU/CUDA execution, controlled BatchNorm-safe MC Dropout, and `safetensors` + SHA-256 serialization.
  - `CommitteeEnsemble` supporting independent initialization, bootstrap resampling, and heterogeneous committees.
  - `FeatureEmbeddingEngine` with bounded LRU caching and automatic invalidation on model updates.
- **Active Learning Loop, Oracle, Budget, Tracking & Evaluation**:
  - `ActiveLearner` iterative loop (`scratch`, `warm_start`, `incremental` retraining, validation early stopping, pause/resume checkpoints).
  - `SimulationOracle`, human-in-the-loop `AnnotationManager` (CSV/JSON templates), `BudgetManager`, SQLite/JSON `ExperimentTracker`, `ActiveLearningEvaluator`, validation-fitted `TemperatureScaler`, calibration metrics (ECE, Brier, NLL, error AUROC, risk-coverage), and static report generation (JSON/CSV/Markdown/PNG).
- **CLI (`activelooplab`)**:
  - Subcommands: `inspect`, `initialize`, `train`, `acquire`, `annotate`, `import-labels`, `run`, `resume`, `evaluate`, `compare`, `benchmark`, `report`, and `--version`.
