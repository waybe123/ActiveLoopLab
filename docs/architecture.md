# ActiveLoopLab Architecture & Data Leakage Prevention

## Unlabeled Feature Access vs. Hidden Label Access

ActiveLoopLab enforces a strict separation between **unlabeled feature inspection** and **hidden ground-truth label retrieval**:

1. `DatasetPool.get_unlabeled_data()` returns a `SampleView(sample_ids, features, metadata)` object. It contains zero label attributes.
2. When ground-truth labels are supplied for simulation benchmarking (`hide_labels=True`), `DatasetPool` moves them into `_HiddenLabelVault`, an isolated internal store inaccessible to `AcquisitionStrategy` implementations.
3. Only an explicit `Oracle.query(pool, sample_ids)` call (e.g., `SimulationOracle`) reveals labels—and `DatasetPool._reveal_from_oracle` raises `DataLeakageError` if any requested sample ID belongs to `VALIDATION`, `TEST`, `LABELED`, or `REJECTED`.
4. Feature scalers (`StandardScaler`), PCA projections (`FeatureEmbeddingEngine`), and `TemperatureScaler` calibration parameters are fitted strictly on permitted `LABELED` training or `VALIDATION` splits—never on the held-out `TEST` split.
5. `BADGESampling` computes last-layer gradient embeddings using model **pseudo-labels** $\hat{y} = \arg\max_c p(y=c|x)$, never ground-truth labels.
