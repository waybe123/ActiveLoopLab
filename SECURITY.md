# Security Policy

## Local-First Privacy Guarantees

ActiveLoopLab operates strictly locally:
- **Zero telemetry**: No usage analytics, crash reports, or external network calls are made during training, acquisition, evaluation, or CLI execution.
- **No automatic dataset transmission**: User datasets, annotations, and model checkpoints remain local.
- **Safe model serialization**: Neural network weights and linear model parameters are serialized using `safetensors` and JSON manifests verified by SHA-256 checksums. Untrusted `pickle` checkpoints are never auto-loaded.
- **Data leakage guards**: `DatasetPool` isolates hidden ground-truth labels inside `_HiddenLabelVault` and restricts oracle queries to explicit `UNLABELED` / `PENDING_ANNOTATION` sample IDs, raising `DataLeakageError` if validation or test splits are queried.

## Reporting a Vulnerability

Please open a private security advisory or issue at `https://github.com/waybe123/ActiveLoopLab/security` with reproduction steps and affected versions.
