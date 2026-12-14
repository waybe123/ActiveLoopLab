# Contributing to ActiveLoopLab

Thank you for your interest in contributing to ActiveLoopLab!

## Development Setup

```bash
git clone https://github.com/waybe123/ActiveLoopLab.git
cd ActiveLoopLab
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Verification Checks

Before opening a pull request, ensure linting and tests pass:

```bash
ruff check src tests benchmarks examples
pytest -v --cov=activelooplab --cov-report=term-missing
```

## Guidelines

- Keep all source code, docstrings, and documentation in English.
- Implement acquisition algorithms directly using NumPy/SciPy/PyTorch primitives rather than wrapping external AL libraries.
- Include deterministic, hand-calculable unit tests for any new scoring or selection logic.
- Preserve strict separation between unlabeled feature views and hidden ground-truth labels.
