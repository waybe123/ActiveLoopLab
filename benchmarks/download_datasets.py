"""Download and verify benchmark datasets and display license notices."""

from __future__ import annotations

import argparse
from pathlib import Path

from activelooplab.datasets import load_benchmark_dataset

DATASET_LICENSES = {
    "digits": "UCI ML / scikit-learn Digits (BSD-3-Clause wrapper; public domain / UCI optical digits).",
    "wine": "UCI ML / scikit-learn Wine (CC BY 4.0 / UCI repository).",
    "mnist": "MNIST (LeCun et al.; classic handwritten digits benchmark — verify commercial terms if redistributing).",
    "fashion_mnist": "Fashion-MNIST (Zalando SE; MIT License).",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ActiveLoopLab benchmark datasets.")
    parser.add_argument("--datasets", default="digits,wine,mnist", help="Comma-separated dataset names.")
    parser.add_argument("--data-dir", default="data_cache", help="Directory for torchvision dataset downloads.")
    args = parser.parse_args()

    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        pool = load_benchmark_dataset(name, data_dir=out_dir)
        print(
            f"[OK] {name}: samples={pool.total_samples}, shape={pool.features.shape[1:]}, "
            f"classes={pool.num_classes}, fingerprint={pool.fingerprint[:12]}"
        )
        print(f"     License: {DATASET_LICENSES.get(name.lower(), 'See upstream provider')}")


if __name__ == "__main__":
    main()
