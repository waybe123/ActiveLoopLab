"""Quickstart Python SDK example for ActiveLoopLab."""

from activelooplab import (
    ActiveLearner,
    EntropySampling,
    SimulationOracle,
    SklearnAdapter,
    load_benchmark_dataset,
)


def main() -> None:
    dataset = load_benchmark_dataset("digits")
    learner = ActiveLearner(
        model=SklearnAdapter("logistic_regression", seed=42),
        strategy=EntropySampling(),
        initial_budget=60,
        acquisition_batch_size=30,
        total_budget=300,
        seed=42,
    )
    learner.initialize(dataset)
    result = learner.run(oracle=SimulationOracle())

    print("Summary:", result.summary)
    print("Final test metrics:", result.final_test_metrics)
    print("Selected sample count:", len(result.selected_samples))


if __name__ == "__main__":
    main()
