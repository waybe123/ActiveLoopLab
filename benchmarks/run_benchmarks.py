"""Reproducible real-world ML, Deep Learning (CPU & CUDA), calibration, and scaling benchmarks."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from activelooplab import (
    TORCH_AVAILABLE,
    ActiveLearner,
    BADGESampling,
    BALDSampling,
    CoreSetSampling,
    DatasetPool,
    DiversitySampling,
    EntropySampling,
    LeastConfidenceSampling,
    MarginSampling,
    MCDropoutEntropySampling,
    QueryByCommittee,
    RandomSampling,
    SampleState,
    SimulationOracle,
    SklearnAdapter,
    TemperatureScaler,
    TorchAdapter,
    compute_label_efficiency,
    detect_hardware,
    evaluate_predictions,
    evaluate_uncertainty_calibration,
    generate_benchmark_reports,
    load_benchmark_dataset,
)
from activelooplab.datasets import make_clustered_dataset
from activelooplab.hardware import get_peak_vram_mb, get_process_rss_mb, reset_peak_vram


def make_strategy(name: str, seed: int):
    if name == "random":
        return RandomSampling(seed=seed)
    if name == "least_confidence":
        return LeastConfidenceSampling()
    if name == "margin":
        return MarginSampling()
    if name == "entropy":
        return EntropySampling()
    if name == "coreset":
        return CoreSetSampling(metric="euclidean")
    if name == "diversity":
        return DiversitySampling(mode="uncertainty_diversity", uncertainty_weight=0.5)
    if name == "qbc":
        return QueryByCommittee(n_members=4, committee_mode="bootstrap")
    if name == "bald":
        return BALDSampling(n_passes=15, committee_size=4)
    if name == "mc_dropout":
        return MCDropoutEntropySampling(n_passes=15)
    if name == "badge":
        return BADGESampling()
    raise ValueError(f"Unknown strategy {name}")


def measure_fully_supervised(pool_loader, model_factory, seed: int) -> dict[str, Any]:
    pool: DatasetPool = pool_loader()
    pool.split_train_val_test(val_size=0.15, test_size=0.20, seed=seed)
    train_ids = pool.ids_in_state(SampleState.UNLABELED)
    pool.seed_initial_labeled_pool(n_initial=len(train_ids), seed=seed)
    _, X_tr, y_tr = pool.get_labeled_data()
    _, X_val, y_val = pool.get_evaluation_data(SampleState.VALIDATION)
    _, X_te, y_te = pool.get_evaluation_data(SampleState.TEST)

    model = model_factory(seed)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr, validation_data=(X_val, y_val), seed=seed)
    train_s = time.perf_counter() - t0
    metrics = evaluate_predictions(y_te, model.predict(X_te), model.predict_proba(X_te))
    return {
        "train_samples": len(X_tr),
        "train_duration_s": round(train_s, 4),
        "test_metrics": metrics,
    }


def run_multiseed_experiment(
    name: str,
    pool_loader,
    model_factory,
    strategies: list[str],
    seeds: list[int],
    initial_budget: int,
    batch_size: int,
    total_budget: int,
    target_acc: float,
    output_dir: Path,
) -> dict[str, Any]:
    per_strategy_runs: dict[str, list[Any]] = defaultdict(list)
    supervised_runs = [measure_fully_supervised(pool_loader, model_factory, seed=s) for s in seeds]
    sup_acc = float(np.mean([r["test_metrics"]["accuracy"] for r in supervised_runs]))
    sup_f1 = float(np.mean([r["test_metrics"]["macro_f1"] for r in supervised_runs]))

    for strat in strategies:
        for seed in seeds:
            pool: DatasetPool = pool_loader()
            model = model_factory(seed)
            strategy = make_strategy(strat, seed=seed)
            learner = ActiveLearner(
                model=model,
                strategy=strategy,
                initial_budget=initial_budget,
                acquisition_batch_size=batch_size,
                total_budget=total_budget,
                seed=seed,
            )
            learner.initialize(pool, val_size=0.15, test_size=0.20, stratified_init=False)
            res = learner.run(oracle=SimulationOracle())

            # Validation-fitted TemperatureScaler evaluation on held-out test set
            _, X_val, y_val = pool.get_evaluation_data(SampleState.VALIDATION)
            _, X_te, y_te = pool.get_evaluation_data(SampleState.TEST)
            val_proba = model.predict_proba(X_val)
            te_proba = model.predict_proba(X_te)
            scaler = TemperatureScaler()
            temp = scaler.fit(y_val, val_proba)
            cal_after = evaluate_uncertainty_calibration(y_te, scaler.transform_proba(te_proba))

            per_strategy_runs[strat].append(
                {
                    "seed": seed,
                    "result": res,
                    "temp": temp,
                    "cal_after": cal_after,
                }
            )

    # Aggregate across seeds
    mean_curves: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []
    cal_map: dict[str, dict[str, Any]] = {}

    for strat, runs in per_strategy_runs.items():
        n_rounds = min(len(r["result"].learning_curve) for r in runs)
        agg_curve: list[dict[str, Any]] = []
        for idx in range(n_rounds):
            agg_curve.append(
                {
                    "round_index": idx,
                    "labeled_count": runs[0]["result"].learning_curve[idx]["labeled_count"],
                    "accuracy": round(float(np.mean([r["result"].learning_curve[idx]["accuracy"] for r in runs])), 6),
                    "macro_f1": round(float(np.mean([r["result"].learning_curve[idx]["macro_f1"] for r in runs])), 6),
                }
            )
        mean_curves[strat] = agg_curve
        cal_map[strat] = runs[0]["result"].calibration_metrics or {}

        summary_rows.append(
            {
                "strategy": strat,
                "aulc_accuracy": round(float(np.mean([r["result"].summary["aulc_accuracy"] for r in runs])), 4),
                "aulc_accuracy_std": round(float(np.std([r["result"].summary["aulc_accuracy"] for r in runs])), 4),
                "aulc_macro_f1": round(float(np.mean([r["result"].summary["aulc_macro_f1"] for r in runs])), 4),
                "final_val_accuracy": round(float(np.mean([r["result"].summary["final_score"] for r in runs])), 4),
                "final_test_accuracy": round(
                    float(np.mean([r["result"].final_test_metrics["accuracy"] for r in runs])), 4
                ),
                "final_test_macro_f1": round(
                    float(np.mean([r["result"].final_test_metrics["macro_f1"] for r in runs])), 4
                ),
                "ece_raw": round(float(np.mean([r["result"].calibration_metrics["ece"] for r in runs])), 4),
                "ece_temp_scaled": round(float(np.mean([r["cal_after"]["ece"] for r in runs])), 4),
                "brier_score": round(float(np.mean([r["result"].calibration_metrics["brier_score"] for r in runs])), 4),
                "error_auroc": round(
                    float(
                        np.mean(
                            [
                                r["result"].calibration_metrics["error_detection_auroc"]
                                for r in runs
                                if r["result"].calibration_metrics["error_detection_auroc"] is not None
                            ]
                        )
                    ),
                    4,
                ),
                "total_train_duration_s": round(
                    float(np.mean([r["result"].summary["total_train_duration_s"] for r in runs])), 4
                ),
                "total_acquisition_duration_s": round(
                    float(np.mean([r["result"].summary["total_acquisition_duration_s"] for r in runs])), 4
                ),
                "peak_ram_mb": round(float(np.max([r["result"].peak_ram_mb for r in runs])), 2),
                "peak_vram_mb": round(float(np.max([r["result"].peak_vram_mb for r in runs])), 2),
            }
        )

    # Label efficiency vs random baseline at shared target accuracy
    if "random" in mean_curves:
        bc = [r["labeled_count"] for r in mean_curves["random"]]
        bs = [r["accuracy"] for r in mean_curves["random"]]
        for row in summary_rows:
            sc = [r["labeled_count"] for r in mean_curves[row["strategy"]]]
            ss = [r["accuracy"] for r in mean_curves[row["strategy"]]]
            eff = compute_label_efficiency(sc, ss, bc, bs, target_score=target_acc)
            row["target_acc"] = target_acc
            row["samples_to_target"] = eff["strategy_samples"]
            row["label_efficiency_vs_random"] = eff["efficiency_ratio"]
            row["label_savings_vs_random"] = eff["label_savings"]

    # PCA scatter of acquired samples on seed[0] for best non-random strategy
    pca_payload = None
    best_non_rand = [r for r in summary_rows if r["strategy"] != "random"]
    if best_non_rand:
        best_strat = max(best_non_rand, key=lambda r: r["aulc_accuracy"])["strategy"]
        run0 = per_strategy_runs[best_strat][0]["result"]
        pool0 = pool_loader()
        sel_set = set(run0.selected_samples)
        sel_mask = np.array([sid in sel_set for sid in pool0.sample_ids], dtype=bool)
        pca_payload = {"X_all": pool0.features, "selected_mask": sel_mask}

    generate_benchmark_reports(
        strategy_curves=mean_curves,
        summary_rows=summary_rows,
        output_dir=output_dir,
        title=name,
        calibration_by_strategy=cal_map,
        pca_samples=pca_payload,
    )

    return {
        "experiment": name,
        "seeds": seeds,
        "initial_budget": initial_budget,
        "batch_size": batch_size,
        "total_budget": total_budget,
        "fully_supervised": {
            "train_samples": supervised_runs[0]["train_samples"],
            "mean_test_accuracy": round(sup_acc, 4),
            "mean_test_macro_f1": round(sup_f1, 4),
            "mean_train_duration_s": round(float(np.mean([r["train_duration_s"] for r in supervised_runs])), 4),
        },
        "strategies": summary_rows,
        "learning_curves": mean_curves,
    }


def run_scaling_benchmark(output_dir: Path) -> list[dict[str, Any]]:
    """Measure acquisition throughput, P50/P95 latency, RAM and VRAM across 1k-50k pool sizes."""
    sizes = [1_000, 5_000, 10_000, 50_000]
    strats = ["random", "least_confidence", "margin", "entropy", "coreset", "badge"]
    rows: list[dict[str, Any]] = []

    hw = detect_hardware()
    devices = ["cpu"] + (["cuda"] if hw.cuda_available and TORCH_AVAILABLE else [])

    for n_pool in sizes:
        pool = make_clustered_dataset(n_samples=n_pool + 200, n_features=32, centers=5, seed=42)
        pool.seed_initial_labeled_pool(n_initial=200, seed=42, stratified=True)
        _, X_lab, y_lab = pool.get_labeled_data()
        unlabeled = pool.get_unlabeled_data()

        sk_model = SklearnAdapter("logistic_regression", seed=42)
        sk_model.fit(X_lab, y_lab)

        for strat_name in strats:
            latencies: list[float] = []
            last_res = None
            for r in range(3):
                strat = make_strategy(strat_name, seed=42 + r)
                t0 = time.perf_counter()
                last_res = strat.select(unlabeled, sk_model, batch_size=50, labeled_features=X_lab, labeled_labels=y_lab, seed=42 + r)
                latencies.append(time.perf_counter() - t0)
            p50 = float(np.percentile(latencies, 50))
            p95 = float(np.percentile(latencies, 95))
            rows.append(
                {
                    "backend": "sklearn_cpu",
                    "pool_size": n_pool,
                    "strategy": strat_name,
                    "scoring_duration_s": round(last_res.scoring_duration_s, 4),
                    "selection_duration_s": round(last_res.selection_duration_s, 4),
                    "p50_latency_s": round(p50, 4),
                    "p95_latency_s": round(p95, 4),
                    "samples_per_sec": round(n_pool / max(p50, 1e-6), 1),
                    "peak_ram_mb": get_process_rss_mb(),
                    "peak_vram_mb": 0.0,
                }
            )

        if TORCH_AVAILABLE and TorchAdapter is not None and n_pool <= 10_000:
            for dev in devices:
                torch_model = TorchAdapter(architecture="mlp", hidden_dims=(64, 32), epochs=5, batch_size=64, device=dev, seed=42)
                torch_model.fit(X_lab, y_lab)
                for strat_name in ["entropy", "bald", "coreset"]:
                    reset_peak_vram(dev)
                    latencies = []
                    for r in range(3):
                        strat = make_strategy(strat_name, seed=42 + r)
                        t0 = time.perf_counter()
                        last_res = strat.select(unlabeled, torch_model, batch_size=50, labeled_features=X_lab, labeled_labels=y_lab, seed=42 + r)
                        latencies.append(time.perf_counter() - t0)
                    p50 = float(np.percentile(latencies, 50))
                    p95 = float(np.percentile(latencies, 95))
                    rows.append(
                        {
                            "backend": f"torch_{dev}",
                            "pool_size": n_pool,
                            "strategy": strat_name,
                            "scoring_duration_s": round(last_res.scoring_duration_s, 4),
                            "selection_duration_s": round(last_res.selection_duration_s, 4),
                            "p50_latency_s": round(p50, 4),
                            "p95_latency_s": round(p95, 4),
                            "samples_per_sec": round(n_pool / max(p50, 1e-6), 1),
                            "peak_ram_mb": get_process_rss_mb(),
                            "peak_vram_mb": get_peak_vram_mb(dev),
                        }
                    )

    pd.DataFrame(rows).to_csv(output_dir / "scaling_benchmark.csv", index=False)
    (output_dir / "scaling_benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all ActiveLoopLab real benchmarks.")
    parser.add_argument("--output-dir", default="benchmarks/results")
    parser.add_argument("--data-dir", default="D:/activelooplab_tmp/datasets")
    parser.add_argument("--include-mnist", action="store_true")
    args = parser.parse_args()

    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware()

    all_summaries: dict[str, Any] = {
        "hardware": hw.to_dict(),
        "experiments": {},
    }

    # 1. Digits (Classical ML - LogisticRegression, 3 seeds)
    digits_ml = run_multiseed_experiment(
        name="Digits — LogisticRegression (3 Seeds)",
        pool_loader=lambda: load_benchmark_dataset("digits"),
        model_factory=lambda s: SklearnAdapter("logistic_regression", seed=s),
        strategies=["random", "least_confidence", "margin", "entropy", "coreset", "diversity", "qbc", "bald", "badge"],
        seeds=[42, 123, 777],
        initial_budget=40,
        batch_size=30,
        total_budget=340,
        target_acc=0.92,
        output_dir=root / "digits_logreg",
    )
    all_summaries["experiments"]["digits_logreg"] = digits_ml

    # 2. Wine (Classical ML - RandomForest, 3 seeds)
    wine_rf = run_multiseed_experiment(
        name="Wine — RandomForest (3 Seeds)",
        pool_loader=lambda: load_benchmark_dataset("wine"),
        model_factory=lambda s: SklearnAdapter("random_forest", model_params={"n_estimators": 80}, seed=s),
        strategies=["random", "least_confidence", "margin", "entropy", "coreset", "diversity", "qbc", "bald"],
        seeds=[42, 123, 777],
        initial_budget=15,
        batch_size=10,
        total_budget=75,
        target_acc=0.92,
        output_dir=root / "wine_rf",
    )
    all_summaries["experiments"]["wine_rf"] = wine_rf

    # 3. Digits (Deep Learning - PyTorch MLP on GPU if available, else CPU, 3 seeds)
    if TORCH_AVAILABLE and TorchAdapter is not None:
        dl_device = "cuda" if hw.cuda_available else "cpu"
        digits_mlp = run_multiseed_experiment(
            name=f"Digits — PyTorch MLP ({dl_device.upper()}, 3 Seeds)",
            pool_loader=lambda: load_benchmark_dataset("digits"),
            model_factory=lambda s: TorchAdapter(
                architecture="mlp",
                hidden_dims=(128, 64),
                dropout=0.25,
                epochs=25,
                batch_size=32,
                lr=3e-3,
                device=dl_device,
                seed=s,
            ),
            strategies=["random", "least_confidence", "margin", "entropy", "coreset", "bald", "mc_dropout", "badge"],
            seeds=[42, 123, 777],
            initial_budget=40,
            batch_size=30,
            total_budget=340,
            target_acc=0.90,
            output_dir=root / f"digits_mlp_{dl_device}",
        )
        all_summaries["experiments"][f"digits_mlp_{dl_device}"] = digits_mlp

        # Optional MNIST SmallCNN experiment on a clean 4000-sample subset
        if args.include_mnist:
            mnist_cnn = run_multiseed_experiment(
                name=f"MNIST (4k) — PyTorch SmallCNN ({dl_device.upper()})",
                pool_loader=lambda: load_benchmark_dataset(
                    "mnist", data_dir=args.data_dir, max_samples=4000, seed=42
                ),
                model_factory=lambda s: TorchAdapter(
                    architecture="small_cnn",
                    in_channels=1,
                    dropout=0.25,
                    epochs=12,
                    batch_size=64,
                    lr=2e-3,
                    device=dl_device,
                    seed=s,
                ),
                strategies=["random", "entropy", "margin", "coreset", "bald", "badge"],
                seeds=[42, 123],
                initial_budget=100,
                batch_size=100,
                total_budget=700,
                target_acc=0.90,
                output_dir=root / f"mnist_small_cnn_{dl_device}",
            )
            all_summaries["experiments"][f"mnist_small_cnn_{dl_device}"] = mnist_cnn

    # 4. Scaling benchmark (1k, 5k, 10k, 50k)
    scaling = run_scaling_benchmark(root)
    all_summaries["scaling"] = scaling

    summary_file = root / "all_benchmarks.json"
    summary_file.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"All benchmarks completed! Summary written to {summary_file}")


if __name__ == "__main__":
    main()
