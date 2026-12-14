"""Command-line interface for ActiveLoopLab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from activelooplab._version import __version__
from activelooplab.acquisition import (
    AcquisitionStrategy,
    BADGESampling,
    BALDSampling,
    CoreSetSampling,
    DiversitySampling,
    EntropySampling,
    LeastConfidenceSampling,
    MarginSampling,
    MCDropoutEntropySampling,
    QueryByCommittee,
    RandomSampling,
)
from activelooplab.datasets import (
    DatasetPool,
    SampleState,
    load_benchmark_dataset,
    load_csv,
    load_json,
    load_jsonl,
    load_npz,
)
from activelooplab.evaluation import (
    ActiveLearningEvaluator,
    compute_label_efficiency,
    evaluate_predictions,
    generate_benchmark_reports,
)
from activelooplab.hardware import detect_hardware
from activelooplab.loop import ActiveLearner
from activelooplab.models import TORCH_AVAILABLE, ModelAdapter, SklearnAdapter, TorchAdapter
from activelooplab.oracle import AnnotationManager, SimulationOracle
from activelooplab.tracking import ExperimentTracker


def build_strategy(name: str, seed: int = 42) -> AcquisitionStrategy:
    key = name.strip().lower()
    if key == "random":
        return RandomSampling(seed=seed)
    if key in {"least_confidence", "lc"}:
        return LeastConfidenceSampling()
    if key == "margin":
        return MarginSampling()
    if key == "entropy":
        return EntropySampling()
    if key == "coreset":
        return CoreSetSampling()
    if key == "diversity":
        return DiversitySampling()
    if key == "qbc":
        return QueryByCommittee()
    if key == "bald":
        return BALDSampling()
    if key == "mc_dropout":
        return MCDropoutEntropySampling()
    if key == "badge":
        return BADGESampling()
    raise ValueError(f"Unknown strategy '{name}'.")


def build_model(name: str, seed: int = 42, epochs: int = 20) -> ModelAdapter:
    key = name.strip().lower()
    if key in SklearnAdapter.SUPPORTED_PRESETS:
        return SklearnAdapter(key, seed=seed)
    if key in {"mlp", "small_cnn", "light_resnet"}:
        if not TORCH_AVAILABLE or TorchAdapter is None:
            raise RuntimeError("PyTorch is not installed; install activelooplab[torch].")
        return TorchAdapter(architecture=key, epochs=epochs, seed=seed)
    raise ValueError(f"Unknown model '{name}'.")


def load_dataset_from_arg(dataset_arg: str, label_col: str = "label", data_dir: str | None = None) -> DatasetPool:
    p = Path(dataset_arg)
    if p.is_file():
        suf = p.suffix.lower()
        if suf == ".csv":
            return load_csv(p, label_col=label_col)
        if suf == ".json":
            return load_json(p, label_col=label_col)
        if suf == ".jsonl":
            return load_jsonl(p, label_col=label_col)
        if suf == ".npz":
            return load_npz(p)
    return load_benchmark_dataset(dataset_arg, data_dir=data_dir)


def _cmd_inspect(args: argparse.Namespace) -> int:
    pool = load_dataset_from_arg(args.dataset, data_dir=args.data_dir)
    hw = detect_hardware()
    dups = pool.detect_duplicates()
    payload = {
        "dataset": args.dataset,
        "fingerprint": pool.fingerprint,
        "total_samples": pool.total_samples,
        "feature_shape": list(pool.features.shape[1:]),
        "num_classes": pool.num_classes,
        "state_counts": pool.state_counts(),
        "exact_duplicate_pairs": len(dups),
        "hardware": hw.to_dict(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_initialize(args: argparse.Namespace) -> int:
    pool = load_dataset_from_arg(args.dataset, data_dir=args.data_dir)
    model = build_model(args.model, seed=args.seed)
    strategy = build_strategy(args.strategy, seed=args.seed)
    learner = ActiveLearner(
        model=model,
        strategy=strategy,
        initial_budget=args.initial_budget,
        acquisition_batch_size=args.batch_size,
        total_budget=args.budget,
        seed=args.seed,
        tracker_dir=args.run_dir,
    )
    initial_ids = learner.initialize(pool, val_size=args.val_size, test_size=args.test_size)
    learner.save_checkpoint()
    print(
        json.dumps(
            {
                "experiment_id": learner.experiment_id,
                "initial_labeled": len(initial_ids),
                "state_counts": pool.state_counts(),
            },
            indent=2,
        )
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    pool = load_dataset_from_arg(args.dataset, data_dir=args.data_dir)
    model = build_model(args.model, seed=args.seed)
    strategy = build_strategy("entropy", seed=args.seed)
    learner = ActiveLearner.resume(args.run_dir, pool, model, strategy)
    _, X_val, y_val = pool.get_evaluation_data(SampleState.VALIDATION)
    metrics = evaluate_predictions(y_val, learner.model.predict(X_val), learner.model.predict_proba(X_val))
    out_dir = Path(args.run_dir) / "saved_model"
    checksums = (
        learner.model.save(out_dir)
        if args.model in {"logistic_regression", "sgd_classifier", "mlp", "small_cnn", "light_resnet"}
        else {}
    )
    print(json.dumps({"validation_metrics": metrics, "saved_checksums": checksums}, indent=2))
    return 0


def _cmd_acquire(args: argparse.Namespace) -> int:
    pool = load_dataset_from_arg(args.dataset, data_dir=args.data_dir)
    model = build_model(args.model, seed=args.seed)
    strategy = build_strategy(args.strategy, seed=args.seed)
    learner = ActiveLearner.resume(args.run_dir, pool, model, strategy)
    unlabeled = pool.get_unlabeled_data()
    _, X_lab, y_lab = pool.get_labeled_data()
    res = strategy.select(
        unlabeled,
        learner.model,
        batch_size=args.batch_size,
        labeled_features=X_lab,
        labeled_labels=y_lab,
        seed=args.seed,
    )
    out_file = Path(args.run_dir) / "last_acquired.json"
    out_file.write_text(json.dumps({"selected_ids": res.selected_ids, "scores": res.selected_scores}, indent=2), encoding="utf-8")
    print(json.dumps({"selected_count": len(res.selected_ids), "selected_ids": res.selected_ids, "output": str(out_file)}, indent=2))
    return 0


def _cmd_annotate(args: argparse.Namespace) -> int:
    pool = load_dataset_from_arg(args.dataset, data_dir=args.data_dir)
    model = build_model(args.model, seed=args.seed)
    strategy = build_strategy(args.strategy, seed=args.seed)
    learner = ActiveLearner.resume(args.run_dir, pool, model, strategy)
    unlabeled = pool.get_unlabeled_data()
    _, X_lab, y_lab = pool.get_labeled_data()
    res = strategy.select(
        unlabeled,
        learner.model,
        batch_size=args.batch_size,
        labeled_features=X_lab,
        labeled_labels=y_lab,
        seed=args.seed,
    )
    mgr = AnnotationManager(Path(args.run_dir) / "annotations")
    written = mgr.export_batch(pool, res.selected_ids, round_index=learner.round_index + 1, formats=("csv", "json"))
    learner.save_checkpoint()
    print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
    return 0


def _cmd_import_labels(args: argparse.Namespace) -> int:
    pool = load_dataset_from_arg(args.dataset, data_dir=args.data_dir)
    model = build_model(args.model, seed=args.seed)
    strategy = build_strategy("entropy", seed=args.seed)
    learner = ActiveLearner.resume(args.run_dir, pool, model, strategy)
    mgr = AnnotationManager(Path(args.run_dir) / "annotations")
    summary = mgr.import_annotations(pool, args.file)
    learner.save_checkpoint()
    print(json.dumps(summary, indent=2))
    return 0


def _run_single_strategy(
    dataset_name: str,
    strategy_name: str,
    model_name: str,
    initial_budget: int,
    batch_size: int,
    total_budget: int,
    seed: int,
    run_dir: str | None,
    data_dir: str | None,
) -> dict[str, Any]:
    pool = load_dataset_from_arg(dataset_name, data_dir=data_dir)
    model = build_model(model_name, seed=seed)
    strategy = build_strategy(strategy_name, seed=seed)
    learner = ActiveLearner(
        model=model,
        strategy=strategy,
        initial_budget=initial_budget,
        acquisition_batch_size=batch_size,
        total_budget=total_budget,
        seed=seed,
        tracker_dir=run_dir,
    )
    learner.initialize(pool)
    oracle = SimulationOracle()
    res = learner.run(oracle=oracle)
    return {
        "strategy": strategy_name,
        "learning_curve": res.learning_curve,
        "summary": res.summary,
        "final_test_metrics": res.final_test_metrics,
        "calibration": res.calibration_metrics,
        "peak_ram_mb": res.peak_ram_mb,
        "peak_vram_mb": res.peak_vram_mb,
    }


def _cmd_run(args: argparse.Namespace) -> int:
    out = _run_single_strategy(
        dataset_name=args.dataset,
        strategy_name=args.strategy,
        model_name=args.model,
        initial_budget=args.initial_budget,
        batch_size=args.batch_size,
        total_budget=args.budget,
        seed=args.seed,
        run_dir=args.run_dir,
        data_dir=args.data_dir,
    )
    print(
        json.dumps(
            {
                "strategy": out["strategy"],
                "summary": out["summary"],
                "final_test_metrics": out["final_test_metrics"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    pool = load_dataset_from_arg(args.dataset, data_dir=args.data_dir)
    model = build_model(args.model, seed=args.seed)
    strategy = build_strategy(args.strategy, seed=args.seed)
    learner = ActiveLearner.resume(args.run_dir, pool, model, strategy)
    res = learner.run(oracle=SimulationOracle(), max_rounds=args.max_rounds)
    print(
        json.dumps(
            {
                "experiment_id": res.experiment_id,
                "summary": res.summary,
                "final_test_metrics": res.final_test_metrics,
            },
            indent=2,
        )
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    tracker = ExperimentTracker(args.run_dir)
    state = tracker.load_checkpoint()
    summary = ActiveLearningEvaluator.summarize_curve(state["learning_curve"])
    print(json.dumps({"experiment_id": state["experiment_id"], "summary": summary}, indent=2))
    return 0


def _cmd_compare_or_benchmark(args: argparse.Namespace) -> int:
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    curves: dict[str, list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    cal_map: dict[str, dict[str, Any]] = {}

    for strat in strategies:
        res = _run_single_strategy(
            dataset_name=args.dataset,
            strategy_name=strat,
            model_name=args.model,
            initial_budget=args.initial_budget,
            batch_size=args.batch_size,
            total_budget=args.budget,
            seed=args.seed,
            run_dir=None,
            data_dir=args.data_dir,
        )
        curves[strat] = res["learning_curve"]
        row = {
            "strategy": strat,
            "aulc_accuracy": res["summary"]["aulc_accuracy"],
            "aulc_macro_f1": res["summary"]["aulc_macro_f1"],
            "final_val_accuracy": res["summary"]["final_score"],
            "final_test_accuracy": res["final_test_metrics"]["accuracy"] if res["final_test_metrics"] else None,
            "final_test_macro_f1": res["final_test_metrics"]["macro_f1"] if res["final_test_metrics"] else None,
            "total_train_duration_s": res["summary"]["total_train_duration_s"],
            "total_acquisition_duration_s": res["summary"]["total_acquisition_duration_s"],
            "peak_ram_mb": res["peak_ram_mb"],
            "peak_vram_mb": res["peak_vram_mb"],
        }
        rows.append(row)
        if res["calibration"]:
            cal_map[strat] = res["calibration"]

    if "random" in curves:
        base_c = [r["labeled_count"] for r in curves["random"]]
        base_s = [r["accuracy"] for r in curves["random"]]
        target = min(0.90, max(base_s))
        for row in rows:
            sc = [r["labeled_count"] for r in curves[row["strategy"]]]
            ss = [r["accuracy"] for r in curves[row["strategy"]]]
            eff = compute_label_efficiency(sc, ss, base_c, base_s, target_score=target)
            row["label_efficiency_vs_random"] = eff["efficiency_ratio"]

    if args.output_dir:
        generate_benchmark_reports(
            strategy_curves=curves,
            summary_rows=rows,
            output_dir=args.output_dir,
            title=f"ActiveLoopLab Benchmark ({args.dataset} / {args.model})",
            calibration_by_strategy=cal_map,
        )

    print(json.dumps({"dataset": args.dataset, "model": args.model, "results": rows}, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    src = Path(args.input_json)
    payload = json.loads(src.read_text(encoding="utf-8"))
    artifacts = generate_benchmark_reports(
        strategy_curves=payload["learning_curves"],
        summary_rows=payload["strategies"],
        output_dir=args.output_dir,
        title=payload.get("title", "ActiveLoopLab Report"),
        calibration_by_strategy=payload.get("calibration"),
    )
    print(json.dumps({k: str(v) for k, v in artifacts.items()}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="activelooplab",
        description="ActiveLoopLab: Label-efficient active learning SDK & benchmark CLI.",
    )
    parser.add_argument("--version", action="version", version=f"activelooplab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect dataset statistics and hardware capabilities.")
    p_ins.add_argument("--dataset", required=True)
    p_ins.add_argument("--data-dir", default=None)
    p_ins.set_defaults(func=_cmd_inspect)

    p_init = sub.add_parser("initialize", help="Initialize an active learning experiment checkpoint.")
    p_init.add_argument("--dataset", required=True)
    p_init.add_argument("--model", default="logistic_regression")
    p_init.add_argument("--strategy", default="entropy")
    p_init.add_argument("--initial-budget", type=int, default=40)
    p_init.add_argument("--batch-size", type=int, default=20)
    p_init.add_argument("--budget", type=int, default=200)
    p_init.add_argument("--val-size", type=float, default=0.15)
    p_init.add_argument("--test-size", type=float, default=0.20)
    p_init.add_argument("--seed", type=int, default=42)
    p_init.add_argument("--run-dir", default="activelooplab_run")
    p_init.add_argument("--data-dir", default=None)
    p_init.set_defaults(func=_cmd_initialize)

    p_tr = sub.add_parser("train", help="Evaluate or save model from an initialized run directory.")
    p_tr.add_argument("--dataset", required=True)
    p_tr.add_argument("--model", default="logistic_regression")
    p_tr.add_argument("--run-dir", required=True)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--data-dir", default=None)
    p_tr.set_defaults(func=_cmd_train)

    p_acq = sub.add_parser("acquire", help="Select next batch of unlabeled samples.")
    p_acq.add_argument("--dataset", required=True)
    p_acq.add_argument("--model", default="logistic_regression")
    p_acq.add_argument("--strategy", default="entropy")
    p_acq.add_argument("--batch-size", type=int, default=20)
    p_acq.add_argument("--run-dir", required=True)
    p_acq.add_argument("--seed", type=int, default=42)
    p_acq.add_argument("--data-dir", default=None)
    p_acq.set_defaults(func=_cmd_acquire)

    p_ann = sub.add_parser("annotate", help="Export selected samples to CSV/JSON annotation templates.")
    p_ann.add_argument("--dataset", required=True)
    p_ann.add_argument("--model", default="logistic_regression")
    p_ann.add_argument("--strategy", default="entropy")
    p_ann.add_argument("--batch-size", type=int, default=20)
    p_ann.add_argument("--run-dir", required=True)
    p_ann.add_argument("--seed", type=int, default=42)
    p_ann.add_argument("--data-dir", default=None)
    p_ann.set_defaults(func=_cmd_annotate)

    p_imp = sub.add_parser("import-labels", help="Import completed human annotations into pool.")
    p_imp.add_argument("--dataset", required=True)
    p_imp.add_argument("--model", default="logistic_regression")
    p_imp.add_argument("--run-dir", required=True)
    p_imp.add_argument("--file", required=True)
    p_imp.add_argument("--seed", type=int, default=42)
    p_imp.add_argument("--data-dir", default=None)
    p_imp.set_defaults(func=_cmd_import_labels)

    p_run = sub.add_parser("run", help="Run a single active learning experiment.")
    p_run.add_argument("--dataset", required=True)
    p_run.add_argument("--model", default="logistic_regression")
    p_run.add_argument("--strategy", default="entropy")
    p_run.add_argument("--initial-budget", type=int, default=50)
    p_run.add_argument("--batch-size", type=int, default=25)
    p_run.add_argument("--budget", type=int, default=250)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--run-dir", default=None)
    p_run.add_argument("--data-dir", default=None)
    p_run.set_defaults(func=_cmd_run)

    p_res = sub.add_parser("resume", help="Resume an experiment from a checkpoint directory.")
    p_res.add_argument("--dataset", required=True)
    p_res.add_argument("--model", default="logistic_regression")
    p_res.add_argument("--strategy", default="entropy")
    p_res.add_argument("--run-dir", required=True)
    p_res.add_argument("--max-rounds", type=int, default=None)
    p_res.add_argument("--seed", type=int, default=42)
    p_res.add_argument("--data-dir", default=None)
    p_res.set_defaults(func=_cmd_resume)

    p_ev = sub.add_parser("evaluate", help="Summarize learning curve metrics for a run directory.")
    p_ev.add_argument("--run-dir", required=True)
    p_ev.set_defaults(func=_cmd_evaluate)

    for cmd_name, help_txt in [
        ("compare", "Compare multiple acquisition strategies under identical budgets."),
        ("benchmark", "Run a reproducible multi-strategy benchmark and optionally emit reports."),
    ]:
        p_cmp = sub.add_parser(cmd_name, help=help_txt)
        p_cmp.add_argument("--dataset", required=True)
        p_cmp.add_argument("--strategies", default="random,least_confidence,margin,entropy,coreset,qbc")
        p_cmp.add_argument("--model", default="logistic_regression")
        p_cmp.add_argument("--initial-budget", type=int, default=60)
        p_cmp.add_argument("--batch-size", type=int, default=30)
        p_cmp.add_argument("--budget", type=int, default=300)
        p_cmp.add_argument("--seed", type=int, default=42)
        p_cmp.add_argument("--output-dir", default=None)
        p_cmp.add_argument("--data-dir", default=None)
        p_cmp.set_defaults(func=_cmd_compare_or_benchmark)

    p_rep = sub.add_parser("report", help="Generate static Markdown/PNG/CSV reports from benchmark JSON.")
    p_rep.add_argument("--input-json", required=True)
    p_rep.add_argument("--output-dir", required=True)
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
