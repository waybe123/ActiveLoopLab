"""End-to-end integration tests on real datasets and full CLI command verification."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from activelooplab import (
    ActiveLearner,
    CoreSetSampling,
    EntropySampling,
    RandomSampling,
    SimulationOracle,
    SklearnAdapter,
    generate_benchmark_reports,
    load_benchmark_dataset,
)
from activelooplab.cli import main as cli_main


def test_real_digits_end_to_end_and_reporting(tmp_path: Path) -> None:
    curves = {}
    rows = []
    cals = {}
    for name, strat in [("random", RandomSampling(seed=42)), ("entropy", EntropySampling()), ("coreset", CoreSetSampling())]:
        pool = load_benchmark_dataset("digits")
        learner = ActiveLearner(
            model=SklearnAdapter("logistic_regression", seed=42),
            strategy=strat,
            initial_budget=60,
            acquisition_batch_size=30,
            total_budget=180,
            seed=42,
        )
        learner.initialize(pool)
        res = learner.run(oracle=SimulationOracle())
        curves[name] = res.learning_curve
        rows.append(
            {
                "strategy": name,
                "aulc_accuracy": res.summary["aulc_accuracy"],
                "total_acquisition_duration_s": res.summary["total_acquisition_duration_s"],
                "final_test_accuracy": res.final_test_metrics["accuracy"] if res.final_test_metrics else 0.0,
            }
        )
        if res.calibration_metrics:
            cals[name] = res.calibration_metrics

    artifacts = generate_benchmark_reports(
        strategy_curves=curves,
        summary_rows=rows,
        output_dir=tmp_path / "reports",
        calibration_by_strategy=cals,
    )
    assert artifacts["json"].is_file()
    assert artifacts["csv"].is_file()
    assert artifacts["markdown"].is_file()
    assert artifacts["learning_curves_png"].is_file()
    assert artifacts["calibration_png"].is_file()


def test_cli_end_to_end_commands(tmp_path: Path) -> None:
    run_dir = tmp_path / "cli_run"
    rep_dir = tmp_path / "cli_report"

    # --version via subprocess
    ver_proc = subprocess.run(
        [sys.executable, "-m", "activelooplab", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "activelooplab 1.0.0" in ver_proc.stdout

    assert cli_main(["inspect", "--dataset", "wine"]) == 0
    assert cli_main(["initialize", "--dataset", "wine", "--initial-budget", "25", "--batch-size", "10", "--budget", "65", "--run-dir", str(run_dir)]) == 0
    assert cli_main(["train", "--dataset", "wine", "--run-dir", str(run_dir)]) == 0
    assert cli_main(["acquire", "--dataset", "wine", "--run-dir", str(run_dir), "--batch-size", "10"]) == 0
    assert cli_main(["annotate", "--dataset", "wine", "--run-dir", str(run_dir), "--batch-size", "5"]) == 0

    # Fill CSV exported by annotate and run import-labels
    csv_file = run_dir / "annotations" / "round_001_annotate.csv"
    assert csv_file.is_file()
    import pandas as pd

    df = pd.read_csv(csv_file, keep_default_na=False)
    df["label"] = [0] * len(df)
    df.to_csv(csv_file, index=False)
    assert cli_main(["import-labels", "--dataset", "wine", "--run-dir", str(run_dir), "--file", str(csv_file)]) == 0

    assert cli_main(["resume", "--dataset", "wine", "--run-dir", str(run_dir), "--max-rounds", "1"]) == 0
    assert cli_main(["evaluate", "--run-dir", str(run_dir)]) == 0
    assert cli_main(["run", "--dataset", "wine", "--strategy", "margin", "--initial-budget", "25", "--batch-size", "15", "--budget", "55"]) == 0
    assert cli_main(["benchmark", "--dataset", "wine", "--strategies", "random,entropy", "--initial-budget", "25", "--batch-size", "15", "--budget", "55", "--output-dir", str(rep_dir)]) == 0
    assert (rep_dir / "benchmark_summary.json").is_file()

    rep2 = tmp_path / "cli_report_2"
    assert cli_main(["report", "--input-json", str(rep_dir / "benchmark_summary.json"), "--output-dir", str(rep2)]) == 0
    assert (rep2 / "benchmark_report.md").is_file()
    summary_data = json.loads((rep_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert len(summary_data["strategies"]) == 2
