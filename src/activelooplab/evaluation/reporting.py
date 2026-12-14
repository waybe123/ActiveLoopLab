"""Static JSON, CSV, Markdown, and Matplotlib PNG report generation (no GUI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_benchmark_reports(
    strategy_curves: dict[str, list[dict[str, Any]]],
    summary_rows: list[dict[str, Any]],
    output_dir: str | Path,
    title: str = "ActiveLoopLab Benchmark Report",
    calibration_by_strategy: dict[str, dict[str, Any]] | None = None,
    pca_samples: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Generate JSON, CSV, Markdown, and PNG charts from real benchmark results."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    # 1. JSON summary
    json_path = out / "benchmark_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "title": title,
                "strategies": summary_rows,
                "learning_curves": strategy_curves,
                "calibration": calibration_by_strategy or {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    artifacts["json"] = json_path

    # 2. CSV summary
    csv_path = out / "benchmark_summary.csv"
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
    artifacts["csv"] = csv_path

    # 3. Learning curve PNG (Accuracy & Macro F1 vs Labeled Samples)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    for strat, curve in strategy_curves.items():
        xs = [r["labeled_count"] for r in curve]
        accs = [r["accuracy"] for r in curve]
        f1s = [r["macro_f1"] for r in curve]
        axes[0].plot(xs, accs, marker="o", linewidth=2, markersize=4, label=strat)
        axes[1].plot(xs, f1s, marker="s", linewidth=2, markersize=4, label=strat)

    axes[0].set_title(f"{title} — Accuracy vs Labeled Samples")
    axes[0].set_xlabel("Labeled Samples")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title(f"{title} — Macro F1 vs Annotation Budget")
    axes[1].set_xlabel("Labeled Samples")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    lc_path = out / "learning_curves.png"
    fig.savefig(lc_path)
    plt.close(fig)
    artifacts["learning_curves_png"] = lc_path

    # 4. Strategy Comparison Bar Chart (AULC & Latency)
    if summary_rows:
        fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
        names = [r["strategy"] for r in summary_rows]
        aulcs = [r["aulc_accuracy"] for r in summary_rows]
        acq_ts = [r["total_acquisition_duration_s"] for r in summary_rows]

        axes2[0].barh(names, aulcs, color="#2563eb")
        axes2[0].set_title("AULC (Accuracy)")
        axes2[0].set_xlabel("Budget-Normalized AULC")
        axes2[0].grid(axis="x", alpha=0.3)

        axes2[1].barh(names, acq_ts, color="#0d9488")
        axes2[1].set_title("Total Acquisition Duration (s)")
        axes2[1].set_xlabel("Seconds")
        axes2[1].grid(axis="x", alpha=0.3)

        plt.tight_layout()
        comp_path = out / "strategy_comparison.png"
        fig2.savefig(comp_path)
        plt.close(fig2)
        artifacts["strategy_comparison_png"] = comp_path

    # 5. Calibration Reliability & Risk-Coverage Diagram
    if calibration_by_strategy:
        fig3, axes3 = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
        axes3[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
        for strat, cal in calibration_by_strategy.items():
            bins = [b for b in cal.get("reliability_bins", []) if b["count"] > 0]
            if bins:
                axes3[0].plot(
                    [b["avg_confidence"] for b in bins],
                    [b["avg_accuracy"] for b in bins],
                    marker="o",
                    label=f"{strat} (ECE={cal['ece']:.3f})",
                )
            rc = cal.get("risk_coverage", {})
            if rc.get("coverages"):
                axes3[1].plot(
                    rc["coverages"],
                    rc["risks"],
                    label=f"{strat} (AURC={cal['aurc']:.3f})",
                )
        axes3[0].set_title("Reliability Diagram")
        axes3[0].set_xlabel("Confidence")
        axes3[0].set_ylabel("Accuracy")
        axes3[0].legend(fontsize=8)
        axes3[0].grid(alpha=0.3)

        axes3[1].set_title("Risk-Coverage Curve")
        axes3[1].set_xlabel("Coverage")
        axes3[1].set_ylabel("Selective Risk (Error)")
        axes3[1].legend(fontsize=8)
        axes3[1].grid(alpha=0.3)

        plt.tight_layout()
        cal_path = out / "calibration_diagrams.png"
        fig3.savefig(cal_path)
        plt.close(fig3)
        artifacts["calibration_png"] = cal_path

    # 6. PCA Visualization of Selected Samples
    if pca_samples and "X_all" in pca_samples and "selected_mask" in pca_samples:
        X_all = np.asarray(pca_samples["X_all"])
        X_flat = X_all.reshape(X_all.shape[0], -1)
        if X_flat.shape[1] >= 2 and X_flat.shape[0] >= 3:
            coords = PCA(n_components=2, random_state=42).fit_transform(X_flat)
            sel_mask = np.asarray(pca_samples["selected_mask"], dtype=bool)
            fig4, ax4 = plt.subplots(figsize=(6.5, 5), dpi=160)
            ax4.scatter(coords[~sel_mask, 0], coords[~sel_mask, 1], s=14, alpha=0.35, label="Unlabeled Pool")
            ax4.scatter(coords[sel_mask, 0], coords[sel_mask, 1], s=32, alpha=0.9, c="#dc2626", label="Acquired Samples")
            ax4.set_title(f"{title} — PCA of Acquired Samples")
            ax4.legend()
            ax4.grid(alpha=0.3)
            plt.tight_layout()
            pca_path = out / "selected_samples_pca.png"
            fig4.savefig(pca_path)
            plt.close(fig4)
            artifacts["pca_png"] = pca_path

    # 7. Markdown Report
    md_lines = [f"# {title}", "", "## Strategy Summary", ""]
    if summary_rows:
        headers = list(summary_rows[0].keys())
        md_lines.append("| " + " | ".join(headers) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in summary_rows:
            md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    md_path = out / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    artifacts["markdown"] = md_path
    return artifacts
