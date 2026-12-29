"""Render comparison plots from the generated CSV reports."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def short_names(series):
    return [name.replace(" (Temporal CNN)", "\nCNN").replace(" (Transformer)", "\nTransformer") for name in series]


def grouped_bars(ax, labels, values_by_series, ylabel, title=None):
    n = len(labels)
    width = 0.8 / max(len(values_by_series), 1)
    positions = range(n)
    for i, (series_name, values) in enumerate(values_by_series.items()):
        offsets = [p - 0.4 + width * (i + 0.5) for p in positions]
        bars = ax.bar(offsets, values, width, label=series_name)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)


def main():
    results = ROOT / "results"
    plots = results / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    quality = pd.read_csv(results / "quality.csv")
    labels = short_names(quality["model"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    grouped_bars(
        ax, labels,
        {"MPJPE": quality["mpjpe_mm"], "PA-MPJPE": quality["p_mpjpe_mm"]},
        "mm", "Prediction quality (lower is better)",
    )
    fig.tight_layout()
    fig.savefig(plots / "quality.png", dpi=160)
    plt.close(fig)

    robustness = pd.read_csv(results / "robustness.csv")
    plot_df = robustness.copy()
    if "condition" in plot_df.columns:
        plot_df = plot_df[plot_df["condition"] != "clean"].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, group in plot_df.groupby("model", sort=False):
        ax.plot(group["noise_std_px"], group["mpjpe_mm"], marker="o", label=name)
    ax.set_xlabel("2D Gaussian noise sigma (px)")
    ax.set_ylabel("MPJPE (mm)")
    missing = plot_df["missing_joint_rate"].iloc[0] if len(plot_df) else 0
    title = f"Robustness to 2D noise ({missing:.0%} joints dropped at every point)"
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots / "robustness.png", dpi=160)
    plt.close(fig)

    speed = pd.read_csv(results / "speed.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    forward_col = "forward_ms_per_window" if "forward_ms_per_window" in speed.columns else "forward_ms"
    e2e_col = "end_to_end_ms_per_sequence" if "end_to_end_ms_per_sequence" in speed.columns else "end_to_end_ms"
    grouped_bars(
        ax, short_names(speed["model"]),
        {"Forward (1 window)": speed[forward_col], "End-to-end (243 frames)": speed[e2e_col]},
        "ms", "Inference speed (lower is better)",
    )
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(plots / "speed.png", dpi=160)
    plt.close(fig)

    by_action_path = results / "quality_by_action.csv"
    if by_action_path.exists():
        by_action = pd.read_csv(by_action_path)
        pivot = by_action.pivot(index="action", columns="model", values="mpjpe_mm")
        fig, ax = plt.subplots(figsize=(11, 4.5))
        grouped_bars(ax, list(pivot.index), {k: pivot[k].values for k in pivot.columns}, "MPJPE (mm)", "Quality by action")
        ax.tick_params(axis="x", labelrotation=45)
        fig.tight_layout()
        fig.savefig(plots / "quality_by_action.png", dpi=160)
        plt.close(fig)

    report_path = ROOT / "data" / "processed" / "dataset_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        frames = report["frames_per_subject"]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.bar(list(frames), [frames[k] / 1000 for k in frames], color="#4472C4")
        ax.set_ylabel("Frames (thousands)")
        ax.set_title("Kaggle Human3.6M text dataset")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots / "dataset_frames.png", dpi=160)
        plt.close(fig)

    print(f"Saved plots to {plots}")


if __name__ == "__main__":
    main()
