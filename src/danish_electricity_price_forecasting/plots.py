"""Generate evaluation plots for LSTM forecasting."""

from pathlib import Path

import matplotlib.pyplot as plt
import mlflow


def generate_plots(
    history,
    actual,
    predicted,
    baseline,
    market: str,
    plots_dir: Path,
) -> None:
    """Save and log three evaluation plots per market."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    for metric in ("train_loss", "val_loss"):
        rows = history.dropna(subset=[metric])
        ax.plot(rows["epoch"], rows[metric], label=metric)

    ax.set_title(f"{market} - Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    save_plot(fig, plots_dir / "loss_curve.png")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(actual[-1], label="Actual")
    ax.plot(predicted[-1], label="LSTM")
    ax.plot(baseline[-1], label="Baseline", linestyle="--")

    ax.set_title(f"{market} - Last Test Day Forecast")
    ax.set_xlabel("Hour (UTC)")
    ax.set_ylabel("Electricity Price (EUR/MWh)")
    ax.legend()
    ax.grid(alpha=0.3)

    save_plot(fig, plots_dir / "forecast_comparison.png")

    fig, ax = plt.subplots(figsize=(10, 5))

    errors = (predicted - actual).ravel()

    ax.hist(errors, bins=50, edgecolor="black", alpha=0.7)
    ax.axvline(0, linestyle="--", color="black")
    ax.set_title(f"{market} - Prediction Error Distribution")
    ax.set_xlabel("Prediction Error (EUR/MWh)")
    ax.set_ylabel("Frequency")

    save_plot(fig, plots_dir / "error_distribution.png")


def save_plot(fig, path: Path) -> None:
    """Save a figure locally and upload it to MLflow."""
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    mlflow.log_artifact(str(path), artifact_path="plots")
