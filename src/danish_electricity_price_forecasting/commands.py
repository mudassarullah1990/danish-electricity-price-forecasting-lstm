"""Command-line interface for electricity price forecasting."""

import subprocess
from pathlib import Path

import click
from hydra import compose, initialize_config_dir
from sklearn.metrics import mean_absolute_error, mean_squared_error

from danish_electricity_price_forecasting.export_onnx import export_models
from danish_electricity_price_forecasting.lstm_pipeline import run_lstm_pipeline
from danish_electricity_price_forecasting.predict import predict_day
from danish_electricity_price_forecasting.serving import package_models


def get_git_commit(project_root: Path) -> str:
    """Return the current Git commit identifier."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def calculate_metrics(actual, predicted) -> dict[str, float]:
    """Calculate regression error metrics."""
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
    }


def load_config(overrides=()):
    """Load hierarchical Hydra configuration."""
    project_root = Path(__file__).resolve().parents[2]

    with initialize_config_dir(
        config_dir=str(project_root / "configs"),
        version_base=None,
    ):
        return compose(
            config_name="config",
            overrides=list(overrides),
        )


@click.group()
def main() -> None:
    """Danish electricity price forecasting with LSTM."""


@main.command()
@click.argument("overrides", nargs=-1)
def train(overrides) -> None:
    """Train and evaluate the LSTM models."""
    cfg = load_config(overrides)

    results = run_lstm_pipeline(cfg)

    print("\n===== FINAL TEST RESULTS =====")
    print(results.to_string(index=False))
    print("\nTraining completed successfully.")


@main.command()
@click.argument("forecast_date", type=click.DateTime(formats=["%Y-%m-%d"]))
@click.argument("overrides", nargs=-1)
def infer(forecast_date, overrides) -> None:
    """Generate a 24-hour electricity price forecast."""
    cfg = load_config(overrides)
    predict_day(cfg, forecast_date.strftime("%Y-%m-%d"))


@main.command("export-onnx")
@click.argument("overrides", nargs=-1)
def export_onnx(overrides) -> None:
    """Export trained LSTM models to ONNX."""
    cfg = load_config(overrides)
    export_models(cfg)


@main.command("package-models")
@click.argument("overrides", nargs=-1)
def package_models_command(overrides) -> None:
    """Package trained ONNX models for MLflow serving."""
    cfg = load_config(overrides)
    package_models(cfg)


if __name__ == "__main__":
    main()
