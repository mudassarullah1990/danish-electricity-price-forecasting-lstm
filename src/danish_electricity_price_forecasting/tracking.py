"""MLflow experiment tracking utilities."""

import subprocess
from pathlib import Path

import mlflow
import pandas as pd
from omegaconf import OmegaConf


def configure_tracking(cfg) -> str:
    """Configure MLflow and create or retrieve the experiment."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    experiment = mlflow.set_experiment(cfg.mlflow.experiment_name)
    return experiment.experiment_id


def get_git_commit(project_root: Path) -> str:
    """Retrieve the current Git commit ID."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def flatten_parameters(config: dict, prefix: str = "") -> dict:
    """Convert nested configuration into MLflow parameters."""
    parameters = {}

    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            parameters.update(flatten_parameters(value, name))
        else:
            parameters[name] = value

    return parameters


def log_configuration(cfg, market: str, project_root: Path) -> None:
    """Log resolved configuration and Git commit information."""
    config = OmegaConf.to_container(cfg, resolve=True)

    mlflow.log_params(flatten_parameters(config))
    mlflow.log_param("market", market)

    commit_id = get_git_commit(project_root)

    mlflow.set_tag("mlflow.source.git.commit", commit_id)
    mlflow.log_param("git_commit", commit_id)


def log_training_history(trainer) -> pd.DataFrame:
    """Log epoch-level training and validation losses."""
    metrics_path = Path(trainer.logger.log_dir) / "metrics.csv"
    history = pd.read_csv(metrics_path)

    for metric in ("train_loss", "val_loss"):
        valid_rows = history.dropna(subset=[metric])

        for _, row in valid_rows.iterrows():
            mlflow.log_metric(
                metric,
                float(row[metric]),
                step=int(row["epoch"]),
            )

    mlflow.log_metric(
        "best_val_loss",
        float(history["val_loss"].min()),
    )

    mlflow.log_artifact(
        str(metrics_path),
        artifact_path="training_history",
    )

    return history


def log_test_results(result: dict) -> None:
    """Log final test and baseline evaluation metrics."""
    metrics = {key: float(value) for key, value in result.items() if key != "market"}

    mlflow.log_metrics(metrics)
