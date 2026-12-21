"""Integrated LSTM training and evaluation pipeline."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from danish_electricity_price_forecasting.data import download_data, load_data
from danish_electricity_price_forecasting.dataloaders import create_dataloaders
from danish_electricity_price_forecasting.lstm_evaluate import (
    evaluate_baseline,
    evaluate_lstm,
)
from danish_electricity_price_forecasting.lstm_train import train_lstm
from danish_electricity_price_forecasting.plots import generate_plots
from danish_electricity_price_forecasting.sequences import (
    create_sequences,
    normalize_sequences,
    split_sequences,
)
from danish_electricity_price_forecasting.tracking import (
    configure_tracking,
    log_configuration,
    log_test_results,
    log_training_history,
)


def run_lstm_pipeline(cfg) -> pd.DataFrame:
    """Train and evaluate LSTM models for configured markets."""
    project_root = Path(__file__).resolve().parents[2]

    data_path = download_data(
        project_root=project_root,
        raw_path=cfg.data.raw_path,
        source_url=cfg.data.source_url,
        dvc_remote=cfg.data.dvc_remote,
    )

    df = load_data(data_path)
    output_dir = project_root / cfg.model.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_tracking(cfg)

    results = []

    for market in cfg.markets:
        with mlflow.start_run(run_name=f"lstm-{market}"):
            log_configuration(cfg, market, project_root)

            print(f"\n===== TRAINING {market} =====")

            X, y, dates = create_sequences(
                df,
                market,
                sequence_length=cfg.preprocessing.sequence_length,
                horizon_hours=cfg.forecast.horizon_hours,
                issue_hour_utc=cfg.forecast.issue_hour_utc,
            )

            splits = split_sequences(
                X,
                y,
                dates,
                train_ratio=cfg.split.train_ratio,
                validation_ratio=cfg.split.validation_ratio,
            )

            normalized, scaler = normalize_sequences(splits)

            loaders = create_dataloaders(
                normalized,
                batch_size=cfg.model.batch_size,
                num_workers=cfg.model.num_workers,
            )

            model, trainer = train_lstm(
                loaders,
                cfg.model,
                market,
                output_dir,
            )

            metrics, predicted, actual = evaluate_lstm(
                model,
                loaders["test"],
                scaler,
            )

            test_dates = splits["test"][2]

            baseline_metrics, baseline = evaluate_baseline(
                df,
                market,
                test_dates,
                actual,
                horizon_hours=cfg.forecast.horizon_hours,
                lag_hours=cfg.model.baseline_lag_hours,
            )

            model_dir = output_dir / "models" / market
            model_dir.mkdir(parents=True, exist_ok=True)

            np.savez(
                model_dir / "scaler.npz",
                mean=scaler.mean_,
                scale=scaler.scale_,
            )

            results_dir = output_dir / "results"
            results_dir.mkdir(parents=True, exist_ok=True)

            np.savez(
                results_dir / f"{market}_predictions.npz",
                predicted=predicted,
                actual=actual,
                baseline=baseline,
                dates=test_dates.astype(str).to_numpy(dtype=str),
            )

            result = {
                "market": market,
                "test_samples": len(test_dates),
                "baseline_mae": baseline_metrics["mae"],
                "baseline_rmse": baseline_metrics["rmse"],
                "lstm_mae": metrics["mae"],
                "lstm_rmse": metrics["rmse"],
                "epochs_completed": trainer.current_epoch,
            }

            history = log_training_history(trainer)
            log_test_results(result)

            generate_plots(
                history=history,
                actual=actual,
                predicted=predicted,
                baseline=baseline,
                market=market,
                plots_dir=project_root / cfg.mlflow.plots_dir / market,
            )

            results.append(result)
            print(result)

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        output_dir / "results" / "test_metrics.csv",
        index=False,
    )

    return results_df
