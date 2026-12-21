"""Generate day-ahead electricity price forecasts using LSTM."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from danish_electricity_price_forecasting.data import download_data, load_data
from danish_electricity_price_forecasting.model import ElectricityPriceLSTM


def predict_day(cfg, forecast_date: str) -> pd.DataFrame:
    """Predict hourly electricity prices for a requested UTC date."""
    root = Path(__file__).resolve().parents[2]

    data_path = download_data(
        project_root=root,
        raw_path=cfg.data.raw_path,
        source_url=cfg.data.source_url,
        dvc_remote=cfg.data.dvc_remote,
    )

    data = load_data(data_path).set_index("utc_timestamp")

    requested_date = pd.Timestamp(forecast_date, tz="UTC")

    issue_time = (
        requested_date
        - pd.Timedelta(days=1)
        + pd.Timedelta(hours=cfg.forecast.issue_hour_utc)
    )

    history_hours = pd.date_range(
        end=issue_time - pd.Timedelta(hours=1),
        periods=cfg.preprocessing.sequence_length,
        freq="h",
    )

    forecast_hours = pd.date_range(
        start=requested_date,
        periods=cfg.forecast.horizon_hours,
        freq="h",
    )

    results = pd.DataFrame({"utc_timestamp": forecast_hours})

    output_dir = root / cfg.model.output_dir

    models_dir = output_dir / "models"

    required_files = [
        models_dir / market / filename
        for market in cfg.markets
        for filename in ("best.ckpt", "scaler.npz")
    ]

    if not all(path.is_file() for path in required_files):
        metadata = output_dir / "models.dvc"

        if metadata.is_file():
            print("Retrieving trained models from DVC...")
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "dvc",
                        "pull",
                        str(metadata.relative_to(root)),
                        "-r",
                        cfg.model.dvc_remote,
                    ],
                    cwd=root,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise FileNotFoundError(
                    "Model retrieval failed. Run training first."
                ) from exc

    for market in cfg.markets:
        model_dir = output_dir / "models" / market
        checkpoint = model_dir / "best.ckpt"
        scaler_path = model_dir / "scaler.npz"

        if not checkpoint.is_file() or not scaler_path.is_file():
            raise FileNotFoundError(
                f"Missing trained model or scaler for {market}. Run training first."
            )

        price_column = f"{market}_{cfg.data.target_suffix}"

        history = data[price_column].reindex(history_hours).to_numpy()

        if not np.isfinite(history).all():
            raise ValueError(f"Missing historical prices for {market}.")

        with np.load(scaler_path) as scaler:
            mean = scaler["mean"]
            scale = scaler["scale"]

        normalized = ((history - mean) / scale).astype(np.float32)
        inputs = (
            torch.from_numpy(normalized).reshape(1, -1, 1).float().cpu().contiguous()
        )

        model = ElectricityPriceLSTM.load_from_checkpoint(
            checkpoint,
            map_location="cpu",
        )

        model = model.cpu().float()
        model.eval()

        with torch.inference_mode(), torch.backends.mkldnn.flags(enabled=False):
            predictions = model(inputs).numpy().reshape(-1)

        predictions = predictions * scale + mean

        if not np.isfinite(predictions).all():
            raise ValueError(f"Invalid predictions for {market}.")

        results[f"{market}_predicted_price"] = predictions

    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    output_path = predictions_dir / f"day_ahead_forecast_{requested_date:%Y-%m-%d}.csv"

    results.to_csv(output_path, index=False)

    print(f"Forecast date: {requested_date:%Y-%m-%d}")
    print(f"Issuance time: {issue_time}")
    print(results.to_string(index=False))
    print(f"Forecast saved: {output_path}")

    return results
