"""Evaluate LSTM forecasts in original electricity price units."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_lstm(model, loader, scaler) -> tuple[dict, np.ndarray, np.ndarray]:
    """Generate predictions and calculate regression metrics."""
    model = model.cpu()
    model.eval()

    predictions = []
    targets = []

    with torch.inference_mode():
        for X, y in loader:
            predictions.append(model(X).numpy())
            targets.append(y.numpy())

    predicted = np.concatenate(predictions, axis=0)
    actual = np.concatenate(targets, axis=0)

    predicted = scaler.inverse_transform(predicted.reshape(-1, 1)).reshape(
        predicted.shape
    )

    actual = scaler.inverse_transform(actual.reshape(-1, 1)).reshape(actual.shape)

    metrics = {
        "mae": float(mean_absolute_error(actual.ravel(), predicted.ravel())),
        "rmse": float(mean_squared_error(actual.ravel(), predicted.ravel()) ** 0.5),
    }

    return metrics, predicted, actual


def evaluate_baseline(
    df: pd.DataFrame,
    market: str,
    dates: pd.DatetimeIndex,
    actual: np.ndarray,
    *,
    horizon_hours: int,
    lag_hours: int,
) -> tuple[dict, np.ndarray]:
    """Evaluate previous-week prices on matching forecast dates."""
    prices = df.set_index("utc_timestamp")[f"{market}_price_day_ahead"].sort_index()

    predictions = []

    for day in dates:
        index = pd.date_range(
            start=day - pd.Timedelta(hours=lag_hours),
            periods=horizon_hours,
            freq="h",
        )

        predictions.append(prices.reindex(index).to_numpy())

    predicted = np.asarray(predictions, dtype=np.float32)

    if predicted.shape != actual.shape:
        raise ValueError("Baseline and target shapes do not match.")

    if not np.isfinite(predicted).all():
        raise ValueError("Baseline contains missing prices.")

    metrics = {
        "mae": float(mean_absolute_error(actual.ravel(), predicted.ravel())),
        "rmse": float(mean_squared_error(actual.ravel(), predicted.ravel()) ** 0.5),
    }

    return metrics, predicted
