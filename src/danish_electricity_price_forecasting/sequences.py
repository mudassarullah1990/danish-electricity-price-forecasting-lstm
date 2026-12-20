"""Prepare leakage-safe sequences for LSTM forecasting."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def create_sequences(
    df: pd.DataFrame,
    market: str,
    *,
    sequence_length: int,
    horizon_hours: int,
    issue_hour_utc: int,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Create historical input sequences and next-day targets."""
    target_column = f"{market}_price_day_ahead"

    if target_column not in df.columns:
        raise ValueError(f"Missing price column: {target_column}")

    prices = df.set_index("utc_timestamp")[target_column].sort_index().asfreq("h")

    inputs = []
    targets = []
    forecast_dates = []

    for day in prices.index.normalize().unique():
        issue_time = day - pd.Timedelta(days=1) + pd.Timedelta(hours=issue_hour_utc)

        history_index = pd.date_range(
            end=issue_time - pd.Timedelta(hours=1),
            periods=sequence_length,
            freq="h",
        )

        target_index = pd.date_range(
            start=day,
            periods=horizon_hours,
            freq="h",
        )

        history = prices.reindex(history_index).to_numpy()
        target = prices.reindex(target_index).to_numpy()

        if not np.isfinite(history).all():
            continue

        if not np.isfinite(target).all():
            continue

        inputs.append(history)
        targets.append(target)
        forecast_dates.append(day)

    if not inputs:
        raise ValueError("No valid forecasting sequences found.")

    return (
        np.asarray(inputs, dtype=np.float32)[..., None],
        np.asarray(targets, dtype=np.float32),
        pd.DatetimeIndex(forecast_dates),
    )


def split_sequences(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    train_ratio: float,
    validation_ratio: float,
) -> dict:
    """Split daily forecast samples chronologically."""
    if train_ratio <= 0 or validation_ratio <= 0:
        raise ValueError("Split ratios must be positive.")

    if train_ratio + validation_ratio >= 1:
        raise ValueError("Invalid split ratios.")

    if not (len(X) == len(y) == len(dates)):
        raise ValueError("Inconsistent sequence lengths.")

    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Forecast dates must be ordered and unique.")

    n_samples = len(X)
    train_end = int(n_samples * train_ratio)
    validation_end = train_end + int(n_samples * validation_ratio)

    if not 0 < train_end < validation_end < n_samples:
        raise ValueError("Insufficient samples for splitting.")

    return {
        "train": (
            X[:train_end],
            y[:train_end],
            dates[:train_end],
        ),
        "validation": (
            X[train_end:validation_end],
            y[train_end:validation_end],
            dates[train_end:validation_end],
        ),
        "test": (
            X[validation_end:],
            y[validation_end:],
            dates[validation_end:],
        ),
    }


def normalize_sequences(
    splits: dict,
) -> tuple[dict, StandardScaler]:
    """Normalize prices using training inputs only."""
    scaler = StandardScaler()

    X_train = splits["train"][0]
    scaler.fit(X_train.reshape(-1, 1))

    normalized = {}

    for name, (X, y, dates) in splits.items():
        X_scaled = scaler.transform(X.reshape(-1, 1)).reshape(X.shape)

        y_scaled = scaler.transform(y.reshape(-1, 1)).reshape(y.shape)

        normalized[name] = (
            X_scaled.astype(np.float32),
            y_scaled.astype(np.float32),
            dates,
        )

    return normalized, scaler
