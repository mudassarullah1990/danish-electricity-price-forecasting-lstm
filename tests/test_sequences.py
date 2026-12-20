"""Tests for LSTM sequence preprocessing."""

import numpy as np
import pandas as pd
import pytest

from danish_electricity_price_forecasting.sequences import (
    create_sequences,
    normalize_sequences,
    split_sequences,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "utc_timestamp": pd.date_range(
                "2020-01-01", periods=30 * 24, freq="h", tz="UTC"
            ),
            "DK_1_price_day_ahead": np.arange(30 * 24, dtype=float),
        }
    )


def prepare(data):
    return create_sequences(
        data,
        "DK_1",
        sequence_length=168,
        horizon_hours=24,
        issue_hour_utc=12,
    )


def test_sequence_dimensions(sample_data):
    X, y, dates = prepare(sample_data)

    assert X.shape == (len(dates), 168, 1)
    assert y.shape == (len(dates), 24)
    assert X.dtype == np.float32
    assert y.dtype == np.float32


def test_no_future_leakage(sample_data):
    X, y, dates = prepare(sample_data)

    for i, day in enumerate(dates):
        issue_time = day - pd.Timedelta(days=1) + pd.Timedelta(hours=12)

        history = sample_data.loc[
            sample_data["utc_timestamp"] < issue_time,
            "DK_1_price_day_ahead",
        ].tail(168)

        np.testing.assert_array_equal(X[i, :, 0], history.to_numpy())

        target = sample_data.loc[
            (sample_data["utc_timestamp"] >= day)
            & (sample_data["utc_timestamp"] < day + pd.Timedelta(hours=24)),
            "DK_1_price_day_ahead",
        ]

        np.testing.assert_array_equal(y[i], target.to_numpy())


def test_missing_values(sample_data):
    sample_data.loc[200, "DK_1_price_day_ahead"] = np.nan

    X, y, _ = prepare(sample_data)

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()


def test_chronological_split(sample_data):
    X, y, dates = prepare(sample_data)

    splits = split_sequences(
        X,
        y,
        dates,
        train_ratio=0.70,
        validation_ratio=0.15,
    )

    assert splits["train"][2].max() < splits["validation"][2].min()
    assert splits["validation"][2].max() < splits["test"][2].min()
    assert sum(len(part[0]) for part in splits.values()) == len(X)


def test_training_only_normalization(sample_data):
    X, y, dates = prepare(sample_data)

    splits = split_sequences(
        X,
        y,
        dates,
        train_ratio=0.70,
        validation_ratio=0.15,
    )

    normalized, scaler = normalize_sequences(splits)

    assert np.isclose(normalized["train"][0].mean(), 0, atol=1e-5)
    assert np.isclose(normalized["train"][0].std(), 1, atol=1e-5)
    assert np.isclose(scaler.mean_[0], splits["train"][0].mean())

    restored = scaler.inverse_transform(normalized["test"][1].reshape(-1, 1)).reshape(
        splits["test"][1].shape
    )

    np.testing.assert_allclose(restored, splits["test"][1], atol=1e-4)
