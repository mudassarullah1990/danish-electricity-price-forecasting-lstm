"""Tests for the Lightning LSTM model."""

import torch

from danish_electricity_price_forecasting.model import ElectricityPriceLSTM


def create_model():
    return ElectricityPriceLSTM(
        input_size=1,
        hidden_size=64,
        num_layers=1,
        output_size=24,
        learning_rate=0.001,
        loss_function="mse",
        optimizer="adam",
    )


def test_lstm_output_shape():
    model = create_model()
    X = torch.randn(4, 168, 1)

    predictions = model(X)

    assert predictions.shape == (4, 24)
    assert torch.isfinite(predictions).all()


def test_lstm_backward_pass():
    model = create_model()
    X = torch.randn(4, 168, 1)
    y = torch.randn(4, 24)

    loss = model.loss_function(model(X), y)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_lstm_optimizer():
    model = create_model()
    optimizer = model.configure_optimizers()

    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.param_groups[0]["lr"] == 0.001
