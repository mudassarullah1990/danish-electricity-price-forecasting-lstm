"""PyTorch Lightning LSTM for electricity price forecasting."""

import lightning.pytorch as pl
import torch
from torch import nn


class ElectricityPriceLSTM(pl.LightningModule):
    """Predict the next day's hourly electricity prices."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        output_size: int,
        learning_rate: float,
        loss_function: str,
        optimizer: str,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        self.output_layer = nn.Linear(hidden_size, output_size)

        if loss_function != "mse":
            raise ValueError("Unsupported loss function.")

        if optimizer != "adam":
            raise ValueError("Unsupported optimizer.")

        self.loss_function = nn.MSELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate a 24-hour price forecast."""
        output, _ = self.lstm(x)
        return self.output_layer(output[:, -1, :])

    def _shared_step(self, batch, stage: str):
        """Calculate and log prediction loss."""
        x, y = batch
        predictions = self(x)
        loss = self.loss_function(predictions, y)

        self.log(
            f"{stage}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=x.size(0),
        )

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    def configure_optimizers(self):
        """Configure the Adam optimizer."""
        return torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
        )
