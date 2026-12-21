"""Training utilities for the Lightning LSTM model."""

from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from danish_electricity_price_forecasting.model import ElectricityPriceLSTM


def train_lstm(
    loaders: dict,
    cfg,
    market: str,
    output_dir: Path,
) -> tuple[ElectricityPriceLSTM, pl.Trainer]:
    """Train an LSTM and restore its best validation checkpoint."""
    pl.seed_everything(cfg.random_seed, workers=True)

    model = ElectricityPriceLSTM(
        input_size=cfg.input_size,
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        output_size=cfg.output_size,
        learning_rate=cfg.learning_rate,
        loss_function=cfg.loss_function,
        optimizer=cfg.optimizer,
    )

    checkpoint = ModelCheckpoint(
        dirpath=output_dir / "models" / market,
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        enable_version_counter=False,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=cfg.early_stopping_patience,
    )

    logger = CSVLogger(
        save_dir=str(output_dir / "logs"),
        name=market,
    )

    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        accelerator=cfg.accelerator,
        devices=cfg.devices,
        callbacks=[checkpoint, early_stopping],
        logger=logger,
    )

    trainer.fit(
        model,
        train_dataloaders=loaders["train"],
        val_dataloaders=loaders["validation"],
    )

    best_model = ElectricityPriceLSTM.load_from_checkpoint(
        checkpoint.best_model_path,
        map_location="cpu",
    )

    return best_model, trainer
