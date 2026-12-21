"""MLflow serving wrapper for ONNX electricity price forecasting."""

import mlflow.pyfunc
import numpy as np
import onnxruntime as ort
import pandas as pd


class ElectricityPriceServingModel(mlflow.pyfunc.PythonModel):
    """Serve electricity price forecasts using ONNX Runtime."""

    def load_context(self, context):
        """Load the ONNX model and fitted scaler."""
        self.session = ort.InferenceSession(
            context.artifacts["onnx_model"],
            providers=["CPUExecutionProvider"],
        )

        with np.load(context.artifacts["scaler"]) as scaler:
            self.mean = scaler["mean"]
            self.scale = scaler["scale"]

        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.sequence_length = model_input.shape[1]
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, context, model_input):
        """Convert historical prices into day-ahead forecasts."""
        values = np.asarray(model_input, dtype=np.float32)

        if values.ndim != 2:
            raise ValueError("Expected a two-dimensional input.")

        if values.shape[1] != self.sequence_length:
            raise ValueError(f"Expected {self.sequence_length} historical prices.")

        if not np.isfinite(values).all():
            raise ValueError("Historical prices must be finite.")

        forecasts = []

        for history in values:
            normalized = ((history - self.mean) / self.scale).astype(np.float32)

            inputs = normalized.reshape(1, self.sequence_length, 1)

            prediction = self.session.run(
                [self.output_name],
                {self.input_name: inputs},
            )[0]

            prices = prediction.reshape(-1) * self.scale + self.mean
            forecasts.append(prices)

        return pd.DataFrame(
            forecasts,
            columns=[f"hour_{hour:02d}" for hour in range(len(forecasts[0]))],
        )


def package_models(cfg) -> None:
    """Package trained ONNX models for MLflow serving."""
    from pathlib import Path

    from mlflow.models import infer_signature

    from danish_electricity_price_forecasting.tracking import (
        configure_tracking,
        log_configuration,
    )

    root = Path(__file__).resolve().parents[2]
    models_dir = root / cfg.model.output_dir / "models"

    configure_tracking(cfg)

    for market in cfg.markets:
        model_dir = models_dir / market

        artifacts = {
            "onnx_model": str(model_dir / "model.onnx"),
            "scaler": str(model_dir / "scaler.npz"),
        }

        example = pd.DataFrame(
            np.full(
                (1, cfg.preprocessing.sequence_length),
                30.0,
                dtype=np.float64,
            ),
            columns=[
                f"price_{i:03d}" for i in range(cfg.preprocessing.sequence_length)
            ],
        )

        output_example = pd.DataFrame(
            np.zeros(
                (1, cfg.forecast.horizon_hours),
                dtype=np.float64,
            ),
            columns=[f"hour_{i:02d}" for i in range(cfg.forecast.horizon_hours)],
        )

        signature = infer_signature(example, output_example)

        with mlflow.start_run(run_name=f"serving-{market}"):
            log_configuration(cfg, market, root)

            model_info = mlflow.pyfunc.log_model(
                name=f"lstm-{market}",
                python_model=ElectricityPriceServingModel(),
                artifacts=artifacts,
                signature=signature,
                input_example=example,
                pip_requirements=[
                    f"mlflow=={mlflow.__version__}",
                    f"onnxruntime=={ort.__version__}",
                    f"numpy=={np.__version__}",
                    f"pandas=={pd.__version__}",
                ],
            )

            loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)

            predictions = loaded_model.predict(example)

            assert predictions.shape == (
                1,
                cfg.forecast.horizon_hours,
            )
            assert np.isfinite(predictions.to_numpy()).all()

            print(f"\n{market} serving package: PASS")
            print(f"Model URI: {model_info.model_uri}")
            print(f"Prediction shape: {predictions.shape}")
