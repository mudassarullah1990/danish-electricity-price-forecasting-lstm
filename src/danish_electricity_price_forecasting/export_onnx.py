"""Export trained LSTM models to ONNX format."""

from pathlib import Path

import onnx
import torch

from danish_electricity_price_forecasting.model import ElectricityPriceLSTM


def export_models(cfg) -> None:
    """Export the trained model for each configured market."""
    project_root = Path(__file__).resolve().parents[2]
    models_dir = project_root / cfg.model.output_dir / "models"

    for market in cfg.markets:
        model_dir = models_dir / market
        checkpoint = model_dir / "best.ckpt"
        output_path = model_dir / "model.onnx"

        model = ElectricityPriceLSTM.load_from_checkpoint(
            checkpoint,
            map_location="cpu",
        )

        model = model.cpu().float()
        model.eval()

        example = torch.zeros(
            1,
            cfg.preprocessing.sequence_length,
            cfg.model.input_size,
            dtype=torch.float32,
        )

        with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
            torch.onnx.export(
                model,
                example,
                str(output_path),
                export_params=True,
                opset_version=cfg.model.onnx.opset_version,
                input_names=[cfg.model.onnx.input_name],
                output_names=[cfg.model.onnx.output_name],
                dynamo=False,
            )

        onnx.checker.check_model(onnx.load(str(output_path)))

        print(f"{market} ONNX export: PASS")
        print(f"Saved: {output_path}")
        print(f"Size: {output_path.stat().st_size / 1024:.2f} KB")
