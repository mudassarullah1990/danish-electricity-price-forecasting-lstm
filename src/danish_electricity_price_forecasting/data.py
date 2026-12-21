"""Dataset retrieval and loading utilities."""

import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


def download_data(
    project_root: Path,
    raw_path: str,
    source_url: str,
    dvc_remote: str,
) -> Path:
    """Retrieve data using DVC or the public OPSD source."""
    data_path = project_root / raw_path

    if data_path.is_file():
        print(f"Dataset already available: {data_path}")
        return data_path

    data_path.parent.mkdir(parents=True, exist_ok=True)
    dvc_file = data_path.with_name(data_path.name + ".dvc")

    print("Attempting DVC data retrieval...")

    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "dvc",
                "pull",
                str(dvc_file.relative_to(project_root)),
                "-r",
                dvc_remote,
            ],
            cwd=project_root,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"DVC retrieval unavailable: {exc}")

    if not data_path.is_file():
        print("Downloading dataset from public OPSD source...")
        temporary_path = data_path.with_name(data_path.name + ".part")

        try:
            with (
                urlopen(source_url, timeout=60) as response,
                temporary_path.open("wb") as destination,
            ):
                shutil.copyfileobj(response, destination)

            temporary_path.replace(data_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    print(f"Dataset available: {data_path}")
    return data_path


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load hourly Danish electricity data from the OPSD CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(
        csv_path,
        usecols=lambda column: column == "utc_timestamp" or column.startswith("DK_"),
    )

    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)

    df = df.sort_values("utc_timestamp").reset_index(drop=True)

    required_columns = [
        "DK_1_price_day_ahead",
        "DK_2_price_day_ahead",
    ]

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    return df
