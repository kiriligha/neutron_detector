from pathlib import Path

import numpy as np
import pandas as pd


def detect_column_count(path: Path, default: int = 504) -> int:
    try:
        with path.open("r", encoding="utf-8") as file:
            next(file)
            row = next(file)
        count = len(row.strip().split(";"))
        return count if count > 100 else default
    except Exception:
        return default


def build_column_names(column_count: int) -> list[str]:
    service_columns = ["BOARD", "CHANNEL", "TIMETAG", "ENERGY", "ENERGYSHORT", "FLAGS"]
    signal_columns = [f"S_{index}" for index in range(column_count - len(service_columns))]
    return service_columns + signal_columns


def load_dataset(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {path}")

    column_count = detect_column_count(path)
    column_names = build_column_names(column_count)
    data = pd.read_csv(path, sep=";", names=column_names, header=0, engine="c")
    waves = data.iloc[:, 6:].to_numpy(dtype=float)
    return data, waves
