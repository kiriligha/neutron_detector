from pathlib import Path

import numpy as np
import pandas as pd


def ensure_directories(*directories: Path) -> None:
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def save_submission(path: Path, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"index": np.arange(len(labels)), "label": labels})
    submission.to_csv(path, index=False, header=False)


def format_summary(labels: np.ndarray) -> str:
    total = len(labels)
    neutron = int(np.sum(labels == 0))
    gamma = int(np.sum(labels == 1))
    noise = int(np.sum(labels == 2))

    return "\n".join([
        "Итоговая разметка",
        f"Нейтроны: {neutron} ({neutron / total:.2%})",
        f"Гамма-кванты: {gamma} ({gamma / total:.2%})",
        f"Шум / неизвестные: {noise} ({noise / total:.2%})",
    ])
