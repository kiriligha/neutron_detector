from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_average_shapes(path: Path, signals: np.ndarray, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))

    if np.any(labels == 0):
        plt.plot(np.mean(signals[labels == 0], axis=0), label="Нейтрон", linewidth=2)
    if np.any(labels == 1):
        plt.plot(np.mean(signals[labels == 1], axis=0), label="Гамма-квант", linewidth=2, linestyle="--")

    plt.title("Средняя форма сигнала")
    plt.xlabel("Время")
    plt.ylabel("Амплитуда")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xlim(0, min(150, signals.shape[1]))
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_psd_energy(path: Path, log_charge: np.ndarray, psd: np.ndarray, labels: np.ndarray) -> None:
    plt.figure(figsize=(10, 8))
    plt.scatter(log_charge[labels == 1], psd[labels == 1], s=10, alpha=0.5, label="Gamma", edgecolors="none")
    plt.scatter(log_charge[labels == 0], psd[labels == 0], s=10, alpha=0.5, label="Neutron", edgecolors="none")
    plt.title("PSD Parameter vs Energy")
    plt.xlabel("Log(Total Charge)")
    plt.ylabel("PSD (Tail/Total)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.ylim(-0.05, 1.0)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_feature_distributions(path: Path, log_charge: np.ndarray, psd: np.ndarray, rise_time: np.ndarray, labels: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].hist(log_charge[labels == 0], bins=50, alpha=0.6, label="Neutron", density=True)
    axes[0].hist(log_charge[labels == 1], bins=50, alpha=0.6, label="Gamma", density=True)
    axes[0].set_title("Log Energy Distribution")
    axes[0].set_xlabel("Log(Q)")
    axes[0].legend()

    axes[1].hist(psd[labels == 0], bins=50, alpha=0.6, label="Neutron", density=True)
    axes[1].hist(psd[labels == 1], bins=50, alpha=0.6, label="Gamma", density=True)
    axes[1].set_title("PSD Distribution")
    axes[1].set_xlabel("PSD")

    axes[2].hist(rise_time[labels == 0], bins=30, alpha=0.6, label="Neutron", density=True)
    axes[2].hist(rise_time[labels == 1], bins=30, alpha=0.6, label="Gamma", density=True)
    axes[2].set_title("Rise Time Distribution")
    axes[2].set_xlabel("Samples")

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_pca_space(path: Path, components: np.ndarray, labels: np.ndarray) -> None:
    plt.figure(figsize=(10, 8))
    plt.scatter(components[labels == 1, 0], components[labels == 1, 1], s=10, alpha=0.5, label="Gamma")
    plt.scatter(components[labels == 0, 0], components[labels == 0, 1], s=10, alpha=0.5, label="Neutron")
    plt.title("PCA Component Space")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_filtering(path: Path, amplitudes: np.ndarray, valid_amplitudes: np.ndarray, noise_threshold: float) -> None:
    plt.figure(figsize=(10, 6))
    plt.hist(amplitudes, bins=100, log=True, label="Все события")
    plt.hist(valid_amplitudes, bins=100, log=True, alpha=0.7, label="Валидные события")
    plt.axvline(noise_threshold, linestyle="--", label="Порог")
    plt.title("Фильтрация")
    plt.xlabel("Амплитуда")
    plt.ylabel("Количество")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_all_figures(output_dir: Path, features, labels: np.ndarray) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_average_shapes(output_dir / "fig1_avg_shapes.png", features.normalized_signals, labels)
    save_psd_energy(output_dir / "fig2_psd_energy.png", features.log_charge, features.psd, labels)
    save_feature_distributions(output_dir / "fig3_features.png", features.log_charge, features.psd, features.rise_time, labels)
    save_pca_space(output_dir / "fig4_pca.png", features.pca_components, labels)
    save_filtering(output_dir / "fig5_filtering.png", features.amplitudes, features.valid_amplitudes, features.noise_threshold)
