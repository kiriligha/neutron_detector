from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler


@dataclass
class SignalFeatures:
    valid_indices: np.ndarray
    valid_signals: np.ndarray
    normalized_signals: np.ndarray
    amplitudes: np.ndarray
    valid_amplitudes: np.ndarray
    features: np.ndarray
    scaled_features: np.ndarray
    log_charge: np.ndarray
    psd: np.ndarray
    rise_time: np.ndarray
    pca_components: np.ndarray
    noise_threshold: float
    labels: np.ndarray


def prepare_signals(raw_waves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    baselines = np.median(raw_waves[:, :15], axis=1).reshape(-1, 1)
    signals = baselines - raw_waves
    amplitudes = np.max(signals, axis=1)
    return signals, amplitudes


def find_artifacts(signals: np.ndarray, amplitudes: np.ndarray) -> tuple[np.ndarray, float]:
    noise_std = np.std(signals[:, -20:], axis=1)
    noise_threshold = 4.0 * np.median(noise_std)
    low_amplitude = amplitudes < noise_threshold
    saturation = amplitudes > np.percentile(amplitudes, 99.8)
    pile_up = np.zeros(len(signals), dtype=bool)

    for index in np.where(~low_amplitude)[0]:
        peaks, _ = find_peaks(signals[index], height=amplitudes[index] * 0.3, distance=10)
        pile_up[index] = len(peaks) > 1

    return low_amplitude | saturation | pile_up, noise_threshold


def calculate_psd(signals: np.ndarray) -> np.ndarray:
    peaks = np.argmax(signals, axis=1)
    total_charge = np.sum(signals, axis=1)
    tail_charge = np.array([
        np.sum(signal[min(len(signal), peak + 12):])
        for signal, peak in zip(signals, peaks)
    ])

    with np.errstate(divide="ignore", invalid="ignore"):
        psd = tail_charge / total_charge
    return np.nan_to_num(psd, nan=-1.0, posinf=-1.0, neginf=-1.0)


def filter_valid_events(signals: np.ndarray, amplitudes: np.ndarray) -> tuple[np.ndarray, float]:
    artifacts, noise_threshold = find_artifacts(signals, amplitudes)
    temporary_indices = np.where(~artifacts)[0]
    temporary_psd = calculate_psd(signals[temporary_indices])

    low_psd = np.zeros(len(signals), dtype=bool)
    low_psd[temporary_indices] = temporary_psd < 0.02

    valid_indices = np.where(~(artifacts | low_psd))[0]
    return valid_indices, noise_threshold


def extract_physics_features(signals: np.ndarray, amplitudes: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    peaks = np.argmax(signals, axis=1)
    time = np.arange(signals.shape[1])

    total_charge = []
    tail_charge = []
    centers = []
    rise_times = []
    fwhm = []

    for signal, peak, amplitude in zip(signals, peaks, amplitudes):
        total = np.sum(signal)
        tail_start = min(len(signal), peak + 12)
        tail = np.sum(signal[tail_start:])
        threshold_10 = 0.1 * amplitude
        threshold_50 = 0.5 * amplitude
        above_threshold = np.where(signal[:peak + 1] > threshold_10)[0]

        total_charge.append(total)
        tail_charge.append(tail)
        centers.append(np.sum(time * signal) / total if total > 1 else 0)
        rise_times.append(peak - above_threshold[0] if len(above_threshold) else 0)
        fwhm.append(np.sum(signal > threshold_50))

    total_charge = np.clip(np.asarray(total_charge), 1, None)
    tail_charge = np.asarray(tail_charge)
    log_charge = np.log1p(total_charge)
    psd = np.clip(tail_charge / total_charge, 0, 1)
    centers = np.asarray(centers)
    rise_times = np.asarray(rise_times)
    fwhm = np.asarray(fwhm)
    log_amplitude = np.log1p(np.clip(amplitudes, 1e-6, None))

    features = np.column_stack([log_charge, psd, centers, rise_times, fwhm, log_amplitude])
    values = {
        "log_charge": log_charge,
        "psd": psd,
        "rise_time": rise_times,
    }
    return features, values


def extract_pca_features(signals: np.ndarray, amplitudes: np.ndarray, n_components: int = 7) -> tuple[np.ndarray, np.ndarray]:
    safe_amplitudes = np.clip(amplitudes, 1e-6, None)
    normalized = np.nan_to_num(signals / safe_amplitudes[:, None])
    component_count = min(n_components, len(normalized))
    pca = PCA(n_components=max(component_count, 1), random_state=42)
    components = pca.fit_transform(normalized)

    if component_count < n_components:
        padding = np.zeros((len(normalized), n_components - component_count))
        components = np.column_stack([components, padding])

    return normalized, components


def build_features(raw_waves: np.ndarray) -> SignalFeatures:
    signals, amplitudes = prepare_signals(raw_waves)
    valid_indices, noise_threshold = filter_valid_events(signals, amplitudes)
    valid_signals = signals[valid_indices]
    valid_amplitudes = amplitudes[valid_indices]

    base_features, values = extract_physics_features(valid_signals, valid_amplitudes)
    normalized_signals, pca_components = extract_pca_features(valid_signals, valid_amplitudes)
    features = np.column_stack([base_features, pca_components])
    scaled_features = RobustScaler().fit_transform(features)

    labels = np.full(len(raw_waves), 2, dtype=int)

    return SignalFeatures(
        valid_indices=valid_indices,
        valid_signals=valid_signals,
        normalized_signals=normalized_signals,
        amplitudes=amplitudes,
        valid_amplitudes=valid_amplitudes,
        features=features,
        scaled_features=scaled_features,
        log_charge=values["log_charge"],
        psd=values["psd"],
        rise_time=values["rise_time"],
        pca_components=pca_components,
        noise_threshold=noise_threshold,
        labels=labels,
    )
