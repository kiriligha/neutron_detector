import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def create_pseudo_labels(features: np.ndarray, scaled_features: np.ndarray, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    energy = features[:, 0]
    high_energy_mask = energy > np.median(energy)

    if np.sum(high_energy_mask) < 2:
        high_energy_mask = np.ones(len(energy), dtype=bool)

    physical_features = features[high_energy_mask][:, [0, 1]]
    physical_features = StandardScaler().fit_transform(physical_features)

    if len(physical_features) < 2:
        return high_energy_mask, np.zeros(len(physical_features), dtype=int)

    clusters = GaussianMixture(n_components=2, random_state=random_state).fit_predict(physical_features)
    psd = features[high_energy_mask][:, 1]
    mean_psd = [np.mean(psd[clusters == cluster]) for cluster in range(2)]
    neutron_cluster = int(np.argmax(mean_psd))
    labels = np.where(clusters == neutron_cluster, 0, 1)
    return high_energy_mask, labels


def train_classifier(scaled_features: np.ndarray, train_mask: np.ndarray, labels: np.ndarray, random_state: int = 42):
    classifier = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        l2_regularization=1.0,
        random_state=random_state,
    )
    classifier.fit(scaled_features[train_mask], labels)
    return classifier


def predict_labels(classifier, scaled_features: np.ndarray) -> np.ndarray:
    predictions = classifier.predict(scaled_features)
    neutron_count = np.sum(predictions == 0)
    gamma_count = np.sum(predictions == 1)

    if gamma_count > neutron_count:
        predictions = 1 - predictions

    return predictions.astype(int)
