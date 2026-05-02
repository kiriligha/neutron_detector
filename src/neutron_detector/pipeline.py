import joblib

from .config import DATA_PATH, MODEL_PATH, RANDOM_STATE, REPORTS_DIR, SUBMISSION_PATH, SUBMISSIONS_DIR, MODELS_DIR
from .data import load_dataset
from .features import build_features
from .modeling import create_pseudo_labels, predict_labels, train_classifier
from .plots import save_all_figures
from .utils import ensure_directories, format_summary, save_submission



ensure_directories(REPORTS_DIR, SUBMISSIONS_DIR, MODELS_DIR)
data, raw_waves = load_dataset(DATA_PATH)
features = build_features(raw_waves)
train_mask, pseudo_labels = create_pseudo_labels(features.features, features.scaled_features, RANDOM_STATE)
classifier = train_classifier(features.scaled_features, train_mask, pseudo_labels, RANDOM_STATE)
valid_labels = predict_labels(classifier, features.scaled_features)

final_labels = features.labels.copy()
final_labels[features.valid_indices] = valid_labels

save_submission(SUBMISSION_PATH, final_labels)
save_all_figures(REPORTS_DIR, features, valid_labels)
joblib.dump(classifier, MODEL_PATH)

print(f"Загружено событий: {len(data)}")
print(f"Полезных сигналов: {len(features.valid_indices)}")
print(format_summary(final_labels))
print(f"Предсказания сохранены: {SUBMISSION_PATH}")
print(f"Модель сохранена: {MODEL_PATH}")
print(f"Графики сохранены: {REPORTS_DIR}")
