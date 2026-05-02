from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "raw" / "data_set_1.csv"
REPORTS_DIR = ROOT_DIR / "reports" / "figures"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"
MODELS_DIR = ROOT_DIR / "models"
SUBMISSION_PATH = SUBMISSIONS_DIR / "submission.csv"
MODEL_PATH = MODELS_DIR / "classifier.joblib"
RANDOM_STATE = 42
