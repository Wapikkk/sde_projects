from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "collegePlace.csv"
DEFAULT_TARGET = "PlacedOrNot"
SCREENING_PATH = ROOT_DIR / "reports" / "model_screening.csv"

DEFAULT_SEED = 42
MAX_CLASSES = 20

PROTOCOL_GROUPED = "Grouped (anti-leakage)"
PROTOCOL_RANDOM = "Stratified acak"
PROTOCOLS = (PROTOCOL_GROUPED, PROTOCOL_RANDOM)

SCALERS = ("StandardScaler", "MinMaxScaler", "RobustScaler", "Tanpa scaling")

METRICS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced Accuracy",
    "precision": "Precision (macro)",
    "recall": "Recall (macro)",
    "f1": "F1 (macro)",
    "roc_auc": "ROC AUC",
}
