from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
TARGET = "PlacedOrNot"
SEEDS = (42, 7, 2024)

CANDIDATES = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Naive Bayes": GaussianNB(),
    "KNN": KNeighborsClassifier(n_neighbors=15),
    "SVM (RBF)": SVC(C=1.0, gamma="scale"),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42),
    "HistGradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_depth=4, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, eval_metric="logloss", random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42),
}


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "collegePlace.csv")
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()

    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical),
    ])

    rows = []
    for protocol in ("acak", "grouped"):
        splitter = StratifiedKFold if protocol == "acak" else StratifiedGroupKFold
        for name, model in CANDIDATES.items():
            scores = {"accuracy": [], "f1_macro": [], "roc_auc": []}
            for seed in SEEDS:
                cv = splitter(n_splits=10, shuffle=True, random_state=seed)
                result = cross_validate(
                    Pipeline([("prep", preprocessor), ("model", model)]),
                    X, y, cv=cv, scoring=list(scores),
                    groups=groups if protocol == "grouped" else None,
                    n_jobs=-1,
                )
                for metric in scores:
                    scores[metric].extend(result[f"test_{metric}"])
            row = {"protokol": protocol, "model": name}
            for metric, values in scores.items():
                row[f"{metric}_mean"] = np.mean(values)
                row[f"{metric}_std"] = np.std(values)
            rows.append(row)

    table = pd.DataFrame(rows).sort_values(["protokol", "f1_macro_mean"], ascending=[True, False])
    output = ROOT / "reports" / "model_screening.csv"
    output.parent.mkdir(exist_ok=True)
    table.to_csv(output, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
