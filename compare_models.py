"""Compare three models, each using class weights, on validation data.

Usage: python compare_models.py credit|online
"""

import json
import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud.data import SEED, features, load, split
from fraud.evaluate import best_threshold, metrics

RESULTS = Path(__file__).parent / "results"


def main(name):
    train, val, _ = split(load(name))
    X_train, y_train = features(train)
    X_val, y_val = features(val)
    genuine_per_fraud = float((y_train == 0).sum() / y_train.sum())

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        # Each tree sees 20% of the rows, which keeps 3.8 million rows within memory.
        "Random Forest": RandomForestClassifier(
            max_samples=0.2,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            scale_pos_weight=genuine_per_fraud, random_state=SEED, eval_metric="logloss"
        ),
    }
    results = {}
    print(name)
    for label, model in models.items():
        scores = model.fit(X_train, y_train).predict_proba(X_val)[:, 1]
        results[label] = m = metrics(y_val, scores, best_threshold(y_val, scores))
        print(
            f"{label:20} PR AUC {m['pr_auc']:.3f}  precision {m['precision']:.3f}"
            f"  recall {m['recall']:.3f}"
        )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}_models.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("credit", "online"):
        sys.exit(__doc__)
    main(sys.argv[1])