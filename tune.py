"""Search for better XGBoost settings and lock them in before the final test.

Usage: python tune.py credit|online
"""

import json
import sys
from pathlib import Path

from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from xgboost import XGBClassifier

from fraud.data import SEED, features, load, split

RESULTS = Path(__file__).parent / "results"
SEARCH = {
    "n_estimators": randint(100, 401),
    "max_depth": randint(3, 11),
    "learning_rate": loguniform(0.02, 0.3),
    "min_child_weight": randint(1, 21),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
}


def main(name):
    train, val, _ = split(load(name))
    X_train, y_train = features(train)
    X_val, y_val = features(val)
    genuine_per_fraud = float((y_train == 0).sum() / y_train.sum())
    model = XGBClassifier(
        scale_pos_weight=genuine_per_fraud, random_state=SEED, eval_metric="logloss"
    )

    # Credit has few frauds, so average over 3 folds. Online is big enough for one hold-out.
    if name == "credit":
        folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    else:
        folds = StratifiedShuffleSplit(1, test_size=0.25, random_state=SEED)
    search = RandomizedSearchCV(
        model, SEARCH, n_iter=25, scoring="average_precision", cv=folds, random_state=SEED
    )
    search.fit(X_train, y_train)

    def val_score(fitted):
        return float(average_precision_score(y_val, fitted.predict_proba(X_val)[:, 1]))

    default_score = val_score(model.fit(X_train, y_train))
    tuned_score = val_score(search.best_estimator_)
    # Keep the default settings unless tuning really helped on validation data.
    settings = search.best_params_ if tuned_score > default_score else {}
    print(f"{name}: default PR AUC {default_score:.3f}, tuned {tuned_score:.3f}")
    print("settings kept:", {k: round(float(v), 3) for k, v in settings.items()} or "default")

    result = {
        "default_pr_auc": default_score,
        "tuned_pr_auc": tuned_score,
        "settings": {"scale_pos_weight": genuine_per_fraud, **settings},
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}_tuning.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("credit", "online"):
        sys.exit(__doc__)
    main(sys.argv[1])