"""Compare four ways of handling rare fraud, using the same model and the same data.

Everything is scored on validation data. The test set is not touched here.

Usage: python imbalance.py credit|online [--balances]
"""

import json
import sys
from pathlib import Path

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud.data import SEED, features, load, split
from fraud.evaluate import best_threshold, metrics

RESULTS = Path(__file__).parent / "results"


def model(**settings):
    return XGBClassifier(random_state=SEED, eval_metric="logloss", **settings)


def main(name, balances):
    train, val, _ = split(load(name))
    X_train, y_train = features(train, balances)
    X_val, y_val = features(val, balances)
    genuine_per_fraud = float((y_train == 0).sum() / y_train.sum())

    # imblearn's pipeline resamples while fitting only, so validation rows are never changed.
    methods = {
        "Undersampling": make_pipeline(RandomUnderSampler(random_state=SEED), model()),
        "SMOTE": make_pipeline(
            StandardScaler(), SMOTE(sampling_strategy=0.1, random_state=SEED), model()
        ),
        "Class weights": model(scale_pos_weight=genuine_per_fraud),
        "No balancing": model(),
    }
    results = {}
    print(f"{name}{' with balance columns' if balances else ''}: {', '.join(X_train)}")
    for label, method in methods.items():
        scores = method.fit(X_train, y_train).predict_proba(X_val)[:, 1]
        default = metrics(y_val, scores, 0.5)
        tuned = metrics(y_val, scores, best_threshold(y_val, scores))
        results[label] = {"at_0.5": default, "at_best_threshold": tuned}
        print(
            f"{label:14} PR AUC {tuned['pr_auc']:.3f}"
            f" | cut-off 0.5: precision {default['precision']:.3f} recall {default['recall']:.3f}"
            f" | cut-off {tuned['threshold']:.3f}: precision {tuned['precision']:.3f}"
            f" recall {tuned['recall']:.3f}"
        )

    RESULTS.mkdir(exist_ok=True)
    suffix = "_with_balances" if balances else ""
    path = RESULTS / f"{name}_imbalance{suffix}.json"
    path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    name, *options = sys.argv[1:] or [""]
    if name not in ("credit", "online") or options not in ([], ["--balances"]):
        sys.exit(__doc__)
    main(name, balances=bool(options))