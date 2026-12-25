"""Score the final model on the test set, next to a simple baseline.

The baseline is default XGBoost with undersampling and a 0.5 cut-off, on the same features.

Usage: python final.py credit|online
"""

import json
import sys
from pathlib import Path

from imblearn.pipeline import make_pipeline
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier

from fraud.data import SEED, features, load, split
from fraud.evaluate import best_threshold, intervals, metrics

RESULTS = Path(__file__).parent / "results"


def model(**settings):
    return XGBClassifier(random_state=SEED, eval_metric="logloss", **settings)


def main(name):
    settings = json.loads((RESULTS / f"{name}_tuning.json").read_text())["settings"]
    train, val, test = split(load(name))
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = map(features, (train, val, test))

    simple = make_pipeline(RandomUnderSampler(random_state=SEED), model())
    simple.fit(X_train, y_train)
    baseline = metrics(y_test, simple.predict_proba(X_test)[:, 1], 0.5)

    tuned = model(**settings).fit(X_train, y_train)
    threshold = best_threshold(y_val, tuned.predict_proba(X_val)[:, 1])
    final = metrics(y_test, tuned.predict_proba(X_test)[:, 1], threshold)
    final["intervals_95"] = intervals(final)

    print(f"{name}: {len(test)} test payments, {y_test.sum()} frauds")
    for label, m in (("Baseline", baseline), ("Final", final)):
        print(
            f"{label:9} precision {m['precision']:.3f}  recall {m['recall']:.3f}"
            f"  F1 {m['f1']:.3f}  PR AUC {m['pr_auc']:.3f}"
            f"  caught {m['frauds_caught']}  false alarms {m['false_alarms']}"
        )
    for key, (low, high) in final["intervals_95"].items():
        print(f"final {key} is likely between {low:.3f} and {high:.3f}")

    result = {"baseline": baseline, "final": final}
    (RESULTS / f"{name}_final.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("credit", "online"):
        sys.exit(__doc__)
    main(sys.argv[1])
