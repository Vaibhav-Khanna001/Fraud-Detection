"""Measure two ways the online dataset gives away the answer.

Usage: python leaks.py
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from fraud.data import SEED, features, load, split

RESULTS = Path(__file__).parent / "results"


def emptied_account(df):
    """True where a payment is exactly the sender's balance and leaves nothing."""
    return (
        (df["amount"] > 0)
        & (df["amount"] == df["oldbalanceOrg"])
        & (df["newbalanceOrig"] == 0)
    )


def score_on_later_payments(df, X):
    """Train on the earliest 75% of payments and return PR AUC on the rest."""
    early = df["step"] <= df["step"].quantile(0.75)
    y = df["fraud"]
    genuine_per_fraud = float((y[early] == 0).sum() / y[early].sum())
    model = XGBClassifier(
        scale_pos_weight=genuine_per_fraud, random_state=SEED, eval_metric="logloss"
    )
    model.fit(X[early], y[early])
    return float(average_precision_score(y[~early], model.predict_proba(X[~early])[:, 1]))


def main():
    df = load("online")
    rule, fraud = emptied_account(df), df["fraud"] == 1
    result = {
        "rule_frauds_caught": int((rule & fraud).sum()),
        "rule_false_alarms": int((rule & ~fraud).sum()),
        "frauds": int(fraud.sum()),
    }
    print(
        f"One rule on the balance columns catches {result['rule_frauds_caught']} of"
        f" {result['frauds']} frauds, with {result['rule_false_alarms']} false alarms"
    )

    train, val, _ = split(df)
    past = pd.concat([train, val])  # the test set stays out of this
    X, _ = features(past)
    clock = X.drop(columns="hour").assign(step=past["step"])
    result["later_pr_auc_running_clock"] = score_on_later_payments(past, clock)
    result["later_pr_auc_hour_of_day"] = score_on_later_payments(past, X)
    print(f"Later payments, running clock: PR AUC {result['later_pr_auc_running_clock']:.3f}")
    print(f"Later payments, hour of day:   PR AUC {result['later_pr_auc_hour_of_day']:.3f}")

    (RESULTS / "online_leaks.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
