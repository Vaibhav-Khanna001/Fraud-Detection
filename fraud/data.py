"""Load the two fraud datasets and split them so no test row is seen in training."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent.parent / "data"
SEED = 42
BALANCES = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def load(name):
    """Return one dataset with its label in a column called "fraud"."""
    if name == "credit":
        df = pd.read_csv(DATA / "creditcard.csv")
        return df.rename(columns={"Class": "fraud"})
    if name == "online":
        # Account IDs and isFlaggedFraud (an existing rule's answer) are never loaded.
        columns = ["step", "type", "amount", *BALANCES, "isFraud"]
        df = pd.read_csv(DATA / "PS_20174392719_1491204439457_log.csv", usecols=columns)
        df = pd.get_dummies(df, columns=["type"], dtype=int)
        return df.rename(columns={"isFraud": "fraud"})
    raise ValueError(f"Unknown dataset: {name}")


def without_rows_in(df, *others):
    """Drop the rows of df that also appear, value for value, in any other frame."""
    row_hash = pd.util.hash_pandas_object
    seen = pd.concat([row_hash(other, index=False) for other in others])
    return df[~row_hash(df, index=False).isin(seen)]


def split(df):
    """Split 60/20/20 with the same fraud rate, then remove rows shared between parts."""
    rest, test = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["fraud"]
    )
    train, val = train_test_split(
        rest, test_size=0.25, random_state=SEED, stratify=rest["fraud"]
    )
    val = without_rows_in(val, test)
    train = without_rows_in(train, val, test)
    return train, val, test


def features(df, balances=False):
    """Return X and y. Balance columns leak the answer, so they are off by default."""
    X = df.drop(columns="fraud")
    # Both files count time from the first payment. A model can memorise those exact
    # moments, which is no help on future payments, so keep only the hour of the day.
    if "step" in X:
        X["hour"] = X.pop("step") % 24
    if "Time" in X:
        X["hour"] = X.pop("Time") // 3600 % 24
    if not balances:
        X = X.drop(columns=BALANCES, errors="ignore")
    return X, df["fraud"]