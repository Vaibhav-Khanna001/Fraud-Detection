import numpy as np
import pandas as pd

from fraud.data import BALANCES, features, split


def sample():
    """1,000 rows with 10% fraud, where every row appears twice."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"amount": rng.random(500), "fraud": [1] * 50 + [0] * 450})
    return pd.concat([df, df], ignore_index=True)


def test_no_row_is_shared_between_parts():
    train, val, test = (set(part["amount"]) for part in split(sample()))
    assert not train & test
    assert not val & test
    assert not train & val


def test_test_set_keeps_its_size_and_fraud_rate():
    _, _, test = split(sample())
    assert len(test) == 200
    assert test["fraud"].sum() == 20


def test_balances_and_label_are_not_features_by_default():
    df = pd.DataFrame({name: [1.0] for name in ["amount", *BALANCES, "fraud"]})
    assert list(features(df)[0]) == ["amount"]
    assert list(features(df, balances=True)[0]) == ["amount", *BALANCES]


def test_running_time_becomes_hour_of_day():
    online = pd.DataFrame({"step": [25], "fraud": [0]})
    credit = pd.DataFrame({"Time": [90000.0], "fraud": [0]})  # 25 hours in seconds
    assert features(online)[0].to_dict("list") == {"hour": [1]}
    assert features(credit)[0].to_dict("list") == {"hour": [1]}