import pandas as pd

from config import PROCESSED_DIR, RAW_DIR, TARGET
from feature_engineer import FeatureEngineer


def _engineer():
    master = pd.read_csv(PROCESSED_DIR / "clean_master.csv", parse_dates=["signup_date"])
    usage = pd.read_csv(RAW_DIR / "usage_monthly.csv")
    engineer = FeatureEngineer(master, usage)
    engineer.add_time_features()
    return engineer


def test_lag_features_are_non_negative_and_present():
    engineer = _engineer()
    frame = engineer.frame
    assert "logins_lag1" in frame.columns
    assert "feature_uses_roll3" in frame.columns
    assert (frame["logins_lag1"] >= 0).all()
    assert (frame["feature_uses_roll3"] >= 0).all()


def test_feature_columns_exclude_target_and_post_outcome_fields():
    engineer = _engineer()
    columns = engineer.feature_columns
    assert TARGET not in columns
    assert "end_date" not in columns
    assert "status" not in columns


def test_temporal_split_is_non_empty():
    engineer = _engineer()
    X_train, X_test, y_train, y_test = engineer.split()
    assert len(X_train) > 0 and len(X_test) > 0
    assert set(y_train.unique()).issubset({0, 1})
    assert set(y_test.unique()).issubset({0, 1})
