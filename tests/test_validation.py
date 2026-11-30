import pandas as pd

from config import PROCESSED_DIR, TARGET
from validation import SchemaValidator, leakage_check


def test_schema_validation_passes_on_clean_master():
    master = pd.read_csv(PROCESSED_DIR / "clean_master.csv", parse_dates=["signup_date"])
    validator = SchemaValidator(master)
    results = validator.validate()
    assert results["passed"].all(), results[~results["passed"]].to_string(index=False)


def test_leakage_check_passes():
    master = pd.read_csv(PROCESSED_DIR / "clean_master.csv", parse_dates=["signup_date"])
    features = [
        "tenure_days",
        "monthly_charge",
        "avg_logins_3m",
        "signup_month",
        "support_notes",
    ]
    results = leakage_check(master, features)
    assert results["passed"].all()


def test_target_is_binary_and_imbalanced_not_constant():
    master = pd.read_csv(PROCESSED_DIR / "clean_master.csv")
    values = set(master[TARGET].unique())
    assert values == {0, 1}
    assert 0.05 < master[TARGET].mean() < 0.35
