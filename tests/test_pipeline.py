import joblib
import numpy as np
import pandas as pd

from config import MODELS_DIR, PROCESSED_DIR, RAW_DIR
from feature_engineer import FeatureEngineer


def test_serialized_pipeline_reloads_and_predicts():
    path = MODELS_DIR / "best_churn_pipeline.joblib"
    assert path.exists()
    model = joblib.load(path)

    master = pd.read_csv(PROCESSED_DIR / "clean_master.csv", parse_dates=["signup_date"])
    usage = pd.read_csv(RAW_DIR / "usage_monthly.csv")
    engineer = FeatureEngineer(master, usage)
    engineer.add_time_features()
    X_train, X_test, _, _ = engineer.split()
    sample = X_test.head(5)

    predictions = model.predict(sample)
    assert len(predictions) == len(sample)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_model_metrics_have_required_keys():
    metrics = pd.read_csv(
        PROCESSED_DIR.parent.parent / "outputs" / "reports" / "model_comparison.csv"
    )
    required = {"model", "accuracy", "precision", "recall", "f1", "roc_auc"}
    assert required.issubset(set(metrics.columns))
    assert len(metrics) >= 3
