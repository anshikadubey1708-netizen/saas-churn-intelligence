"""Train, evaluate, serialize, and track models with MLflow."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import (
    MLFLOW_DB,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    TARGET,
    TRAIN_SPLIT_DATE,
)
from feature_engineer import FeatureEngineer

try:
    import mlflow
    import mlflow.sklearn

    MLFLOW_AVAILABLE = True
except Exception:  # pragma: no cover - fallback path
    MLFLOW_AVAILABLE = False


MODELS = {
    "logistic_regression": lambda: LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=SEED
    ),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    ),
    "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.08, random_state=SEED
    ),
}


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.5
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
    }


def choose_threshold(pipeline, X_train, y_train) -> float:
    """Tune the probability cutoff using training folds only, never the test set."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    candidates = np.linspace(0.15, 0.60, 10)
    scores = [f1_score(y_train, (oof >= threshold).astype(int)) for threshold in candidates]
    return float(candidates[int(np.argmax(scores))])


def train_all(engineer: FeatureEngineer | None = None) -> pd.DataFrame:
    if engineer is None:
        master = pd.read_csv(
            PROCESSED_DIR / "clean_master.csv", parse_dates=["signup_date"]
        )
        usage = pd.read_csv(PROCESSED_DIR.parent / "raw" / "usage_monthly.csv")
        engineer = FeatureEngineer(master, usage)
        engineer.add_time_features()

    X_train, X_test, y_train, y_test = engineer.split()
    split_info = pd.DataFrame(
        [
            {"split": "train", "rows": len(X_train), "positives": int(y_train.sum())},
            {"split": "test", "rows": len(X_test), "positives": int(y_test.sum())},
        ]
    )
    split_info.to_csv(REPORTS_DIR / "train_test_split.csv", index=False)

    if MLFLOW_AVAILABLE:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

    rows = []
    fitted = {}
    for name, factory in MODELS.items():
        model = factory()
        pipeline = engineer.build_model_pipeline(model)
        threshold = choose_threshold(pipeline, X_train, y_train)
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        metrics = compute_metrics(y_test, predictions, probabilities)
        metrics["decision_threshold"] = round(threshold, 2)

        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        cm_path = REPORTS_DIR / f"confusion_matrix_{name}.csv"
        pd.DataFrame(
            cm,
            index=["actual_stayed", "actual_churned"],
            columns=["pred_stayed", "pred_churned"],
        ).to_csv(cm_path)

        if MLFLOW_AVAILABLE:
            with mlflow.start_run(run_name=name):
                mlflow.set_tags(
                    {
                        "dataset": "synthetic-saas-churn",
                        "split": f"temporal:{TRAIN_SPLIT_DATE}",
                        "model_family": name,
                    }
                )
                mlflow.log_params(
                    {
                        "model": name,
                        "seed": SEED,
                        "train_rows": len(X_train),
                        "test_rows": len(X_test),
                        "text_features": 60,
                        "decision_threshold": threshold,
                        "resampling": "SMOTE" if "smote" in pipeline.named_steps else "none",
                        **{
                            f"model__{key}": str(value)
                            for key, value in model.get_params().items()
                        },
                    }
                )
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(str(cm_path))
                try:
                    mlflow.sklearn.log_model(
                        pipeline, name="model", serialization_format="cloudpickle"
                    )
                except TypeError:
                    mlflow.sklearn.log_model(pipeline, artifact_path="model")
        else:
            (REPORTS_DIR / "mlflow_status.txt").write_text(
                "MLflow unavailable; metrics were exported to CSV/JSON only.",
                encoding="utf-8",
            )

        rows.append({"model": name, **metrics})
        fitted[name] = (pipeline, predictions)

    results = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    results.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    (REPORTS_DIR / "model_metrics.json").write_text(
        json.dumps(results.to_dict("records"), indent=2), encoding="utf-8"
    )

    best_name = results.iloc[0]["model"]
    best_pipeline, best_predictions = fitted[best_name]
    model_path = MODELS_DIR / "best_churn_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)

    reloaded = joblib.load(model_path)
    reload_preds = reloaded.predict(X_test.head(10))
    same = bool(np.array_equal(reload_preds, best_predictions[:10]))
    (REPORTS_DIR / "model_reload_check.txt").write_text(
        f"Best model: {best_name}\nSerialized to: {model_path}\n"
        f"Reload predictions match original: {same}\n",
        encoding="utf-8",
    )

    summary = [
        "Model training summary",
        f"MLflow tracking URI: {MLFLOW_TRACKING_URI if MLFLOW_AVAILABLE else 'unavailable'}",
        f"MLflow DB exists: {MLFLOW_DB.exists()}",
        split_info.to_string(index=False),
        "",
        results.to_string(index=False),
        "",
        f"Best by F1: {best_name}",
    ]
    (REPORTS_DIR / "training_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    return results


if __name__ == "__main__":
    train_all()
