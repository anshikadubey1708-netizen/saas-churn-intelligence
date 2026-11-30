"""Leakage-safe feature engineering and reusable preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_COLUMNS,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    TARGET,
    TRAIN_SPLIT_DATE,
)

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbalancedPipeline

    IMBLEARN_AVAILABLE = True
except Exception:  # pragma: no cover - fallback path
    SMOTE = None  # type: ignore
    ImbalancedPipeline = Pipeline  # type: ignore
    IMBLEARN_AVAILABLE = False


NUMERIC_FEATURES = [
    "tenure_days",
    "monthly_charge",
    "avg_logins_3m",
    "avg_feature_uses_3m",
    "avg_session_minutes_3m",
    "total_tickets",
    "late_payment_count",
    "total_invoice_amount",
    "log_total_spend",
    "engagement_ratio",
    "signup_year",
    "signup_month",
    "signup_weekday",
    "is_weekend_signup",
    "signup_quarter",
    "ticket_count_observed",
    "avg_resolution_hours",
    "logins_lag1",
    "feature_uses_roll3",
]
CATEGORICAL_FEATURES = CATEGORICAL_COLUMNS + ["email_domain"]
TEXT_FEATURE = "support_notes"


def _as_1d(array):
    """ColumnTransformer passes 2D arrays; TfidfVectorizer needs 1D."""
    return np.asarray(array).ravel()


def _to_dense(array):
    """Keep the final matrix dense so tree models and joblib serialization are simple."""
    return array.toarray() if hasattr(array, "toarray") else np.asarray(array)


class FeatureEngineer:
    """Create engineered columns and wrap them in a reusable pipeline."""

    def __init__(self, master: pd.DataFrame, usage: pd.DataFrame | None = None):
        self.master = master.copy()
        self.usage = usage.copy() if usage is not None else None
        self.frame = pd.DataFrame()

    def add_time_features(self) -> pd.DataFrame:
        """Lag and rolling features use only earlier months for each customer."""
        frame = self.master.copy()
        frame["signup_date"] = pd.to_datetime(frame["signup_date"], errors="coerce")

        if self.usage is not None and not self.usage.empty:
            usage = self.usage.copy()
            usage["month"] = pd.to_datetime(usage["month"].astype(str), errors="coerce")
            usage = usage.sort_values(["customer_id", "month"])
            usage["logins_lag1"] = (
                usage.groupby("customer_id")["logins"].shift(1).fillna(0)
            )
            usage["feature_uses_roll3"] = usage.groupby("customer_id")[
                "feature_uses"
            ].transform(lambda s: s.rolling(3, min_periods=1).mean())
            latest = usage.groupby("customer_id").tail(1)[
                ["customer_id", "logins_lag1", "feature_uses_roll3"]
            ]
            frame = frame.merge(latest, on="customer_id", how="left")
        else:
            frame["logins_lag1"] = 0
            frame["feature_uses_roll3"] = frame.get("avg_feature_uses_3m", 0)

        for column in ("logins_lag1", "feature_uses_roll3"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)

        self.frame = frame
        return frame

    @property
    def feature_columns(self) -> list[str]:
        return NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TEXT_FEATURE]

    def split(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        if self.frame.empty:
            self.add_time_features()
        frame = self.frame.sort_values("signup_date").reset_index(drop=True)
        cutoff = pd.Timestamp(TRAIN_SPLIT_DATE)
        train_mask = frame["signup_date"] < cutoff
        train = frame[train_mask].copy()
        test = frame[~train_mask].copy()

        # Guard against an empty split in a regenerated dataset.
        if train.empty or test.empty:
            train = frame.sample(frac=0.75, random_state=SEED)
            test = frame.drop(train.index)

        X_train = train[self.feature_columns]
        X_test = test[self.feature_columns]
        y_train = train[TARGET].astype(int)
        y_test = test[TARGET].astype(int)
        return X_train, X_test, y_train, y_test

    def build_preprocessor(self) -> ColumnTransformer:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        drop="first", handle_unknown="ignore", sparse_output=False
                    ),
                ),
            ]
        )
        text_pipeline = Pipeline(
            [
                (
                    "flatten",
                    FunctionTransformer(
                        _as_1d, validate=False, feature_names_out="one-to-one"
                    ),
                ),
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=60,
                        ngram_range=(1, 2),
                        min_df=2,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "dense",
                    FunctionTransformer(
                        _to_dense, validate=False, feature_names_out="one-to-one"
                    ),
                ),
            ]
        )
        return ColumnTransformer(
            [
                ("num", numeric_pipeline, NUMERIC_FEATURES),
                ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
                ("text", text_pipeline, [TEXT_FEATURE]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    def build_model_pipeline(self, model):
        """Preprocessing -> SMOTE -> model in one object; SMOTE sees train only."""
        if IMBLEARN_AVAILABLE:
            return ImbalancedPipeline(
                [
                    ("prep", self.build_preprocessor()),
                    (
                        "smote",
                        SMOTE(random_state=SEED, sampling_strategy="auto", k_neighbors=3),
                    ),
                    ("model", model),
                ]
            )
        return Pipeline([("prep", self.build_preprocessor()), ("model", model)])

    def demonstrate_smote(self) -> pd.DataFrame:
        """Print/export class counts before and after SMOTE on training data only."""
        X_train, _, y_train, _ = self.split()
        preprocessor = self.build_preprocessor()
        transformed = preprocessor.fit_transform(X_train)
        before = y_train.value_counts().sort_index()

        if IMBLEARN_AVAILABLE:
            sampler = SMOTE(random_state=SEED, sampling_strategy="auto", k_neighbors=3)
            _, resampled_y = sampler.fit_resample(transformed, y_train)
            after = pd.Series(resampled_y).value_counts().sort_index()
            method = "SMOTE"
        else:
            after = before.copy()
            method = "not applied (imbalanced-learn unavailable)"

        report = pd.DataFrame(
            {
                "class": ["stayed (0)", "churned (1)"],
                "before": [int(before.get(0, 0)), int(before.get(1, 0))],
                "after": [int(after.get(0, 0)), int(after.get(1, 0))],
            }
        )
        report["method"] = method
        report.to_csv(REPORTS_DIR / "smote_class_counts.csv", index=False)
        return report

    def save_model_ready(self) -> pd.DataFrame:
        if self.frame.empty:
            self.add_time_features()
        output = self.frame[
            self.feature_columns + [TARGET, "customer_id", "signup_date"]
        ].copy()
        cutoff = pd.Timestamp(TRAIN_SPLIT_DATE)
        output["split"] = np.where(
            output["signup_date"] < cutoff, "train", "test"
        )
        output.to_csv(PROCESSED_DIR / "model_ready.csv", index=False)
        return output


if __name__ == "__main__":
    master = pd.read_csv(
        PROCESSED_DIR / "clean_master.csv", parse_dates=["signup_date"]
    )
    usage = pd.read_csv(PROCESSED_DIR.parent / "raw" / "usage_monthly.csv")
    engineer = FeatureEngineer(master, usage)
    engineer.add_time_features()
    prepare = engineer.save_model_ready()
    print(engineer.demonstrate_smote().to_string(index=False))
    print(prepare["split"].value_counts().to_string())
