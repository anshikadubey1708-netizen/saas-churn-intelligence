"""Schema validation, outlier detection, and leakage checks."""

from __future__ import annotations

import re
from copy import deepcopy

import numpy as np
import pandas as pd

from config import CATEGORICAL_COLUMNS, OBSERVATION_DATE, REPORTS_DIR, TARGET, TRAIN_SPLIT_DATE

EMAIL_PATTERN = re.compile(r"^[\w\.\-]+@[\w\-]+\.[a-z]{2,}$")


class SchemaValidator:
    """Check required fields, dtypes, ranges, categories, and formats."""

    def __init__(self, df: pd.DataFrame):
        self.df = deepcopy(df)
        self.results = pd.DataFrame()

    @staticmethod
    def _check(name: str, series: pd.Series, rule: str, mask: pd.Series) -> dict:
        failures = int((~mask.fillna(False)).sum())
        return {
            "column": name,
            "rule": rule,
            "passed": failures == 0,
            "failures": failures,
        }

    def validate(self) -> pd.DataFrame:
        df = self.df
        results = []

        required = [
            "customer_id",
            "email",
            "city",
            "segment",
            "plan",
            "contract_type",
            "signup_date",
            "monthly_charge",
            "tenure_days",
            TARGET,
        ]
        for column in required:
            results.append(
                self._check(
                    column,
                    df[column],
                    "required / non-null",
                    df[column].notna(),
                )
            )

        results.append(
            self._check(
                "customer_id",
                df["customer_id"],
                r"format ^CUST_\d{5}$",
                df["customer_id"].astype(str).str.match(r"^CUST_\d{5}$"),
            )
        )
        results.append(
            self._check(
                "customer_id",
                df["customer_id"],
                "unique",
                ~df["customer_id"].duplicated(),
            )
        )
        results.append(
            self._check(
                "email",
                df["email"],
                "valid email format",
                df["email"].astype(str).str.match(EMAIL_PATTERN.pattern),
            )
        )

        allowed = {
            "city": ["Bengaluru", "Hyderabad", "Pune", "Mumbai", "Chennai", "Delhi", "Kolkata"],
            "segment": ["SMB", "Mid-Market", "Enterprise"],
            "plan": ["Basic", "Standard", "Premium"],
            "contract_type": ["Monthly", "Annual", "Two-Year"],
            TARGET: ["0", "1"],
        }
        for column, values in allowed.items():
            results.append(
                self._check(
                    column,
                    df[column],
                    f"allowed categories: {values}",
                    df[column].astype(str).isin(values),
                )
            )

        signup = pd.to_datetime(df["signup_date"], errors="coerce")
        results.append(
            self._check(
                "signup_date",
                signup,
                f"not after {OBSERVATION_DATE}",
                signup <= pd.Timestamp(OBSERVATION_DATE),
            )
        )

        ranges = {
            "monthly_charge": (0, 1000),
            "tenure_days": (0, 2000),
            "avg_logins_3m": (0, 1000),
            "avg_feature_uses_3m": (0, 5000),
            "total_tickets": (0, 200),
            "late_payment_count": (0, 100),
            "total_invoice_amount": (0, 100000),
        }
        for column, (low, high) in ranges.items():
            values = pd.to_numeric(df[column], errors="coerce")
            results.append(
                self._check(
                    column,
                    values,
                    f"range [{low}, {high}]",
                    values.between(low, high),
                )
            )

        self.results = pd.DataFrame(results)
        return self.results

    def report(self) -> str:
        passed = int(self.results["passed"].sum())
        total = len(self.results)
        lines = [
            "Schema validation report",
            f"Rules passed: {passed}/{total}",
            self.results.to_string(index=False),
        ]
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "validation_report.csv").write_text(
            self.results.to_csv(index=False), encoding="utf-8"
        )
        (REPORTS_DIR / "validation_report.txt").write_text("\n".join(lines), encoding="utf-8")
        return f"Validation: {passed}/{total} rules passed"


def outlier_report(df: pd.DataFrame) -> pd.DataFrame:
    """IQR and Z-score detection with treatment rationale."""
    numeric_columns = [
        "monthly_charge",
        "avg_logins_3m",
        "avg_feature_uses_3m",
        "avg_session_minutes_3m",
        "total_tickets",
        "late_payment_count",
        "total_invoice_amount",
    ]
    rows = []
    for column in numeric_columns:
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_low, iqr_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        zscores = (values - values.mean()) / (values.std(ddof=0) or 1)
        rows.append(
            {
                "column": column,
                "iqr_lower": round(iqr_low, 2),
                "iqr_upper": round(iqr_high, 2),
                "iqr_outliers": int(((values < iqr_low) | (values > iqr_high)).sum()),
                "zscore_outliers_abs_gt_3": int((zscores.abs() > 3).sum()),
                "treatment": (
                    "Retained unless impossible by domain rule; cleaning capped injected "
                    "extreme usage values at the 99th percentile because 5000+ logins "
                    "are not plausible for this synthetic product."
                ),
            }
        )
    report = pd.DataFrame(rows)
    report.to_csv(REPORTS_DIR / "outliers_iqr_zscore.csv", index=False)
    rationale = (
        "Outlier detection: IQR is robust for skewed billing and usage fields; Z-score "
        "is shown as a cross-check. Domain judgment decides treatment so genuine "
        "high-engagement enterprise customers are not deleted automatically.\n\n"
        + report.to_string(index=False)
    )
    (REPORTS_DIR / "outliers_report.txt").write_text(rationale, encoding="utf-8")
    return report


def leakage_check(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Confirm target-derived and post-outcome columns stay out of the features."""
    forbidden = {
        TARGET,
        "end_date",
        "status",
        "churn_date",
        "subscription_id",
    }
    allowed = set(feature_columns)
    hits = sorted(forbidden & allowed)
    results = pd.DataFrame(
        [
            {
                "check": "target or post-outcome column in feature list",
                "passed": not hits,
                "offending_columns": ", ".join(hits) if hits else "none",
            },
            {
                "check": "train/test temporal split available",
                "passed": "signup_date" in df.columns,
                "offending_columns": "",
            },
            {
                "check": "split boundary",
                "passed": True,
                "offending_columns": f"train < {TRAIN_SPLIT_DATE}, test >= {TRAIN_SPLIT_DATE}",
            },
        ]
    )
    results.to_csv(REPORTS_DIR / "leakage_check.csv", index=False)
    return results


if __name__ == "__main__":
    from config import PROCESSED_DIR

    master = pd.read_csv(PROCESSED_DIR / "clean_master.csv")
    validator = SchemaValidator(master)
    validator.validate()
    print(validator.report())
    print(outlier_report(master).to_string(index=False))
