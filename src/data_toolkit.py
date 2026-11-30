"""Reusable fetch-to-transform toolkit for the synthetic SaaS data."""

from __future__ import annotations

import re
from copy import deepcopy

import numpy as np
import pandas as pd

from config import CATEGORICAL_COLUMNS, OBSERVATION_DATE, PROCESSED_DIR, REPORTS_DIR, TARGET

EMAIL_PATTERN = re.compile(r"^[\w\.\-]+@[\w\-]+\.[a-z]{2,}$")
OBS = pd.Timestamp(OBSERVATION_DATE)


def _title(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.title()


def _to_datetime(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce")


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


class DataToolkit:
    """Fetch, inspect, clean, validate-ready, and shape the raw tables."""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self.raw = deepcopy(frames)
        self.cleaned: dict[str, pd.DataFrame] = {}
        self.master = pd.DataFrame()
        self.inspection = pd.DataFrame()
        self.fixes: dict[str, object] = {}

    def inspect(self) -> pd.DataFrame:
        rows = []
        for name, frame in self.raw.items():
            rows.append(
                {
                    "table": name,
                    "rows": int(frame.shape[0]),
                    "columns": int(frame.shape[1]),
                    "missing_values": int(frame.isna().sum().sum()),
                    "duplicate_rows": int(frame.duplicated().sum()),
                }
            )
        self.inspection = pd.DataFrame(rows)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        details = [self.inspection.to_string(index=False)]
        for name, frame in self.raw.items():
            details.append(f"\n--- {name}: info ---\n")
            details.append(str(frame.dtypes.to_string()))
            details.append(f"\n--- {name}: describe ---\n")
            details.append(frame.describe(include="all").to_string())
        (REPORTS_DIR / "inspection.txt").write_text("\n".join(details), encoding="utf-8")
        return self.inspection

    def clean(self) -> dict[str, pd.DataFrame]:
        customers = self.raw["customers"].copy()
        subscriptions = self.raw["subscriptions"].copy()
        invoices = self.raw["invoices"].copy()
        usage = self.raw["usage_monthly"].copy()
        tickets = self.raw["support_tickets"].copy()
        events = self.raw["churn_events"].copy()

        before = {
            "duplicate_customers": int(customers.duplicated(subset=["customer_id"]).sum()),
            "missing_emails": int(customers["email"].isna().sum()),
            "missing_charges": int(subscriptions["monthly_charge"].isna().sum()),
            "negative_invoices": int((_numeric(invoices["amount"]) < 0).sum()),
            "extreme_logins": int((_numeric(usage["logins"]) > 1000).sum()),
            "missing_notes": int(tickets["support_notes"].isna().sum()),
        }

        # Customers: standardize text and remove injected duplicate identities.
        for column in ("name", "city", "segment", "email", "phone"):
            if column in customers:
                customers[column] = customers[column].astype("string").str.strip()
        for column in ("name", "city"):
            if column in customers:
                customers[column] = _title(customers[column])
        customers["segment"] = customers["segment"].astype("string").str.strip()
        customers["email"] = customers["email"].str.lower()
        invalid_email = ~customers["email"].fillna("").astype(str).str.match(EMAIL_PATTERN.pattern)
        emails_to_impute = int(invalid_email.sum())
        placeholder = "unknown_" + customers["customer_id"].astype(str).str.lower() + "@examplemail.test"
        customers.loc[invalid_email, "email"] = placeholder[invalid_email]
        customers["signup_date"] = _to_datetime(customers["signup_date"])
        customers = customers.drop_duplicates(subset=["customer_id"], keep="first").reset_index(
            drop=True
        )

        # Subscriptions: numeric coercion, charge imputation, sign correction.
        subscriptions["monthly_charge"] = _numeric(subscriptions["monthly_charge"])
        median_charge = subscriptions.groupby("plan")["monthly_charge"].transform("median")
        subscriptions["monthly_charge"] = subscriptions["monthly_charge"].fillna(
            median_charge
        ).fillna(subscriptions["monthly_charge"].median())
        subscriptions["monthly_charge"] = subscriptions["monthly_charge"].abs().round(2)
        subscriptions["start_date"] = _to_datetime(subscriptions["start_date"])
        subscriptions["end_date"] = _to_datetime(subscriptions["end_date"])
        subscriptions["status"] = _title(subscriptions["status"])
        subscriptions["plan"] = _title(subscriptions["plan"])
        subscriptions["contract_type"] = _title(subscriptions["contract_type"])
        subscriptions[TARGET] = _numeric(subscriptions[TARGET]).fillna(0).astype(int)

        # Invoices: fix negative values and missing late-day counts.
        invoices["amount"] = _numeric(invoices["amount"]).abs().round(2)
        invoices["late_days"] = _numeric(invoices["late_days"]).fillna(0).astype(int)
        invoices["invoice_date"] = _to_datetime(invoices["invoice_date"])
        invoices["payment_status"] = _title(invoices["payment_status"])

        # Usage: cap injected extreme values at a robust 99th-percentile ceiling.
        usage["month"] = _to_datetime(usage["month"])
        for column in ("logins", "feature_uses", "session_minutes", "tickets_opened"):
            values = _numeric(usage[column])
            ceiling = values.quantile(0.99)
            usage[column] = values.clip(upper=ceiling).fillna(0).round(0).astype(int)

        # Tickets: fill empty notes for the text pipeline.
        tickets["created_at"] = _to_datetime(tickets["created_at"])
        tickets["category"] = _title(tickets["category"])
        tickets["resolution_hours"] = _numeric(tickets["resolution_hours"])
        tickets["resolution_hours"] = tickets["resolution_hours"].fillna(
            tickets["resolution_hours"].median()
        ).clip(lower=0)
        tickets["support_notes"] = (
            tickets["support_notes"].astype("string").str.strip().replace("", pd.NA)
        )
        tickets["support_notes"] = tickets["support_notes"].fillna("No notes provided")

        for column in ("active_customers", "churned_customers", "churn_rate_pct"):
            events[column] = _numeric(events[column])

        self.cleaned = {
            "customers": customers,
            "subscriptions": subscriptions,
            "invoices": invoices,
            "usage_monthly": usage,
            "support_tickets": tickets,
            "churn_events": events,
        }
        self.fixes = {
            **before,
            "duplicate_customers_after": int(
                customers.duplicated(subset=["customer_id"]).sum()
            ),
            "emails_imputed_with_placeholder": emails_to_impute,
            "missing_emails_after": int(customers["email"].isna().sum()),
            "missing_charges_after": int(subscriptions["monthly_charge"].isna().sum()),
            "negative_invoices_after": int((invoices["amount"] < 0).sum()),
            "extreme_logins_after": int((usage["logins"] > 1000).sum()),
            "missing_notes_after": int((tickets["support_notes"] == "No notes provided").sum()),
        }
        return self.cleaned

    def transform(self) -> pd.DataFrame:
        if not self.cleaned:
            raise RuntimeError("Call clean() before transform().")

        customers = self.cleaned["customers"]
        subscriptions = self.cleaned["subscriptions"]
        invoices = self.cleaned["invoices"]
        usage = self.cleaned["usage_monthly"]
        tickets = self.cleaned["support_tickets"]

        recent_cutoff = OBS - pd.DateOffset(months=2)
        recent_usage = usage[usage["month"] >= recent_cutoff]
        usage_summary = (
            recent_usage.groupby("customer_id")
            .agg(
                avg_logins_3m=("logins", "mean"),
                avg_feature_uses_3m=("feature_uses", "mean"),
                avg_session_minutes_3m=("session_minutes", "mean"),
            )
            .reset_index()
        )
        ticket_counts = (
            usage.groupby("customer_id")["tickets_opened"]
            .sum()
            .reset_index(name="total_tickets")
        )
        invoice_summary = (
            invoices.groupby("customer_id")
            .agg(
                late_payment_count=("late_days", lambda s: int((s > 0).sum())),
                total_invoice_amount=("amount", "sum"),
            )
            .reset_index()
        )
        support_summary = (
            tickets.groupby("customer_id")
            .agg(
                ticket_count_observed=("ticket_id", "count"),
                avg_resolution_hours=("resolution_hours", "mean"),
                support_notes=(
                    "support_notes",
                    lambda s: " | ".join(list(s.astype(str))[:3]),
                ),
            )
            .reset_index()
        )

        master = customers[
            [
                "customer_id",
                "name",
                "city",
                "segment",
                "email",
                "signup_date",
                "consent_flag",
            ]
        ].copy()
        sub_cols = [
            "customer_id",
            "subscription_id",
            "plan",
            "contract_type",
            "monthly_charge",
            "start_date",
            "end_date",
            "status",
            TARGET,
        ]
        master = master.merge(subscriptions[sub_cols], on="customer_id", how="left")
        master = master.merge(usage_summary, on="customer_id", how="left")
        master = master.merge(ticket_counts, on="customer_id", how="left")
        master = master.merge(invoice_summary, on="customer_id", how="left")
        master = master.merge(support_summary, on="customer_id", how="left")

        for column in (
            "avg_logins_3m",
            "avg_feature_uses_3m",
            "avg_session_minutes_3m",
            "total_tickets",
            "late_payment_count",
            "total_invoice_amount",
            "ticket_count_observed",
            "avg_resolution_hours",
            TARGET,
        ):
            master[column] = pd.to_numeric(master[column], errors="coerce").fillna(0)

        master["email_domain"] = master["email"].astype("string").str.split("@").str[-1]
        master["email_domain"] = master["email_domain"].fillna("unknown")
        master["tenure_days"] = (OBS - master["signup_date"]).dt.days.clip(lower=0)
        master["log_total_spend"] = np.log1p(master["total_invoice_amount"])
        master["engagement_ratio"] = master["avg_feature_uses_3m"] / (
            master["avg_logins_3m"] + 1
        )
        master["support_notes"] = master["support_notes"].fillna("No notes provided")
        master["signup_year"] = master["signup_date"].dt.year
        master["signup_month"] = master["signup_date"].dt.month
        master["signup_weekday"] = master["signup_date"].dt.dayofweek
        master["is_weekend_signup"] = (master["signup_weekday"] >= 5).astype(int)
        master["signup_quarter"] = master["signup_date"].dt.quarter
        master[TARGET] = master[TARGET].astype(int)

        for column in CATEGORICAL_COLUMNS:
            master[column] = master[column].fillna("Unknown").astype(str)

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        master.to_csv(PROCESSED_DIR / "clean_master.csv", index=False)
        self.master = master
        return master

    def summary(self) -> str:
        lines = ["Final data-toolkit summary"]
        lines.append(f"Clean rows: {len(self.master)}")
        lines.append(f"Clean columns: {self.master.shape[1]}")
        lines.append(f"Target positive rate: {self.master[TARGET].mean():.2%}")
        for key, value in self.fixes.items():
            lines.append(f"{key}: {value}")
        text = "\n".join(lines)
        (REPORTS_DIR / "cleaning_summary.txt").write_text(text, encoding="utf-8")
        return text


if __name__ == "__main__":
    from ingest import load_all

    frames, source = load_all(prefer_api=False)
    toolkit = DataToolkit(frames)
    toolkit.inspect()
    toolkit.clean()
    toolkit.transform()
    print(toolkit.summary())
