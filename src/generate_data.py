"""Generate a deterministic, fully synthetic SaaS churn dataset.

No real customer data, live API, or downloaded dataset is used. All records are
created from fixed lists and a seeded random number generator.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATABASE_DIR,
    DATA_DIR,
    ENVIRONMENT_INFO,
    N_CUSTOMERS,
    OBSERVATION_DATE,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
)

OBS = pd.Timestamp(OBSERVATION_DATE)

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Meera", "Arjun", "Neha", "Kabir", "Isha",
    "Vikram", "Ananya", "Dev", "Riya", "Nikhil", "Sneha", "Aditya", "Pooja",
]
LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Iyer", "Reddy", "Nair", "Kulkarni", "Singh",
    "Mehta", "Joshi", "Rao", "Desai", "Pillai", "Khan", "Bose", "Ghosh",
]
CITIES = ["Bengaluru", "Hyderabad", "Pune", "Mumbai", "Chennai", "Delhi", "Kolkata"]
SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]
PLANS = ["Basic", "Standard", "Premium"]
PLAN_PROBS = [0.35, 0.45, 0.20]
CONTRACTS = ["Monthly", "Annual", "Two-Year"]
CONTRACT_PROBS = [0.55, 0.30, 0.15]
EMAIL_DOMAINS = ["examplemail.test", "samplecorp.test", "demomail.test"]

NOTE_TEMPLATES = [
    "Login redirect issue after password reset",
    "Requested a copy of the latest invoice",
    "Dashboard export button is slow",
    "Feature request for custom date filter",
    "Billing page shows an old card",
    "Team member could not access workspace",
    "Weekly usage summary looks incorrect",
    "Asked how to upgrade the current plan",
    "Mobile session drops during peak hours",
]

PAYMENT_STATUSES = ["Paid", "Paid", "Paid", "Late", "Failed"]


def _write_json(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_records = json.loads(
        pd.DataFrame(records).to_json(orient="records", date_format="iso")
    )
    path.write_text(json.dumps(clean_records, indent=2), encoding="utf-8")


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _random_signup(rng: np.random.Generator) -> pd.Timestamp:
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2025-11-30")
    return start + pd.Timedelta(days=int(rng.integers(0, (end - start).days + 1)))


def generate() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(SEED)

    customers: list[dict] = []
    for i in range(1, N_CUSTOMERS + 1):
        first = str(rng.choice(FIRST_NAMES))
        last = str(rng.choice(LAST_NAMES))
        signup = _random_signup(rng)
        plan = str(rng.choice(PLANS, p=PLAN_PROBS))
        contract = str(rng.choice(CONTRACTS, p=CONTRACT_PROBS))
        customer_id = f"CUST_{i:05d}"
        customers.append(
            {
                "id": customer_id,
                "profile": {
                    "name": f"{first} {last}",
                    "city": str(rng.choice(CITIES)),
                    "segment": str(rng.choice(SEGMENTS, p=[0.45, 0.35, 0.20])),
                },
                "contact": {
                    "email": f"{first.lower()}.{last.lower()}{i}@{str(rng.choice(EMAIL_DOMAINS))}",
                    "phone": f"+91-9{rng.integers(100000000, 999999999)}",
                },
                "signup_date": signup.strftime("%Y-%m-%d"),
                "consent_flag": int(rng.random() > 0.03),
                "plan": plan,
                "contract_type": contract,
            }
        )

    plan_charge = {"Basic": 19.0, "Standard": 49.0, "Premium": 99.0}
    usage_rows: list[dict] = []
    invoice_rows: list[dict] = []

    for customer in customers:
        cid = customer["id"]
        signup = pd.Timestamp(customer["signup_date"])
        plan = customer["plan"]
        contract = customer["contract_type"]
        base_charge = plan_charge[plan] * {
            "Monthly": 1.0,
            "Annual": 0.9,
            "Two-Year": 0.82,
        }[contract]
        monthly_charge = round(base_charge * rng.uniform(0.92, 1.12), 2)

        months = pd.period_range(
            signup.to_period("M"), OBS.to_period("M"), freq="M"
        )
        for month in months:
            month_ts = month.to_timestamp()
            season = 1.0 + 0.12 * np.sin(month_ts.month / 12 * 2 * np.pi)
            contract_factor = 1.05 if contract == "Monthly" else 0.92
            base_logins = {"Basic": 8, "Standard": 18, "Premium": 30}[plan]
            logins = int(max(0, rng.poisson(base_logins * season * contract_factor)))
            feature_uses = int(max(0, rng.poisson(logins * rng.uniform(0.8, 1.7))))
            session_minutes = int(max(4, rng.normal(logins * 11 + 20, 22)))
            tickets_opened = int(
                rng.poisson(
                    {"Basic": 1.2, "Standard": 0.8, "Premium": 0.5}[plan]
                    * (1.25 if contract == "Monthly" else 0.8)
                )
            )
            usage_rows.append(
                {
                    "customer_id": cid,
                    "month": str(month),
                    "logins": logins,
                    "feature_uses": feature_uses,
                    "session_minutes": session_minutes,
                    "tickets_opened": tickets_opened,
                }
            )

            payment_status = str(rng.choice(PAYMENT_STATUSES))
            late_days = int(rng.integers(1, 15)) if payment_status == "Late" else 0
            if payment_status == "Failed":
                late_days = int(rng.integers(5, 30))
            amount = round(monthly_charge + float(rng.normal(0, 1.5)), 2)
            invoice_rows.append(
                {
                    "invoice_id": f"INV_{cid[-5:]}_{month}",
                    "customer_id": cid,
                    "invoice_date": month_ts.strftime("%Y-%m-%d"),
                    "amount": max(0.0, amount),
                    "payment_status": payment_status,
                    "late_days": late_days,
                    "payment_method": str(rng.choice(["Card", "UPI", "Bank Transfer"])),
                }
            )

        customer["billing"] = {
            "monthly_charge": monthly_charge,
            "currency": "INR",
        }

    usage = pd.DataFrame(usage_rows)
    invoices = pd.DataFrame(invoice_rows)

    # Aggregate only information available at/before the observation date.
    cutoff = OBS - pd.DateOffset(months=2)
    usage["month_ts"] = pd.to_datetime(usage["month"].astype(str))
    recent = usage[usage["month_ts"] >= cutoff]
    recent_summary = (
        recent.groupby("customer_id")
        .agg(
            avg_logins_3m=("logins", "mean"),
            avg_feature_uses_3m=("feature_uses", "mean"),
            avg_session_minutes_3m=("session_minutes", "mean"),
        )
        .reset_index()
    )
    ticket_summary = (
        usage.groupby("customer_id")["tickets_opened"].sum().reset_index(name="total_tickets")
    )
    invoice_summary = (
        invoices.groupby("customer_id")
        .agg(
            late_payment_count=("late_days", lambda s: int((s > 0).sum())),
            total_invoice_amount=("amount", "sum"),
        )
        .reset_index()
    )

    risk_base = pd.DataFrame(
        [
            {
                "customer_id": c["id"],
                "plan": c["plan"],
                "contract_type": c["contract_type"],
                "segment": c["profile"]["segment"],
                "signup_date": c["signup_date"],
            }
            for c in customers
        ]
    )
    risk_base = risk_base.merge(recent_summary, on="customer_id", how="left")
    risk_base = risk_base.merge(ticket_summary, on="customer_id", how="left")
    risk_base = risk_base.merge(invoice_summary, on="customer_id", how="left")
    risk_base["tenure_days"] = (
        OBS - pd.to_datetime(risk_base["signup_date"])
    ).dt.days

    risk = (
        -0.06
        + 0.22 * (risk_base["plan"] == "Basic").astype(float)
        + 0.18 * (risk_base["contract_type"] == "Monthly").astype(float)
        + 0.020 * risk_base["late_payment_count"].fillna(0)
        + 0.010 * (risk_base["total_tickets"].fillna(0) - 4).clip(lower=0)
        - 0.006 * risk_base["avg_logins_3m"].fillna(0)
        + 0.03 * (risk_base["segment"] == "SMB").astype(float)
    ).clip(0.01, 0.90)
    risk_base["churned_next_30_days"] = rng.binomial(1, risk.to_numpy())

    risk_lookup = risk_base.set_index("customer_id")
    subscriptions: list[dict] = []
    tickets: list[dict] = []

    for customer in customers:
        cid = customer["id"]
        churned = int(risk_lookup.loc[cid, "churned_next_30_days"])
        if churned:
            end_date = OBS + pd.Timedelta(days=int(rng.integers(1, 31)))
            status = "cancelled"
        else:
            end_date = OBS + pd.Timedelta(days=int(rng.integers(120, 800)))
            status = "active"

        subscriptions.append(
            {
                "id": f"SUB_{cid[-5:]}",
                "customer_id": cid,
                "plan": customer["plan"],
                "contract_type": customer["contract_type"],
                "billing": customer["billing"],
                "start_date": customer["signup_date"],
                "end_date": end_date.strftime("%Y-%m-%d"),
                "status": status,
                "churned_next_30_days": churned,
            }
        )

        n_notes = int(risk_lookup.loc[cid, "total_tickets"])
        for note_idx in range(min(n_notes, 12)):
            created = OBS - pd.Timedelta(days=int(rng.integers(0, 180)))
            tickets.append(
                {
                    "ticket_id": f"TKT_{cid[-5:]}_{note_idx + 1:02d}",
                    "customer_id": cid,
                    "created_at": created.strftime("%Y-%m-%d"),
                    "category": str(
                        rng.choice(["Billing", "Access", "Feature", "Performance"])
                    ),
                    "notes": str(rng.choice(NOTE_TEMPLATES)),
                    "resolution_hours": round(float(rng.exponential(18) + 1), 2),
                }
            )

    subscriptions_df = pd.DataFrame(subscriptions)
    tickets_df = pd.DataFrame(tickets)
    usage = usage.drop(columns="month_ts")

    # ------------------------------------------------------------------
    # Inject deliberate, documented data-quality problems.
    # ------------------------------------------------------------------
    customers_df = pd.json_normalize(customers, sep="_")

    duplicate_idx = rng.choice(len(customers_df), size=12, replace=False)
    duplicates = customers_df.iloc[duplicate_idx].copy()
    customers_df = pd.concat([customers_df, duplicates], ignore_index=True)

    email_idx = rng.choice(len(customers_df), size=28, replace=False)
    customers_df.loc[email_idx[:18], "contact_email"] = None
    customers_df.loc[email_idx[18:], "contact_email"] = "not-an-email"

    text_idx = rng.choice(len(customers_df), size=70, replace=False)
    customers_df.loc[text_idx, "profile_city"] = customers_df.loc[
        text_idx, "profile_city"
    ].str.lower()
    customers_df.loc[text_idx, "profile_city"] = "  " + customers_df.loc[
        text_idx, "profile_city"
    ].astype(str) + "  "

    charge_idx = rng.choice(len(subscriptions_df), size=12, replace=False)
    subscriptions_df.loc[charge_idx[:7], "billing_monthly_charge"] = np.nan
    subscriptions_df.loc[charge_idx[7:], "billing_monthly_charge"] = -abs(
        subscriptions_df.loc[charge_idx[7:], "billing_monthly_charge"]
    )

    invoice_idx = rng.choice(len(invoices), size=60, replace=False)
    invoices.loc[invoice_idx[:35], "amount"] = -abs(invoices.loc[invoice_idx[:35], "amount"])
    invoices.loc[invoice_idx[35:], "late_days"] = np.nan

    usage_idx = rng.choice(len(usage), size=9, replace=False)
    usage.loc[usage_idx[:5], "logins"] = 5000
    usage.loc[usage_idx[5:], "feature_uses"] = 9000

    ticket_idx = rng.choice(len(tickets_df), size=35, replace=False)
    tickets_df.loc[ticket_idx, "notes"] = None

    # Synthetic monthly churn-event series for time-series analysis.
    churn_months = pd.period_range("2024-01", "2026-01", freq="M")
    events = []
    for month in churn_months:
        active = int((pd.to_datetime(risk_base["signup_date"]) <= month.to_timestamp()).sum())
        if month.year == 2026:
            churned = int(risk_base["churned_next_30_days"].sum())
        else:
            churned = max(1, int(active * rng.uniform(0.012, 0.028)))
        events.append(
            {
                "month": str(month),
                "active_customers": active,
                "churned_customers": min(churned, active),
            }
        )
    churn_events = pd.DataFrame(events)
    churn_events["churn_rate_pct"] = (
        100 * churn_events["churned_customers"] / churn_events["active_customers"]
    ).round(2)

    frames = {
        "customers": customers_df,
        "subscriptions": subscriptions_df,
        "invoices": invoices,
        "usage_monthly": usage,
        "support_tickets": tickets_df,
        "churn_events": churn_events,
        "risk_base": risk_base,
    }
    return frames


def persist(frames: dict[str, pd.DataFrame]) -> dict:
    _write_json(frames["customers"].to_dict("records"), RAW_DIR / "customers.json")
    _write_json(
        frames["subscriptions"].to_dict("records"), RAW_DIR / "subscriptions.json"
    )
    _write_csv(frames["invoices"], RAW_DIR / "invoices.csv")
    _write_csv(frames["usage_monthly"], RAW_DIR / "usage_monthly.csv")
    _write_csv(frames["support_tickets"], RAW_DIR / "support_tickets.csv")
    _write_csv(frames["churn_events"], RAW_DIR / "churn_events.csv")

    db_path = DATABASE_DIR / "saas_demo.sqlite"
    if db_path.exists():
        db_path.unlink()
    connection = sqlite3.connect(db_path)
    try:
        for name in (
            "customers",
            "subscriptions",
            "invoices",
            "usage_monthly",
            "support_tickets",
            "churn_events",
        ):
            sql_frame = frames[name].copy()
            for column in sql_frame.columns:
                if sql_frame[column].map(lambda value: isinstance(value, (dict, list))).any():
                    sql_frame[column] = sql_frame[column].map(
                        lambda value: json.dumps(value) if isinstance(value, (dict, list)) else value
                    )
            sql_frame.to_sql(name, connection, index=False)
    finally:
        connection.close()

    manifest = {
        "generator": "src/generate_data.py",
        "seed": SEED,
        "n_customers": N_CUSTOMERS,
        "observation_date": OBSERVATION_DATE,
        "environment": ENVIRONMENT_INFO,
        "file_hashes": {},
    }
    for path in sorted(RAW_DIR.glob("*")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["file_hashes"][path.name] = digest
    manifest["class_balance"] = {
        str(key): int(value)
        for key, value in frames["subscriptions"][
            "churned_next_30_days"
        ].value_counts().items()
    }
    manifest_path = PROCESSED_DIR / "generation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames = generate()
    manifest = persist(frames)
    print("Synthetic data generated.")
    print(f"Customers: {len(frames['customers'])}")
    print(f"Subscriptions: {len(frames['subscriptions'])}")
    print(f"Usage rows: {len(frames['usage_monthly'])}")
    print(f"Class balance: {manifest['class_balance']}")
    return manifest


if __name__ == "__main__":
    main()
