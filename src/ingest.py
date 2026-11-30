"""Fetch the synthetic API payloads, flatten JSON, and load the SQLite copy."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests
from sqlalchemy import create_engine

from config import API_BASE_URL, DATABASE_DIR, RAW_DIR, REPORTS_DIR

ENDPOINTS = ["customers", "subscriptions", "invoices", "usage", "tickets", "churn-events"]

CUSTOMER_RENAME = {
    "id": "customer_id",
    "profile_name": "name",
    "profile_city": "city",
    "profile_segment": "segment",
    "contact_email": "email",
    "contact_phone": "phone",
}
SUBSCRIPTION_RENAME = {
    "id": "subscription_id",
    "billing_monthly_charge": "monthly_charge",
    "billing_currency": "currency",
}
TICKET_RENAME = {"ticket_id": "ticket_id", "notes": "support_notes"}


def fetch(endpoint: str, params: dict | None = None, base_url: str = API_BASE_URL) -> list[dict]:
    """Call a REST endpoint and require a 200 response before continuing."""
    response = requests.get(f"{base_url}/{endpoint}", params=params or {}, timeout=15)
    if response.status_code != 200:
        raise RuntimeError(f"GET /{endpoint} returned {response.status_code}")
    payload = response.json()
    return payload.get("data", [])


def _frame_from_records(records: list[dict], nested: bool = False, sep: str = "_") -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    return pd.json_normalize(records, sep=sep) if nested else pd.DataFrame(records)


def load_from_api(base_url: str = API_BASE_URL) -> dict[str, pd.DataFrame]:
    raw = {endpoint: fetch(endpoint, base_url=base_url) for endpoint in ENDPOINTS}

    customers = _frame_from_records(raw["customers"], nested=True).rename(
        columns=CUSTOMER_RENAME
    )
    subscriptions = _frame_from_records(raw["subscriptions"], nested=True).rename(
        columns=SUBSCRIPTION_RENAME
    )
    invoices = _frame_from_records(raw["invoices"])
    usage = _frame_from_records(raw["usage"])
    tickets = _frame_from_records(raw["tickets"]).rename(columns=TICKET_RENAME)
    churn_events = _frame_from_records(raw["churn-events"])

    return {
        "customers": customers,
        "subscriptions": subscriptions,
        "invoices": invoices,
        "usage_monthly": usage,
        "support_tickets": tickets,
        "churn_events": churn_events,
    }


def load_from_local() -> dict[str, pd.DataFrame]:
    """Fallback used when the mock API is not running."""
    customers = pd.json_normalize(
        json.loads((RAW_DIR / "customers.json").read_text(encoding="utf-8")), sep="_"
    ).rename(columns=CUSTOMER_RENAME)
    subscriptions = pd.json_normalize(
        json.loads((RAW_DIR / "subscriptions.json").read_text(encoding="utf-8")), sep="_"
    ).rename(columns=SUBSCRIPTION_RENAME)
    return {
        "customers": customers,
        "subscriptions": subscriptions,
        "invoices": pd.read_csv(RAW_DIR / "invoices.csv"),
        "usage_monthly": pd.read_csv(RAW_DIR / "usage_monthly.csv"),
        "support_tickets": pd.read_csv(RAW_DIR / "support_tickets.csv").rename(
            columns=TICKET_RENAME
        ),
        "churn_events": pd.read_csv(RAW_DIR / "churn_events.csv"),
    }


def load_sqlite() -> dict[str, pd.DataFrame]:
    db_path = DATABASE_DIR / "saas_demo.sqlite"
    engine = create_engine(f"sqlite:///{db_path}")
    names = [
        "customers",
        "subscriptions",
        "invoices",
        "usage_monthly",
        "support_tickets",
        "churn_events",
    ]
    return {name: pd.read_sql(f"SELECT * FROM {name}", engine) for name in names}


def load_all(prefer_api: bool = True) -> tuple[dict[str, pd.DataFrame], str]:
    source = ""
    if prefer_api:
        try:
            frames = load_from_api()
            source = f"local mock REST API at {API_BASE_URL}"
        except Exception as exc:  # pragma: no cover - exercised only without API
            frames = load_from_local()
            source = f"local raw files (API unavailable: {exc})"
    else:
        frames = load_from_local()
        source = "local raw files"

    lines = ["Data acquisition report", f"Source: {source}"]
    for name, frame in frames.items():
        lines.append(f"{name}: {frame.shape[0]} rows x {frame.shape[1]} columns")

    sql_frames = load_sqlite()
    lines.append(f"SQLite tables loaded: {len(sql_frames)}")
    Path(REPORTS_DIR).mkdir(parents=True, exist_ok=True)
    (Path(REPORTS_DIR) / "acquisition_report.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return frames, source


if __name__ == "__main__":
    loaded, used_source = load_all(prefer_api=False)
    print(f"Loaded using: {used_source}")
    for key, value in loaded.items():
        print(key, value.shape)
