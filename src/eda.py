"""Exploratory analysis, automated-profile fallback, and static figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR, TARGET

sns.set_theme(style="whitegrid", palette="deep")


def _savefig(name: str) -> Path:
    path = FIGURES_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    return path


def run_eda(master: pd.DataFrame, events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = master.describe(include="all").T
    summary.to_csv(REPORTS_DIR / "eda_descriptive_summary.csv")

    by_plan = (
        master.groupby("plan")
        .agg(
            customers=("customer_id", "count"),
            churn_rate_pct=(TARGET, lambda s: round(100 * s.mean(), 2)),
            avg_monthly_charge=("monthly_charge", "mean"),
            avg_logins_3m=("avg_logins_3m", "mean"),
        )
        .round(2)
        .reset_index()
    )
    by_contract = (
        master.groupby("contract_type")
        .agg(
            customers=("customer_id", "count"),
            churn_rate_pct=(TARGET, lambda s: round(100 * s.mean(), 2)),
            avg_tenure_days=("tenure_days", "mean"),
        )
        .round(2)
        .reset_index()
    )
    by_city = (
        master.groupby("city")
        .agg(
            customers=("customer_id", "count"),
            churn_rate_pct=(TARGET, lambda s: round(100 * s.mean(), 2)),
        )
        .round(2)
        .reset_index()
    )
    churn_plan_crosstab = pd.crosstab(master["plan"], master[TARGET], margins=True)

    numeric_for_corr = master.select_dtypes(include="number").drop(
        columns=["customer_id"], errors="ignore"
    )
    correlation = numeric_for_corr.corr(numeric_only=True).round(3)
    correlation.to_csv(REPORTS_DIR / "correlation_matrix.csv")

    for name, frame in {
        "eda_by_plan.csv": by_plan,
        "eda_by_contract.csv": by_contract,
        "eda_by_city.csv": by_city,
        "eda_crosstab_plan_target.csv": churn_plan_crosstab,
    }.items():
        frame.to_csv(REPORTS_DIR / name)

    # Chart 1: churn by plan.
    plt.figure(figsize=(7, 4.2))
    sns.barplot(data=by_plan, x="plan", y="churn_rate_pct", hue="plan", legend=False)
    plt.title("Basic-plan customers churn at the highest rate")
    plt.xlabel("Plan")
    plt.ylabel("Churn rate (%)")
    for index, value in enumerate(by_plan["churn_rate_pct"]):
        plt.text(index, value + 0.3, f"{value:.1f}%", ha="center")
    _savefig("churn_by_plan.png")

    # Chart 2: monthly churn trend.
    events = events.copy()
    events["month_ts"] = pd.to_datetime(events["month"].astype(str))
    events = events.sort_values("month_ts")
    plt.figure(figsize=(9, 4.2))
    plt.plot(events["month_ts"], events["churn_rate_pct"], marker="o", linewidth=2)
    plt.title("Monthly churn rate stays in a narrow 1–3% band")
    plt.xlabel("Month")
    plt.ylabel("Churn rate (%)")
    plt.xticks(rotation=45, ha="right")
    _savefig("monthly_churn_trend.png")

    # Chart 3: charge vs engagement.
    plt.figure(figsize=(7, 4.5))
    sns.scatterplot(
        data=master,
        x="avg_logins_3m",
        y="monthly_charge",
        hue=TARGET,
        alpha=0.7,
        s=35,
    )
    plt.title("Low-login, high-charge customers show visible churn concentration")
    plt.xlabel("Average logins in last 3 months")
    plt.ylabel("Monthly charge")
    _savefig("charge_vs_usage.png")

    # Chart 4: support-ticket distribution.
    plt.figure(figsize=(7, 4.2))
    sns.histplot(
        data=master, x="total_tickets", hue=TARGET, bins=20, multiple="dodge"
    )
    plt.title("Customers with more support tickets churn more often")
    plt.xlabel("Total support tickets opened")
    plt.ylabel("Customers")
    _savefig("support_tickets_distribution.png")

    # Chart 5: correlation heatmap.
    top_corr = correlation[TARGET].drop(labels=[TARGET], errors="ignore").abs()
    top_cols = top_corr.nlargest(8).index.tolist()
    plt.figure(figsize=(7.5, 5.5))
    sns.heatmap(
        correlation.loc[top_cols + [TARGET], top_cols + [TARGET]],
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
    )
    plt.title("Target correlation: engagement and billing signals lead")
    _savefig("correlation_heatmap.png")

    strongest = top_corr.idxmax()
    finding = (
        f"Basic-plan customers churn at {by_plan.loc[by_plan['plan'] == 'Basic', 'churn_rate_pct'].iloc[0]:.1f}% "
        f"and the strongest numeric correlate of churn is {strongest} "
        f"(r={top_corr.max():.2f})."
    )
    text = [
        "Exploratory data analysis summary",
        f"Rows analysed: {len(master)}",
        f"Columns analysed: {master.shape[1]}",
        f"Overall churn rate: {100 * master[TARGET].mean():.2f}%",
        finding,
        "",
        by_plan.to_string(index=False),
        "",
        by_contract.to_string(index=False),
        "",
        "Crosstab: churn by plan",
        churn_plan_crosstab.to_string(),
    ]
    (REPORTS_DIR / "eda_summary.txt").write_text("\n".join(text), encoding="utf-8")
    write_profile(master)
    return {
        "by_plan": by_plan,
        "by_contract": by_contract,
        "by_city": by_city,
        "crosstab": churn_plan_crosstab,
        "correlation": correlation,
    }


def write_profile(df: pd.DataFrame) -> str:
    """Use ydata-profiling when available; otherwise create a lightweight profile."""
    html_path = REPORTS_DIR / "automated_profile.html"
    try:
        from ydata_profiling import ProfileReport  # type: ignore

        ProfileReport(
            df,
            title="SaaS Churn Synthetic Data Profile",
            minimal=True,
            explorative=False,
        ).to_file(html_path)
        method = "ydata-profiling"
    except Exception as exc:
        styled = df.describe(include="all").T.to_html(classes="table table-striped")
        missing = df.isna().sum().to_frame("missing").to_html()
        html_path.write_text(
            "<html><head><title>Lightweight profile</title></head><body>"
            "<h1>Automated Profile (fallback)</h1>"
            f"<p>ydata-profiling unavailable: {exc}</p>"
            f"<h2>Descriptive statistics</h2>{styled}"
            f"<h2>Missing values</h2>{missing}</body></html>",
            encoding="utf-8",
        )
        method = "pandas fallback"
    (REPORTS_DIR / "profile_method.txt").write_text(method, encoding="utf-8")
    return method


if __name__ == "__main__":
    master = pd.read_csv(PROCESSED_DIR / "clean_master.csv", parse_dates=["signup_date"])
    events = pd.read_csv(PROCESSED_DIR.parent / "raw" / "churn_events.csv")
    results = run_eda(master, events)
    print(results["by_plan"].to_string(index=False))
