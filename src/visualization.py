"""Interactive Plotly dashboard and BI/storytelling artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import DASHBOARD_DIR, DOCS_DIR, FIGURES_DIR, REPORTS_DIR, TARGET

DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


class DashboardBuilder:
    """Explore, analyze, visualize, lay out, and tell the dashboard story."""

    def __init__(self, master: pd.DataFrame, events: pd.DataFrame):
        self.master = master.copy()
        self.events = events.copy()
        self.kpis: dict[str, float | int] = {}

    def analyze(self) -> dict[str, float | int]:
        self.events["month_ts"] = pd.to_datetime(self.events["month"].astype(str))
        latest = self.events.sort_values("month_ts").iloc[-1]
        self.kpis = {
            "customers": int(len(self.master)),
            "churn_rate_pct": round(100 * self.master[TARGET].mean(), 2),
            "avg_monthly_charge": round(float(self.master["monthly_charge"].mean()), 2),
            "latest_monthly_churn_pct": float(latest["churn_rate_pct"]),
            "at_risk_customers": int(self.master[TARGET].sum()),
        }
        return self.kpis

    def build_plotly_dashboard(self) -> Path:
        m = self.master
        by_plan = (
            m.groupby("plan")[TARGET].mean().mul(100).round(2).sort_values().reset_index()
        )
        events = self.events.copy()
        events["month_ts"] = pd.to_datetime(events["month"].astype(str))
        events = events.sort_values("month_ts")

        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "KPI snapshot: 600 customers, churn risk concentrated in Basic plan",
                "Monthly churn stays in a narrow 1–3% band",
                "Higher charges with low logins raise churn risk",
                "Support-ticket load separates churners from stayers",
            ),
            specs=[[{"type": "bar"}, {"type": "scatter"}], [{"type": "scatter"}, {"type": "histogram"}]],
            vertical_spacing=0.14,
            horizontal_spacing=0.10,
        )

        fig.add_trace(
            go.Bar(
                x=by_plan["plan"],
                y=by_plan[TARGET],
                name="Churn rate by plan",
                marker_color=["#2a9d8f", "#e9c46a", "#e76f51"],
                text=[f"{v:.1f}%" for v in by_plan[TARGET]],
                textposition="outside",
                hovertemplate="Plan=%{x}<br>Churn=%{y:.1f}%<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=events["month_ts"],
                y=events["churn_rate_pct"],
                mode="lines+markers",
                name="Monthly churn rate",
                line={"color": "#264653", "width": 3},
                hovertemplate="Month=%{x}<br>Churn=%{y:.2f}%<extra></extra>",
            ),
            row=1,
            col=2,
        )
        for label, color in ((0, "#2a9d8f"), (1, "#e76f51")):
            subset = m[m[TARGET] == label]
            fig.add_trace(
                go.Scatter(
                    x=subset["avg_logins_3m"],
                    y=subset["monthly_charge"],
                    mode="markers",
                    name=f"Churn={label}",
                    marker={"color": color, "size": 7, "opacity": 0.65},
                    hovertemplate="Logins=%{x}<br>Charge=%{y:.2f}<extra></extra>",
                ),
                row=2,
                col=1,
            )
        for label, color, name in ((0, "#2a9d8f", "Stayed"), (1, "#e76f51", "Churned")):
            fig.add_trace(
                go.Histogram(
                    x=m.loc[m[TARGET] == label, "total_tickets"],
                    name=name,
                    opacity=0.7,
                    marker_color=color,
                    nbinsx=18,
                ),
                row=2,
                col=2,
            )

        kpi_text = (
            f"<b>Customers:</b> {self.kpis['customers']} &nbsp;&nbsp; "
            f"<b>Churn rate:</b> {self.kpis['churn_rate_pct']}% &nbsp;&nbsp; "
            f"<b>At-risk customers:</b> {self.kpis['at_risk_customers']} &nbsp;&nbsp; "
            f"<b>Avg charge:</b> {self.kpis['avg_monthly_charge']}"
        )
        fig.update_layout(
            title={
                "text": "SaaS Churn Intelligence | Synthetic Data Dashboard<br>"
                + f"<sup>{kpi_text}</sup>",
                "x": 0.5,
                "xanchor": "center",
            },
            height=880,
            template="plotly_white",
            barmode="group",
            legend={"orientation": "h", "y": -0.08, "x": 0.5, "xanchor": "center"},
            margin={"t": 130, "b": 80},
        )
        fig.update_xaxes(title_text="Plan", row=1, col=1)
        fig.update_yaxes(title_text="Churn rate (%)", row=1, col=1)
        fig.update_xaxes(title_text="Month", row=1, col=2)
        fig.update_yaxes(title_text="Churn rate (%)", row=1, col=2)
        fig.update_xaxes(title_text="Avg logins (3m)", row=2, col=1)
        fig.update_yaxes(title_text="Monthly charge", row=2, col=1)
        fig.update_xaxes(title_text="Total tickets", row=2, col=2)
        fig.update_yaxes(title_text="Customers", row=2, col=2)

        path = DASHBOARD_DIR / "churn_intelligence_dashboard.html"
        fig.write_html(path, include_plotlyjs="cdn", full_html=True)
        return path

    def build_static_dashboard_png(self) -> Path:
        m = self.master
        by_plan = m.groupby("plan")[TARGET].mean().mul(100).sort_values()
        events = self.events.copy()
        events["month_ts"] = pd.to_datetime(events["month"].astype(str))

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes[0, 0].bar(by_plan.index, by_plan.values, color=["#2a9d8f", "#e9c46a", "#e76f51"])
        axes[0, 0].set_title("Basic plan has the highest churn")
        axes[0, 0].set_ylabel("Churn rate (%)")
        axes[0, 1].plot(
            events["month_ts"], events["churn_rate_pct"], marker="o", color="#264653"
        )
        axes[0, 1].set_title("Monthly churn is stable")
        axes[0, 1].tick_params(axis="x", rotation=45)
        axes[1, 0].scatter(
            m["avg_logins_3m"], m["monthly_charge"], c=m[TARGET], cmap="coolwarm", s=14
        )
        axes[1, 0].set_title("Low logins + high charge = higher risk")
        axes[1, 0].set_xlabel("Avg logins")
        axes[1, 0].set_ylabel("Monthly charge")
        axes[1, 1].hist(
            [m.loc[m[TARGET] == 0, "total_tickets"], m.loc[m[TARGET] == 1, "total_tickets"]],
            bins=16,
            label=["Stayed", "Churned"],
        )
        axes[1, 1].set_title("Support tickets separate the groups")
        axes[1, 1].legend()
        fig.suptitle(
            f"SaaS Churn Dashboard | Customers={self.kpis['customers']} | "
            f"Churn={self.kpis['churn_rate_pct']}%",
            fontsize=14,
        )
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = FIGURES_DIR / "dashboard_screenshot.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def write_story(self) -> str:
        text = f"""Dashboard story
================
KPIs: {self.kpis}

1. The most important chart is top-left: churn by plan. The Basic plan has the
   highest churn rate, so pricing/package design is the first business lever.
2. The time-series chart shows churn has remained in a narrow band; there is no
   single unusual month driving the result.
3. The scatter plot shows that customers paying more while logging in less are
   more likely to churn. This suggests an onboarding/value-realisation problem.
4. The histogram shows higher support-ticket load among churners, giving the
   support team an operational early-warning signal.

All titles state findings rather than chart types. The layout follows the
five-second rule: headline KPI first, corroborating evidence second.
"""
        path = REPORTS_DIR / "dashboard_story.txt"
        path.write_text(text, encoding="utf-8")
        return text

    def ethics_check(self) -> str:
        text = """Bias, leakage and ethics checklist
===================================
- Data is fully synthetic and generated with seed 42; no real customer is represented.
- Protected attributes (age, gender, religion, ethnicity) are not collected or modelled.
- `churned_next_30_days`, `end_date`, and `status` are excluded from model features.
- Rolling/lag usage features use only months at or before the observation date.
- SMOTE is fitted on the training split only, never on the test split.
- Class imbalance is reported with F1 and ROC-AUC rather than accuracy alone.
- The dataset is small and synthetic, so fairness conclusions cannot be generalized
  to real populations; this is documented as a limitation.
"""
        path = REPORTS_DIR / "ethics_leakage_checklist.txt"
        path.write_text(text, encoding="utf-8")
        return text

    def write_bi_spec(self) -> Path:
        text = """Power BI / Tableau-ready dashboard specification
====================================================
Tables
  - clean_master (one row per synthetic customer)
  - churn_events (one row per month)

Measures
  Total Customers = COUNT(clean_master[customer_id])
  At-Risk Customers = SUM(clean_master[churned_next_30_days])
  Churn Rate % = DIVIDE(At-Risk Customers, Total Customers) * 100
  Avg Monthly Charge = AVERAGE(clean_master[monthly_charge])
  Monthly Churn Rate % = DIVIDE(SUM(churn_events[churned_customers]), SUM(churn_events[active_customers])) * 100

Fields by visual
  Churn by Plan: plan -> Axis, Churn Rate % -> Values
  Monthly Trend: month -> Axis, Monthly Churn Rate % -> Values
  Charge vs Usage: avg_logins_3m -> X, monthly_charge -> Y, churned_next_30_days -> Legend
  Support Load: total_tickets -> Values, churned_next_30_days -> Legend

Layout (five-second rule)
  Top row: KPI cards for Total Customers, Churn Rate %, At-Risk Customers.
  Middle-left: Churn by Plan (most important finding).
  Middle-right: Monthly Trend.
  Bottom: Charge vs Usage and Support Load.
  Color: teal for retained, orange/red for churned; avoid red-green pairs.

Export evidence in this repository: Plotly HTML plus PNG screenshot. A .pbix/.twb
file can be created from this specification in Power BI Desktop / Tableau.
"""
        path = DOCS_DIR / "powerbi_tableau_spec.md"
        path.write_text(text, encoding="utf-8")
        return path


def run_dashboard(master: pd.DataFrame, events: pd.DataFrame) -> dict[str, Path]:
    builder = DashboardBuilder(master, events)
    builder.analyze()
    return {
        "html": builder.build_plotly_dashboard(),
        "png": builder.build_static_dashboard_png(),
        "story": Path(builder.write_story()),
        "ethics": Path(builder.ethics_check()),
        "bi_spec": builder.write_bi_spec(),
    }


if __name__ == "__main__":
    master = pd.read_csv(
        Path(__file__).resolve().parent.parent / "data" / "processed" / "clean_master.csv"
    )
    events = pd.read_csv(
        Path(__file__).resolve().parent.parent / "data" / "raw" / "churn_events.csv"
    )
    for key, value in run_dashboard(master, events).items():
        print(key, value)
