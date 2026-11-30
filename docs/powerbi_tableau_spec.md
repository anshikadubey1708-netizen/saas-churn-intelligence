Power BI / Tableau-ready dashboard specification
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
