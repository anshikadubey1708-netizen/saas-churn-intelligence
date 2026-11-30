from pathlib import Path

from config import ROOT


def test_required_artifacts_exist():
    required = [
        "data/raw/customers.json",
        "data/raw/subscriptions.json",
        "data/raw/invoices.csv",
        "data/raw/usage_monthly.csv",
        "data/raw/support_tickets.csv",
        "data/database/saas_demo.sqlite",
        "data/processed/clean_master.csv",
        "data/processed/model_ready.csv",
        "data/processed/generation_manifest.json",
        "outputs/reports/validation_report.csv",
        "outputs/reports/model_comparison.csv",
        "outputs/reports/scalability_demo.txt",
        "outputs/figures/dashboard_screenshot.png",
        "outputs/dashboards/churn_intelligence_dashboard.html",
        "outputs/models/best_churn_pipeline.joblib",
        "docs/Capstone_Report.docx",
        "README.md",
    ]
    missing = [path for path in required if not (ROOT / path).exists()]
    assert not missing, f"Missing artifacts: {missing}"


def test_five_notebooks_exist():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 5


def test_word_report_is_non_empty():
    path = ROOT / "docs" / "Capstone_Report.docx"
    assert path.stat().st_size > 20_000
