"""One-command capstone workflow: generate -> ingest -> clean -> EDA -> ML."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import requests  # noqa: E402

from config import API_BASE_URL, API_HOST, API_PORT, DOCS_DIR, REPORTS_DIR, TARGET  # noqa: E402
from data_toolkit import DataToolkit  # noqa: E402
from eda import run_eda  # noqa: E402
from feature_engineer import FeatureEngineer  # noqa: E402
from feature_selection import run_selection  # noqa: E402
from generate_data import main as generate_main  # noqa: E402
from image_features import run_image_feature_demo  # noqa: E402
from ingest import load_all  # noqa: E402
from mock_api import create_app  # noqa: E402
from scale_demo import run_scale_demo  # noqa: E402
from train import train_all  # noqa: E402
from validation import SchemaValidator, leakage_check, outlier_report  # noqa: E402
from visualization import run_dashboard  # noqa: E402


def start_api() -> tuple[object | None, threading.Thread | None, bool]:
    """Start the local mock REST API in-process for the acquisition stage."""
    try:
        from werkzeug.serving import make_server

        server = make_server(API_HOST, API_PORT, create_app(), threaded=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        for _ in range(40):
            try:
                response = requests.get(f"{API_BASE_URL}/health", timeout=1)
                if response.status_code == 200:
                    return server, thread, True
            except requests.RequestException:
                time.sleep(0.15)
        server.shutdown()
        return None, None, False
    except Exception as exc:
        (REPORTS_DIR / "api_start_status.txt").write_text(
            f"Mock API could not start: {exc}", encoding="utf-8"
        )
        return None, None, False


def main() -> None:
    print("=" * 70)
    print("SaaS Churn Intelligence - full synthetic capstone workflow")
    print("=" * 70)

    print("\n[1/9] Generating synthetic data...")
    generate_main()

    print("\n[2/9] Starting local mock REST API and acquiring data...")
    server, thread, api_ok = start_api()
    frames, source = load_all(prefer_api=True)
    if server is not None:
        server.shutdown()
    if thread is not None:
        thread.join(timeout=3)
    print(f"Acquisition source: {source}")

    print("\n[3/9] Inspecting, cleaning, transforming, and validating...")
    toolkit = DataToolkit(frames)
    toolkit.inspect()
    toolkit.clean()
    master = toolkit.transform()
    print(toolkit.summary())
    validator = SchemaValidator(master)
    validator.validate()
    print(validator.report())
    print(outlier_report(master).to_string(index=False))

    print("\n[4/9] Exploratory analysis, static charts and image-feature demo...")
    run_eda(master, frames["churn_events"])
    print(run_image_feature_demo().to_string(index=False))

    print("\n[5/9] Interactive dashboard and ethics checks...")
    run_dashboard(master, frames["churn_events"])

    print("\n[6/9] Feature engineering...")
    engineer = FeatureEngineer(master, frames["usage_monthly"])
    engineer.add_time_features()
    model_ready = engineer.save_model_ready()
    print(engineer.demonstrate_smote().to_string(index=False))
    print(f"Model-ready rows: {len(model_ready)}")
    print(leakage_check(master, engineer.feature_columns).to_string(index=False))

    print("\n[7/9] Feature selection and dimensionality reduction...")
    selection = run_selection(engineer)
    print(selection["consensus"].head(12).to_string(index=False))

    print("\n[8/9] Model training, MLflow tracking, and serialization...")
    train_all(engineer)

    print("\n[9/9] Scalability demo and Word report...")
    print(run_scale_demo())
    report_script = DOCS_DIR / "build_report.py"
    if report_script.exists():
        subprocess.run([sys.executable, str(report_script)], check=False)

    print("\nWorkflow complete. Key outputs:")
    for path in (
        REPORTS_DIR / "validation_report.txt",
        REPORTS_DIR / "model_comparison.csv",
        ROOT / "outputs" / "dashboards" / "churn_intelligence_dashboard.html",
        ROOT / "outputs" / "models" / "best_churn_pipeline.joblib",
        DOCS_DIR / "Capstone_Report.docx",
    ):
        print(f"  {path.relative_to(ROOT)} : {path.exists()}")


if __name__ == "__main__":
    main()
