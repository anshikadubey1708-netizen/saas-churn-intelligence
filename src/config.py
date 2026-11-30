"""Shared configuration for the synthetic SaaS churn capstone."""

from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DATABASE_DIR = DATA_DIR / "database"

OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
DASHBOARD_DIR = OUTPUTS_DIR / "dashboards"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"

NOTEBOOKS_DIR = ROOT / "notebooks"
DOCS_DIR = ROOT / "docs"
TESTS_DIR = ROOT / "tests"
MLRUNS_DIR = ROOT / "mlruns"

for _directory in (
    RAW_DIR,
    PROCESSED_DIR,
    DATABASE_DIR,
    FIGURES_DIR,
    DASHBOARD_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    NOTEBOOKS_DIR,
    DOCS_DIR,
    TESTS_DIR,
    MLRUNS_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

SEED = 42
N_CUSTOMERS = 600
OBSERVATION_DATE = "2025-12-31"
TRAIN_SPLIT_DATE = "2025-07-01"

API_HOST = "127.0.0.1"
API_PORT = 5007
API_BASE_URL = f"http://{API_HOST}:{API_PORT}"

MLFLOW_EXPERIMENT = "saas-churn-intelligence"
MLFLOW_DB = ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB}"

TARGET = "churned_next_30_days"

CATEGORICAL_COLUMNS = ["city", "segment", "plan", "contract_type"]

ENVIRONMENT_INFO = {
    "python": platform.python_version(),
    "platform": platform.platform(),
}
