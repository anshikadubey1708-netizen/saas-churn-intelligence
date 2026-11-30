"""Create the five guided capstone notebooks (valid nbformat 4 JSON)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)

BOOTSTRAP = """from pathlib import Path
import sys
ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / 'src'))
print('Project root:', ROOT)
"""


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def notebook(title: str, cells: list[dict]) -> dict:
    return {
        "cells": [md(f"# {title}\n")] + cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


NOTEBOOKS = {
    "01_acquisition_cleaning_validation.ipynb": notebook(
        "01 - Acquisition, Cleaning and Validation",
        [
            md(
                "Unit 1 evidence. We generate synthetic data, serve it through a local mock "
                "REST API, flatten nested JSON, inspect, clean, validate and check outliers."
            ),
            code(BOOTSTRAP),
            code("from generate_data import main as generate_main\ngenerate_main()"),
            code(
                "import requests, threading, time\n"
                "from mock_api import create_app\n"
                "from werkzeug.serving import make_server\n"
                "from config import API_HOST, API_PORT, API_BASE_URL\n\n"
                "server = make_server(API_HOST, API_PORT, create_app(), threaded=True)\n"
                "threading.Thread(target=server.serve_forever, daemon=True).start()\n"
                "for _ in range(40):\n"
                "    try:\n"
                "        if requests.get(f'{API_BASE_URL}/health', timeout=1).status_code == 200:\n"
                "            break\n"
                "    except requests.RequestException:\n"
                "        time.sleep(0.15)\n"
                "print('Mock API ready')"
            ),
            code(
                "from ingest import load_all\n"
                "frames, source = load_all(prefer_api=True)\n"
                "print(source)\n"
                "{name: frame.shape for name, frame in frames.items()}"
            ),
            code(
                "from data_toolkit import DataToolkit\n"
                "toolkit = DataToolkit(frames)\n"
                "toolkit.inspect()\n"
                "toolkit.clean()\n"
                "master = toolkit.transform()\n"
                "print(toolkit.summary())\n"
                "master.head()"
            ),
            code(
                "from validation import SchemaValidator, outlier_report\n"
                "validator = SchemaValidator(master)\n"
                "validator.validate()\n"
                "print(validator.report())\n"
                "outlier_report(master)"
            ),
            md(
                "Reflection: the hardest part is choosing domain-aware treatments. Missing emails "
                "are safer to flag than invent, while injected impossible values (negative charges, "
                "5000 logins) can be corrected with documented rules."
            ),
        ],
    ),
    "02_eda_dashboard.ipynb": notebook(
        "02 - EDA and Interactive Dashboard",
        [
            md("Unit 2 evidence: descriptive analysis, correlations, three-plus chart types, story and ethics."),
            code(BOOTSTRAP),
            code(
                "import pandas as pd\n"
                "from config import PROCESSED_DIR, RAW_DIR\n"
                "master = pd.read_csv(PROCESSED_DIR / 'clean_master.csv', parse_dates=['signup_date'])\n"
                "events = pd.read_csv(RAW_DIR / 'churn_events.csv')\n"
                "master.shape"
            ),
            code(
                "master.describe(include='all').T\n"
                "master.groupby('plan')['churned_next_30_days'].agg(['count', 'mean'])\n"
                "pd.crosstab(master['plan'], master['churned_next_30_days'])"
            ),
            code("from eda import run_eda\nresults = run_eda(master, events)\nresults['by_plan']"),
            code(
                "from visualization import run_dashboard\n"
                "artifacts = run_dashboard(master, events)\n"
                "artifacts"
            ),
            md(
                "Open outputs/dashboards/churn_intelligence_dashboard.html to hover, zoom and "
                "toggle legends. Titles state findings, satisfying the five-second rule."
            ),
        ],
    ),
    "03_feature_engineering.ipynb": notebook(
        "03 - Feature Engineering",
        [
            md("Unit 3 evidence: encoding, scaling, dates, lag/rolling, TF-IDF, SMOTE and pipelines."),
            code(BOOTSTRAP),
            code(
                "import pandas as pd\n"
                "from config import PROCESSED_DIR, RAW_DIR\n"
                "master = pd.read_csv(PROCESSED_DIR / 'clean_master.csv', parse_dates=['signup_date'])\n"
                "usage = pd.read_csv(RAW_DIR / 'usage_monthly.csv')\n"
                "from feature_engineer import FeatureEngineer\n"
                "engineer = FeatureEngineer(master, usage)\n"
                "engineer.add_time_features()\n"
                "engineer.frame[['customer_id', 'logins_lag1', 'feature_uses_roll3']].head()"
            ),
            code(
                "print(engineer.feature_columns)\n"
                "engineer.build_preprocessor()"
            ),
            code("engineer.demonstrate_smote()"),
            code("model_ready = engineer.save_model_ready()\nmodel_ready.head()"),
            md(
                "SMOTE is demonstrated on the training split only. In final training it is "
                "embedded in an imbalanced-learn Pipeline so it can never see the test split."
            ),
        ],
    ),
    "04_selection_pipeline_mlflow.ipynb": notebook(
        "04 - Feature Selection, Pipelines and MLflow",
        [
            md("Unit 4 evidence: filter, RFE, embedded methods, PCA/t-SNE, pipeline serialization and tracking."),
            code(BOOTSTRAP),
            code(
                "import pandas as pd\n"
                "from config import PROCESSED_DIR, RAW_DIR\n"
                "from feature_engineer import FeatureEngineer\n"
                "master = pd.read_csv(PROCESSED_DIR / 'clean_master.csv', parse_dates=['signup_date'])\n"
                "usage = pd.read_csv(RAW_DIR / 'usage_monthly.csv')\n"
                "engineer = FeatureEngineer(master, usage)\n"
                "engineer.add_time_features()"
            ),
            code("from feature_selection import run_selection\nresults = run_selection(engineer)\nresults['consensus'].head(15)"),
            code("from train import train_all\nmetrics = train_all(engineer)\nmetrics"),
            code(
                "!mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001"
            ),
            md(
                "The MLflow UI can also be started from a terminal. Each run logs model family, "
                "hyperparameters, temporal split, metrics and a confusion-matrix artifact."
            ),
        ],
    ),
    "05_scaling_production.ipynb": notebook(
        "05 - Scalability and Production Notes",
        [
            md("Unit 4/Session 45 evidence: Dask lazy loading and PySpark production notes."),
            code(BOOTSTRAP),
            code("from scale_demo import run_scale_demo\nprint(run_scale_demo())"),
            code(
                "import dask.dataframe as dd\n"
                "from config import RAW_DIR\n"
                "usage = dd.read_csv(str(RAW_DIR / 'usage_monthly.csv'))\n"
                "usage['logins'].mean().compute()"
            ),
            md(
                "Production checklist: scheduled execution, logging, monitoring, data contracts, "
                "model drift checks and reproducible artifacts. PySpark is documented as the "
                "cluster-scale extension when Java/Spark is available."
            ),
        ],
    ),
}


def main() -> None:
    for name, content in NOTEBOOKS.items():
        path = NB_DIR / name
        path.write_text(json.dumps(content, indent=2), encoding="utf-8")
        print(path.name)


if __name__ == "__main__":
    main()
