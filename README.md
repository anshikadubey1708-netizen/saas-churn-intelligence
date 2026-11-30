# SaaS Churn Intelligence

A complete, reproducible, **fully synthetic** data-engineering and visualization capstone. It takes deliberately messy generated SaaS data through acquisition, cleaning, validation, EDA, dashboards, feature engineering, feature selection, model training, MLflow tracking, serialization and a scalability demo.

> **No real data is used.** All records are created locally by `src/generate_data.py` with `seed=42` and served through a local mock REST API. Email domains use the reserved `.test` suffix.

## Student details

- **Name:** ANSHIKA DUBEY
- **Roll number:** 2601060043
- **GitHub profile:** https://github.com/anshikadubey1708-netizen

## Problem

A fictional subscription company wants to predict customers likely to churn in the next 30 days and explain the drivers using dashboards. The target `churned_next_30_days` is imbalanced (roughly 15–20%).

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

python run_all.py
pytest -q

mlflow ui --backend-store-uri sqlite:///mlflow.db
jupyter notebook
```

`python run_all.py` performs the entire workflow in nine stages: generate, acquire via local REST API, clean/validate, EDA, dashboard, feature engineer, select features, train/track/serialize, scaling demo and Word report generation.

To run the API manually instead of using the in-process server:

```powershell
python src/mock_api.py
# GET http://127.0.0.1:5007/health
# GET http://127.0.0.1:5007/customers?limit=5&city=pune
```

## Repository structure

```text
data/raw/                 generated JSON/CSV sample data
data/processed/           clean_master.csv, model_ready.csv, selected_features.csv, manifest
data/database/            saas_demo.sqlite
src/                      reusable Python modules
notebooks/                five guided notebooks
tests/                    pytest checks
outputs/figures/          static charts and dashboard screenshot
outputs/dashboards/       interactive Plotly HTML
outputs/models/           serialized best pipeline (joblib)
outputs/reports/          validation, EDA, split, SMOTE, model and test evidence
mlruns/, mlflow.db        MLflow experiment tracking
docs/Capstone_Report.docx ZOSIMA-ready Word report
docs/Capstone_Report.pdf  basic black-and-white submission PDF (coloured figures only)
docs/powerbi_tableau_spec.md
```

## Main scripts

| Script | Purpose |
|---|---|
| `src/generate_data.py` | Deterministic synthetic generator with injected data-quality defects |
| `src/mock_api.py` | Local REST API serving only generated data |
| `src/ingest.py` | REST fetch, `pd.json_normalize`, CSV and SQLite loading |
| `src/data_toolkit.py` | Inspect, clean, transform, summarize |
| `src/validation.py` | Schema rules, IQR/Z-score outliers, leakage checklist |
| `src/eda.py` | Descriptive statistics, groupby/crosstab/correlation, static charts |
| `src/visualization.py` | Plotly dashboard, story, ethics, BI spec |
| `src/feature_engineer.py` | Encoding, scaling, date/lag/rolling/text features, SMOTE pipeline |
| `src/feature_selection.py` | Filter, RFE, tree importance, PCA, t-SNE, optional UMAP |
| `src/train.py` | Three models, metrics, MLflow runs, joblib serialization |
| `src/scale_demo.py` | Dask demo and PySpark production note |
| `docs/build_report.py` | Builds the monochrome-content Word report from exported artifacts |
| `docs/build_pdf_report.py` | Converts the Word report to print-ready HTML for PDF export |

## Observable outputs

- `data/processed/clean_master.csv` — analysis-ready one-row-per-customer table
- `data/processed/model_ready.csv` — leakage-safe engineered feature table
- `outputs/dashboards/churn_intelligence_dashboard.html` — interactive dashboard
- `outputs/reports/model_comparison.csv` — accuracy, precision, recall, F1, ROC-AUC
- `outputs/models/best_churn_pipeline.joblib` — serialized preprocessing + model
- `docs/Capstone_Report.docx` — complete ZOSIMA submission document
- `docs/Capstone_Report.pdf` — basic submission PDF; all text/tables are black and white, only embedded graphs retain colour

## Tests

```powershell
pytest -q | Tee-Object outputs\reports\test_results.txt
```

Tests verify schema validation, no target/post-outcome leakage, lag-feature construction, pipeline prediction, model reload equality and required artifacts.

## GitHub submission

- **Repository URL:** https://github.com/anshikadubey1708-netizen/saas-churn-intelligence
- **Clone URL:** https://github.com/anshikadubey1708-netizen/saas-churn-intelligence.git

Paste the repository URL above into the ZOSIMA submission along with `docs/Capstone_Report.docx` and `docs/Capstone_Report.pdf`. The PDF uses a basic black-and-white content format; only the embedded graphs/images are coloured. The repository was created on the GitHub profile listed in the student details and contains the full commit history.

## Rebuilding the PDF

```powershell
python docs\build_report.py
python docs\build_pdf_report.py
# Print docs\Capstone_Report.html to PDF using Microsoft Edge headless.
# The committed docs\Capstone_Report.pdf was produced with:
# msedge --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="...\docs\Capstone_Report.pdf" "file:///.../docs/Capstone_Report.html"
```

The Word and HTML sources enforce black text, white backgrounds and plain table borders; only the embedded chart images keep their original colours.

## Notes on optional dependencies

The workflow runs without `ydata-profiling`, `umap-learn`, `pyspark` and `kaleido`. Fallbacks are exported:

- `ydata-profiling` → lightweight pandas HTML profile
- `umap-learn` → t-SNE evidence only, with a status note
- `pyspark` → documented cluster-scale production path, no execution
