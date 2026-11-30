"""Generate the ZOSIMA-ready Word report from exported capstone artifacts."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "outputs" / "reports"
FIGURES = ROOT / "outputs" / "figures"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"

STUDENT_NAME = "ANSHIKA DUBEY"
ROLL_NO = "2601060043"
GITHUB_PROFILE = "https://github.com/anshikadubey1708-netizen"
REPO_URL = "https://github.com/anshikadubey1708-netizen/saas-churn-intelligence"


def read_text(path: Path, fallback: str) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return fallback


def add_table(doc: Document, df: pd.DataFrame, max_rows: int = 12) -> None:
    view = df.head(max_rows)
    table = doc.add_table(rows=1, cols=len(view.columns))
    table.style = "Table Grid"
    for idx, column in enumerate(view.columns):
        table.rows[0].cells[idx].text = str(column)
    for _, row in view.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)
    doc.add_paragraph()


def add_image(doc: Document, filename: str, caption: str) -> None:
    path = FIGURES / filename
    if not path.exists():
        return
    doc.add_picture(str(path), width=Inches(6.0))
    paragraph = doc.add_paragraph(caption)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.runs[0].italic = True


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def make_content_monochrome(doc: Document) -> None:
    """Force all text/tables to black and white; embedded figures keep their colours."""
    black = RGBColor(0, 0, 0)

    for style in doc.styles:
        try:
            style.font.color.rgb = black
        except (AttributeError, ValueError):
            pass

    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            run.font.color.rgb = black

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                tc_pr = cell._tc.get_or_add_tcPr()
                for shd in tc_pr.findall(qn("w:shd")):
                    tc_pr.remove(shd)
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.color.rgb = black


def build() -> Path:
    doc = Document()

    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(10.5)

    title = doc.add_heading("SaaS Churn Intelligence", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph(
        "An AI-Ready Data-Engineering, Visualization and Experiment-Tracking Workflow"
    )
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].bold = True
    meta = doc.add_paragraph(
        f"Capstone submission | Course: Data Handling, Visualization & Feature Engineering (AML001) | {date.today()}"
    )
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    identity = doc.add_paragraph(
        f"Student: {STUDENT_NAME} | Roll number: {ROLL_NO} | GitHub: {GITHUB_PROFILE}"
    )
    identity.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if REPO_URL:
        repo_line = doc.add_paragraph(f"Repository: {REPO_URL}")
        repo_line.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "This capstone designs and implements an end-to-end, reproducible workflow that turns "
        "synthetic subscription data into analysis-ready tables, interactive dashboards, "
        "engineered features, selected model inputs, serialized models, and tracked machine "
        "learning experiments. All data is generated locally with a fixed seed and served "
        "through a local mock REST API, so no real customer data or external dataset is used. "
        "The workflow covers all four units of the course: acquisition/cleaning/validation, "
        "EDA/visualization, feature engineering, and feature selection/pipelines/MLflow/scaling."
    )

    doc.add_heading("1. Problem statement and objectives", level=1)
    doc.add_paragraph(
        "A fictional SaaS company needs to reduce customer churn. The business wants to know "
        "which customers are likely to leave in the next 30 days, why they leave, and which "
        "operational levers (plan, contract, engagement, support load, billing) are associated "
        "with churn. The deliverable must include clean data, a decision dashboard, model-ready "
        "features, reusable preprocessing pipelines, and auditable experiments."
    )
    add_bullets(
        doc,
        [
            "Generate a realistic but fully synthetic, linked SaaS dataset.",
            "Build a reusable API-to-clean-data toolkit with validation and outlier logic.",
            "Produce EDA evidence and an interactive, story-driven dashboard.",
            "Engineer leakage-safe numeric, categorical, date, lag, rolling and text features.",
            "Compare filter, wrapper, embedded and dimensionality-reduction selection methods.",
            "Train and track multiple models with MLflow; serialize the best pipeline.",
            "Document testing, screenshots, limitations and conclusions.",
        ],
    )

    doc.add_heading("2. Synthetic data design and ethics", level=1)
    doc.add_paragraph(
        "The generator src/generate_data.py uses seed 42 to create 600 fictional customers, "
        "subscriptions, invoices, monthly usage records and support tickets. Email domains "
        "use the reserved .test suffix. Deliberate defects (duplicates, missing values, invalid "
        "emails, casing issues, negative amounts and extreme usage values) are injected so the "
        "cleaning stage is demonstrable. The target churned_next_30_days is imbalanced at "
        "approximately 15-20%. No protected attributes are collected or used for modelling."
    )
    manifest_path = PROCESSED / "generation_manifest.json"
    if manifest_path.exists():
        manifest = pd.DataFrame(
            [
                {"item": key, "value": str(value)}
                for key, value in json.loads(manifest_path.read_text(encoding="utf-8")).items()
                if key in {"seed", "n_customers", "observation_date", "class_balance"}
            ]
        )
        add_table(doc, manifest, max_rows=10)

    doc.add_heading("3. System design", level=1)
    doc.add_paragraph(
        "The design is a modular pipeline rather than a single notebook. Scripts in src/ are "
        "reusable, notebooks in notebooks/ provide guided evidence, outputs/ stores exported "
        "artifacts, and docs/ contains this report and BI specifications."
    )
    architecture = pd.DataFrame(
        [
            {"stage": "Generate", "implementation": "generate_data.py", "output": "raw JSON/CSV + SQLite + manifest"},
            {"stage": "Acquire", "implementation": "mock_api.py + ingest.py", "output": "flattened DataFrames + acquisition report"},
            {"stage": "Clean/Validate", "implementation": "data_toolkit.py + validation.py", "output": "clean_master.csv + validation/outlier reports"},
            {"stage": "Explore/Visualize", "implementation": "eda.py + visualization.py", "output": "figures + Plotly HTML dashboard"},
            {"stage": "Feature engineer", "implementation": "feature_engineer.py", "output": "model_ready.csv + SMOTE counts"},
            {"stage": "Select/Train", "implementation": "feature_selection.py + train.py", "output": "selected features + MLflow runs + joblib model"},
            {"stage": "Scale/Report", "implementation": "scale_demo.py + build_report.py", "output": "scalability note + Word report"},
        ]
    )
    add_table(doc, architecture, max_rows=10)

    doc.add_heading("4. Implementation evidence by unit", level=1)
    coverage = pd.DataFrame(
        [
            {"Unit": "Unit 1 (S1-S12)", "Evidence": "CSV/JSON/SQLite/local REST API; pandas flattening; inspection; cleaning; schema validation; IQR/Z-score; transformations; profiling fallback; reproducibility manifest; DataToolkit class."},
            {"Unit": "Unit 2 (S13-S24)", "Evidence": "Descriptive/grouptby/crosstab/correlation; Matplotlib + Seaborn + Plotly; monthly trend; finding-based titles; 5-second layout; Power BI/Tableau spec; bias/leakage/ethics checklist."},
            {"Unit": "Unit 3 (S25-S35)", "Evidence": "One-hot and ordinal encoding; standardization; log transform; date parts; lag/rolling usage; TF-IDF notes; SMOTE on train only; Pipeline/ColumnTransformer; synthetic image-feature note."},
            {"Unit": "Unit 4 (S36-S45)", "Evidence": "Filter/RFE/tree importance; PCA; t-SNE; optional UMAP; ColumnTransformer; joblib serialization; MLflow tracking; Dask demo; PySpark production note."},
        ]
    )
    add_table(doc, coverage, max_rows=6)

    doc.add_heading("5. Data quality and validation results", level=1)
    doc.add_paragraph(read_text(REPORTS / "cleaning_summary.txt", "Cleaning summary not found."))
    validation_path = REPORTS / "validation_report.csv"
    if validation_path.exists():
        doc.add_paragraph("Schema validation results:")
        add_table(doc, pd.read_csv(validation_path), max_rows=10)
    doc.add_paragraph(read_text(REPORTS / "outliers_report.txt", "Outlier report not found.")[:2200])

    doc.add_heading("6. EDA findings and dashboard", level=1)
    doc.add_paragraph(read_text(REPORTS / "eda_summary.txt", "EDA summary not found.")[:2800])
    doc.add_paragraph(read_text(REPORTS / "dashboard_story.txt", "Dashboard story not found."))
    doc.add_paragraph(read_text(REPORTS / "ethics_leakage_checklist.txt", "Ethics checklist not found."))

    doc.add_heading("7. Feature engineering and selection", level=1)
    smote_path = REPORTS / "smote_class_counts.csv"
    if smote_path.exists():
        doc.add_paragraph("Class balance before and after SMOTE (training split only):")
        add_table(doc, pd.read_csv(smote_path), max_rows=5)
    selected_path = PROCESSED / "selected_features.csv"
    if selected_path.exists():
        doc.add_paragraph("Top consensus features from filter, RFE and embedded methods:")
        add_table(doc, pd.read_csv(selected_path).head(15), max_rows=15)
    doc.add_paragraph(
        read_text(
            REPORTS / "image_features_note.txt",
            "Session 34 image-feature demo not generated.",
        )
    )
    image_feature_path = REPORTS / "image_features.csv"
    if image_feature_path.exists():
        add_table(doc, pd.read_csv(image_feature_path), max_rows=5)
    split_path = REPORTS / "train_test_split.csv"
    if split_path.exists():
        add_table(doc, pd.read_csv(split_path), max_rows=5)

    doc.add_heading("8. Model experiments", level=1)
    metrics_path = REPORTS / "model_comparison.csv"
    if metrics_path.exists():
        add_table(doc, pd.read_csv(metrics_path), max_rows=10)
    doc.add_paragraph(
        "Models were evaluated on a temporal holdout. Decision thresholds were tuned with "
        "3-fold cross-validation on training data only. F1 and ROC-AUC are emphasized because "
        "the churn class is a minority. Every run logged parameters, metrics, tags and a "
        "confusion-matrix artifact to MLflow; the best pipeline was serialized with joblib "
        "and verified by reloading it and comparing predictions."
    )
    doc.add_paragraph(read_text(REPORTS / "model_reload_check.txt", "Reload check not found."))

    doc.add_heading("9. Testing evidence", level=1)
    doc.add_paragraph(
        "Automated pytest checks cover schema validation, absence of target leakage, lag-feature "
        "construction, pipeline prediction and artifact availability. Commands: pytest -q. "
        "The exported test log is reports/test_results.txt."
    )
    test_log = REPORTS / "test_results.txt"
    doc.add_paragraph(read_text(test_log, "Test log will be generated after running pytest.")[:2500])
    doc.add_paragraph(read_text(REPORTS / "scalability_demo.txt", "Scalability note not found."))

    doc.add_heading("10. Screenshots and exported results", level=1)
    add_image(doc, "dashboard_screenshot.png", "Figure 1: Interactive dashboard layout (static screenshot).")
    add_image(doc, "churn_by_plan.png", "Figure 2: Churn rate by plan.")
    add_image(doc, "monthly_churn_trend.png", "Figure 3: Monthly churn trend.")
    add_image(doc, "charge_vs_usage.png", "Figure 4: Charge versus engagement.")
    add_image(doc, "support_tickets_distribution.png", "Figure 5: Support-ticket distribution.")
    add_image(doc, "correlation_heatmap.png", "Figure 6: Correlation heatmap.")
    add_image(doc, "pca_explained_variance.png", "Figure 7: PCA explained variance.")
    add_image(doc, "tsne_projection.png", "Figure 8: t-SNE projection.")
    add_image(doc, "usage_heatmap.png", "Figure 9: Synthetic usage heatmap (image-feature demo).")

    doc.add_heading("11. Conclusions and future scope", level=1)
    doc.add_paragraph(
        "The workflow successfully converts a fully synthetic, deliberately messy SaaS dataset "
        "into trustworthy analytical and model-ready assets. The strongest recurring signals "
        "are plan type, contract type, engagement, charges and support-ticket load. The modular "
        "design prevents leakage by placing preprocessing and SMOTE inside the training "
        "pipeline, and MLflow makes every experiment reproducible. Limitations: the dataset is "
        "synthetic and small, so absolute performance should not be generalized; Power BI/Tableau "
        "artifacts are represented by a field/measure specification rather than licensed binaries; "
        "PySpark is documented but not executed without a Java/Spark installation. Future work "
        "could add real-time scoring, drift monitoring, fairness analysis on approved real data, "
        "and a larger Dask/PySpark dataset."
    )

    doc.add_heading("Appendix A. Execution steps", level=1)
    doc.add_paragraph(
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\activate\n"
        "pip install -r requirements.txt\n"
        "python run_all.py\n"
        "pytest -q\n"
        "mlflow ui --backend-store-uri sqlite:///mlflow.db\n"
        "jupyter notebook\n"
        "python src/mock_api.py  # optional: serve the synthetic API manually"
    )

    doc.add_heading("Appendix B. Repository structure", level=1)
    doc.add_paragraph(
        "data/raw: generated sample data; data/processed: clean and model-ready datasets; "
        "src: reusable Python modules; notebooks: five guided notebooks; tests: automated checks; "
        "outputs/figures: charts; outputs/dashboards: Plotly HTML; outputs/models: joblib model; "
        "outputs/reports: evidence tables and summaries; mlruns/mlflow.db: experiment tracking; "
        "docs: this report, coverage notes and BI specification."
    )

    make_content_monochrome(doc)

    output = DOCS / "Capstone_Report.docx"
    doc.save(output)
    print(f"Report written to {output}")
    return output


if __name__ == "__main__":
    build()
