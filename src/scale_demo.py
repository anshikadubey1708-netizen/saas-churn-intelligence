"""Dask/PySpark scalability demonstration for the synthetic dataset."""

from __future__ import annotations

from config import RAW_DIR, REPORTS_DIR


def run_scale_demo() -> str:
    lines = ["Scalability / production pipeline demo", "==================================="]
    lines.append("Dataset is small on purpose; the same code path scales to larger files.")

    try:
        import dask.dataframe as dd

        usage = dd.read_csv(str(RAW_DIR / "usage_monthly.csv"))
        mean_logins = float(usage["logins"].mean().compute())
        rows = int(usage.shape[0].compute())
        lines.append(
            f"Dask: read {rows} lazily partitioned rows; mean logins = {mean_logins:.2f}"
        )
        lines.append("Dask uses .compute() to trigger lazy execution; it can scale beyond RAM.")
    except Exception as exc:
        lines.append(f"Dask demo skipped: {exc}")

    try:
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.appName("SyntheticChurnScaleDemo")
            .master("local[2]")
            .getOrCreate()
        )
        spark_df = spark.read.csv(str(RAW_DIR / "usage_monthly.csv"), header=True, inferSchema=True)
        mean_row = spark_df.selectExpr("avg(logins) as mean_logins").collect()[0]
        lines.append(f"PySpark: mean logins = {float(mean_row['mean_logins']):.2f}")
        spark.stop()
    except Exception as exc:
        lines.append(
            f"PySpark demo skipped (Apache Spark/Java not installed): {exc}"
        )
        lines.append(
            "Production note: PySpark would read the same CSV/Parquet files across a cluster; "
            "cleaning rules, feature logic, and MLflow tracking remain unchanged."
        )

    text = "\n".join(lines)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "scalability_demo.txt").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(run_scale_demo())
