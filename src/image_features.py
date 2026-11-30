"""Session 34 demo: synthetic image creation and simple image-derived features."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR, TARGET


def run_image_feature_demo() -> pd.DataFrame:
    """Build a heatmap from synthetic usage and extract basic image statistics."""
    usage = pd.read_csv(RAW_DIR / "usage_monthly.csv")
    usage["month"] = pd.to_datetime(usage["month"].astype(str))
    grid = usage.pivot_table(
        index=usage["month"].dt.to_period("M").astype(str),
        columns="customer_id",
        values="logins",
        aggfunc="mean",
    ).fillna(0)
    # Keep a readable, small image: first 40 customers, chronological months.
    matrix = grid.iloc[:, :40].to_numpy()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.imshow(matrix, aspect="auto", cmap="viridis")
    plt.title("Synthetic usage heatmap (generated entirely from our data)")
    plt.xlabel("Customer index")
    plt.ylabel("Month")
    plt.colorbar(label="Logins")
    plt.savefig(FIGURES_DIR / "usage_heatmap.png", dpi=140, bbox_inches="tight")
    plt.close()

    normalized = matrix / (matrix.max() if matrix.max() else 1)
    gradient_y, gradient_x = np.gradient(normalized)
    edge_strength = np.hypot(gradient_x, gradient_y)

    features = pd.DataFrame(
        [
            {
                "feature": "image_mean_intensity",
                "value": float(normalized.mean()),
                "description": "Average normalized login activity in the synthetic heatmap",
            },
            {
                "feature": "image_std_intensity",
                "value": float(normalized.std()),
                "description": "Spread of login activity across customers and months",
            },
            {
                "feature": "image_edge_density",
                "value": float((edge_strength > edge_strength.mean()).mean()),
                "description": "Fraction of pixels with above-average temporal change",
            },
        ]
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(REPORTS_DIR / "image_features.csv", index=False)

    note = (
        "Session 34 demo: the heatmap image is created from our own synthetic usage table. "
        "Simple intensity and edge statistics are exported as exploratory image-derived "
        "features. They are documented but excluded from the final churn model because the "
        "tabular lag/rolling features already represent usage history more directly."
    )
    (REPORTS_DIR / "image_features_note.txt").write_text(note, encoding="utf-8")
    return features


if __name__ == "__main__":
    print(run_image_feature_demo().to_string(index=False))
