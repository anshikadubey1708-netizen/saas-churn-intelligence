"""Filter, wrapper, embedded, and dimensionality-reduction evidence."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from config import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR, SEED, TARGET, TRAIN_SPLIT_DATE
from feature_engineer import FeatureEngineer, NUMERIC_FEATURES


def _matrix(engineer: FeatureEngineer) -> tuple[pd.DataFrame, pd.Series]:
    X_train, _, y_train, _ = engineer.split()
    preprocessor = engineer.build_preprocessor()
    transformed = preprocessor.fit_transform(X_train)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = preprocessor.get_feature_names_out()
    matrix = pd.DataFrame(transformed, columns=names)
    return matrix, y_train


def run_selection(engineer: FeatureEngineer) -> dict[str, pd.DataFrame]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    matrix, y = _matrix(engineer)

    # Filter method: variance + absolute correlation with target.
    variances = matrix.var().sort_values(ascending=False)
    correlations = matrix.apply(lambda col: col.corr(y)).abs().fillna(0)
    filter_scores = pd.DataFrame(
        {
            "variance": variances,
            "abs_correlation": correlations,
        }
    ).fillna(0)
    filter_scores["score"] = (
        filter_scores["variance"] / filter_scores["variance"].max()
        + filter_scores["abs_correlation"] / filter_scores["abs_correlation"].max()
    )
    filter_scores = filter_scores.sort_values("score", ascending=False)
    filter_scores.head(25).to_csv(REPORTS_DIR / "feature_selection_filter.csv")

    # Wrapper method: recursive feature elimination.
    estimator = LogisticRegression(
        max_iter=1500, class_weight="balanced", random_state=SEED
    )
    rfe = RFE(estimator=estimator, n_features_to_select=min(20, matrix.shape[1]), step=5)
    rfe.fit(matrix, y)
    rfe_rank = pd.DataFrame(
        {"feature": matrix.columns, "rfe_ranking": rfe.ranking_}
    ).sort_values("rfe_ranking")
    rfe_rank.to_csv(REPORTS_DIR / "feature_selection_rfe.csv", index=False)

    # Embedded method: tree-based importance.
    forest = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )
    forest.fit(matrix, y)
    importance = pd.DataFrame(
        {"feature": matrix.columns, "importance": forest.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance.to_csv(REPORTS_DIR / "feature_selection_embedded.csv", index=False)

    # Consensus across methods.
    filter_names = set(filter_scores.head(20).index)
    rfe_names = set(rfe_rank.head(20)["feature"])
    embedded_names = set(importance.head(20)["feature"])
    all_names = sorted(filter_names | rfe_names | embedded_names)
    consensus = pd.DataFrame(
        {
            "feature": all_names,
            "filter_vote": [name in filter_names for name in all_names],
            "rfe_vote": [name in rfe_names for name in all_names],
            "embedded_vote": [name in embedded_names for name in all_names],
        }
    )
    consensus["votes"] = consensus[
        ["filter_vote", "rfe_vote", "embedded_vote"]
    ].sum(axis=1)
    consensus = consensus.sort_values(["votes", "feature"], ascending=[False, True])
    consensus.to_csv(PROCESSED_DIR / "selected_features.csv", index=False)

    # PCA and t-SNE visual evidence, fitted on the training cohort only.
    ordered = engineer.frame.sort_values("signup_date").reset_index(drop=True)
    train_frame = ordered[ordered["signup_date"] < pd.Timestamp(TRAIN_SPLIT_DATE)]
    raw_numeric = train_frame[NUMERIC_FEATURES].copy()
    numeric = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(raw_numeric),
        columns=NUMERIC_FEATURES,
    )
    scaled = StandardScaler().fit_transform(numeric)
    pca = PCA(n_components=2, random_state=SEED)
    pca_components = pca.fit_transform(scaled)

    plt.figure(figsize=(6.5, 4.2))
    explained = pca.explained_variance_ratio_
    plt.bar(["PC1", "PC2"], explained * 100, color=["#264653", "#2a9d8f"])
    plt.title(f"PCA: first two components explain {100 * explained.sum():.1f}% of variance")
    plt.ylabel("Explained variance (%)")
    plt.savefig(FIGURES_DIR / "pca_explained_variance.png", dpi=140, bbox_inches="tight")
    plt.close()

    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca")
    tsne_components = tsne.fit_transform(pca_components)
    plt.figure(figsize=(6.5, 4.8))
    for label, color, name in ((0, "#2a9d8f", "Stayed"), (1, "#e76f51", "Churned")):
        mask = y.to_numpy() == label
        plt.scatter(
            tsne_components[mask, 0],
            tsne_components[mask, 1],
            c=color,
            label=name,
            s=18,
            alpha=0.75,
        )
    plt.title("t-SNE projection of engineered numeric features")
    plt.legend()
    plt.savefig(FIGURES_DIR / "tsne_projection.png", dpi=140, bbox_inches="tight")
    plt.close()

    _write_umap_if_available(scaled, y)

    return {
        "filter": filter_scores,
        "rfe": rfe_rank,
        "embedded": importance,
        "consensus": consensus,
    }


def _write_umap_if_available(scaled, y) -> None:
    try:
        import umap  # type: ignore

        reducer = umap.UMAP(n_components=2, random_state=SEED)
        coords = reducer.fit_transform(scaled)
        plt.figure(figsize=(6.5, 4.8))
        for label, color, name in ((0, "#2a9d8f", "Stayed"), (1, "#e76f51", "Churned")):
            mask = y.to_numpy() == label
            plt.scatter(coords[mask, 0], coords[mask, 1], c=color, label=name, s=18, alpha=0.75)
        plt.title("UMAP projection of engineered numeric features")
        plt.legend()
        plt.savefig(FIGURES_DIR / "umap_projection.png", dpi=140, bbox_inches="tight")
        plt.close()
    except Exception as exc:  # pragma: no cover - optional dependency
        (REPORTS_DIR / "umap_status.txt").write_text(
            f"UMAP skipped: {exc}. t-SNE evidence is available instead.",
            encoding="utf-8",
        )


if __name__ == "__main__":
    master = pd.read_csv(
        PROCESSED_DIR / "clean_master.csv", parse_dates=["signup_date"]
    )
    usage = pd.read_csv(PROCESSED_DIR.parent / "raw" / "usage_monthly.csv")
    engineer = FeatureEngineer(master, usage)
    engineer.add_time_features()
    results = run_selection(engineer)
    print(results["consensus"].head(15).to_string(index=False))
