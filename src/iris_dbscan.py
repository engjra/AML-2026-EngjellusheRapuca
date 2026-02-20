#!/usr/bin/env python3
"""
DBSCAN clustering on Iris (or any CSV with numeric features).
Label column is optional; if present, it is not used for clustering, only for evaluation.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

DATA_PATH = None  # Set by argparse

# Grid
EPS_RANGE = np.arange(0.1, 2.05, 0.1)
MIN_SAMPLES_OPTIONS = [3, 4, 5, 6, 7, 8, 10]
SILHOUETTE_SAMPLE_SIZE = 500

# Plot style (aligned with classification figures)
FIG_FACECOLOR = "#f8f9fa"
AX_FACECOLOR = "#ffffff"
SPINE_COLOR = "#dee2e6"
NOISE_COLOR = (0.45, 0.45, 0.5, 0.85)
GRID_CSV = "dbscan_grid.csv"
BEST_JSON = "dbscan_best.json"


def infer_label_column(df):
    """Infer label column: 'species' if present and non-numeric; else last column if non-numeric."""
    if "species" in df.columns and not pd.api.types.is_numeric_dtype(df["species"]):
        return "species"
    last = df.columns[-1]
    if not pd.api.types.is_numeric_dtype(df[last]):
        return last
    return None


def get_numeric_feature_columns(df, label_col):
    """Numeric columns only (exclude label)."""
    return [
        c for c in df.columns
        if c != label_col and pd.api.types.is_numeric_dtype(df[c])
    ]


def load_data(csv_path):
    """
    Load CSV. X = numeric features only. y_true = encoded labels if a label column exists, else None.
    """
    df = pd.read_csv(csv_path)
    label_col = infer_label_column(df)
    feature_cols = get_numeric_feature_columns(df, label_col)

    if len(feature_cols) < 2:
        raise ValueError(
            f"Need at least 2 numeric feature columns. Found: {feature_cols}"
        )

    X = df[feature_cols].values.astype(np.float64)
    y_true = None
    class_names = None

    if label_col is not None:
        y_raw = df[label_col].astype(str).values
        le = LabelEncoder()
        y_true = le.fit_transform(y_raw)
        class_names = list(le.classes_)

    return X, y_true, class_names, feature_cols


def run_dbscan_grid(X_scaled, eps_range, min_samples_options):
    """Run DBSCAN for each (eps, min_samples); return list of dicts with metrics."""
    rows = []
    for eps in eps_range:
        for min_samples in min_samples_options:
            if min_samples > X_scaled.shape[0]:
                continue
            model = DBSCAN(eps=float(eps), min_samples=min_samples)
            labels = model.fit_predict(X_scaled)
            n_clusters = len(set(labels) - {-1})
            n_noise = np.sum(labels == -1)
            n = len(labels)
            pct_noise = 100.0 * n_noise / n if n else 0.0

            sil = np.nan
            if n_clusters > 1 and n_noise < n:
                sil = silhouette_score(
                    X_scaled, labels, metric="euclidean",
                    sample_size=min(SILHOUETTE_SAMPLE_SIZE, n),
                )

            rows.append({
                "eps": round(float(eps), 2),
                "min_samples": int(min_samples),
                "n_clusters": n_clusters,
                "pct_noise": round(pct_noise, 2),
                "silhouette": round(sil, 4) if not np.isnan(sil) else None,
            })
    return rows


def plot_pca_clusters(
    X_scaled,
    labels,
    eps,
    min_samples,
    figures_dir,
    title_suffix="",
    X2=None,
    pca_obj=None,
):
    """2D PCA plot colored by cluster label (including noise). Optional precomputed PCA."""
    if X2 is None or pca_obj is None:
        pca_obj = PCA(n_components=2, random_state=42)
        X2 = pca_obj.fit_transform(X_scaled)
    var1, var2 = pca_obj.explained_variance_ratio_ * 100

    uniq = np.unique(labels)
    n_uniq = len(uniq)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    fig.patch.set_facecolor(FIG_FACECOLOR)
    ax.set_facecolor(AX_FACECOLOR)

    # Distinct palette: clusters from tab10, noise in gray
    for i, c in enumerate(uniq):
        mask = labels == c
        if c == -1:
            color = NOISE_COLOR
            marker, edge = "X", (0.35, 0.35, 0.4, 0.9)
            size = 80
            z = 0
        else:
            color = plt.cm.tab10((c % 10) / 10.0)
            marker, edge = "o", (0.2, 0.2, 0.25, 0.6)
            size = 72
            z = 1
        label_str = "noise" if c == -1 else f"cluster {c}"
        ax.scatter(
            X2[mask, 0],
            X2[mask, 1],
            c=[color],
            label=label_str,
            s=size,
            alpha=0.88,
            edgecolors=edge,
            linewidths=1.0,
            marker=marker,
            zorder=z,
        )

    ax.set_xlabel(f"PC1 ({var1:.1f}% var.)", fontsize=11, fontweight="500")
    ax.set_ylabel(f"PC2 ({var2:.1f}% var.)", fontsize=11, fontweight="500")
    ax.set_title(
        f"DBSCAN (PCA 2D){title_suffix}\neps={eps}, min_samples={min_samples}",
        fontsize=12,
        fontweight="600",
        pad=10,
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=10,
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        edgecolor=SPINE_COLOR,
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(1.2)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    out = figures_dir / f"dbscan_pca_eps{eps}_mins{min_samples}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluation_with_labels(y_true, labels, class_names):
    """Compute ARI, NMI and best-mapping confusion-like table."""
    # ARI and NMI: -1 (noise) is treated as a separate label
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels, average_method="arithmetic")

    # Best mapping: for each cluster, most frequent true class
    cluster_ids = sorted(set(labels))
    mapping = []
    # Count matrix: rows = true class, cols = cluster (including noise)
    true_names = class_names or [str(i) for i in range(len(np.unique(y_true)))]
    cluster_names = ["noise" if c == -1 else f"cluster_{c}" for c in cluster_ids]
    n_true = len(true_names)
    n_clusters = len(cluster_names)
    count_mat = np.zeros((n_true, n_clusters))
    for j, c in enumerate(cluster_ids):
        mask = labels == c
        for i in range(n_true):
            count_mat[i, j] = np.sum((y_true == i) & mask)

    # Table: cluster -> most frequent true class
    print("\n--- Best mapping (cluster -> most frequent true class) ---")
    print(f"{'Cluster':<15} {'Most frequent true class':<25} {'Count':<8}")
    print("-" * 50)
    for j, c in enumerate(cluster_ids):
        col = count_mat[:, j]
        if np.sum(col) == 0:
            continue
        pred_true_idx = int(np.argmax(col))
        count = int(col[pred_true_idx])
        cname = "noise" if c == -1 else f"cluster_{c}"
        print(f"{cname:<15} {true_names[pred_true_idx]:<25} {count:<8}")

    # Confusion-like: rows = true class, columns = cluster (formatted grid)
    print("\n--- Count table (rows = true class, columns = cluster) ---")
    first_w = max(14, max(len(n) for n in true_names))
    col_w = max(10, max(len(n) for n in cluster_names))
    head = ("True \\ Cluster").ljust(first_w) + " ".join(cn.ljust(col_w) for cn in cluster_names)
    print(head)
    print("-" * len(head))
    for i in range(n_true):
        row = true_names[i].ljust(first_w) + " ".join(
            str(int(count_mat[i, j])).ljust(col_w) for j in range(n_clusters)
        )
        print(row)

    return {"ARI": round(float(ari), 4), "NMI": round(float(nmi), 4)}, count_mat


def main():
    global DATA_PATH

    parser = argparse.ArgumentParser(description="DBSCAN clustering on Iris CSV")
    parser.add_argument("--data", required=True, help="Path to Iris CSV")
    parser.add_argument("--results-dir", default="results", help="Directory for results and figures")
    args = parser.parse_args()

    DATA_PATH = args.data
    if not os.path.isfile(DATA_PATH):
        raise SystemExit(f"File not found: {DATA_PATH}")

    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load
    X, y_true, class_names, feature_cols = load_data(DATA_PATH)
    n_samples, n_features = X.shape
    print(f"Data: {DATA_PATH}")
    print(f"Features: {feature_cols}")
    print(f"Samples: {n_samples}, Features: {n_features}")
    print(f"True labels: {'yes' if y_true is not None else 'no'}")

    # Preprocessing: standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Grid search
    print("\nRunning DBSCAN grid (eps x min_samples)...")
    grid_rows = run_dbscan_grid(X_scaled, EPS_RANGE, MIN_SAMPLES_OPTIONS)
    df_grid = pd.DataFrame(grid_rows)

    # Valid configs: at least 2 clusters and silhouette computed
    valid = df_grid[df_grid["silhouette"].notna()].copy()
    # Best = highest silhouette; tie-break: lower pct_noise, then more clusters
    valid = valid.sort_values(
        ["silhouette", "pct_noise", "n_clusters"],
        ascending=[False, True, False],
    ).reset_index(drop=True)

    if len(valid) == 0:
        print("No valid configuration (need at least one with >1 cluster and not all noise).")
        best_row = df_grid.sort_values("n_clusters", ascending=False).iloc[0]
        best_eps = best_row["eps"]
        best_min_samples = int(best_row["min_samples"])
    else:
        best_row = valid.iloc[0]
        best_eps = best_row["eps"]
        best_min_samples = int(best_row["min_samples"])
        print("\n--- Top 10 configurations (by silhouette) ---")
        top10 = valid.head(10)
        print(top10.to_string(index=False))
        print(f"\nBest: eps={best_eps}, min_samples={best_min_samples} -> silhouette={best_row['silhouette']}")

    # Save grid CSV
    df_grid.to_csv(results_dir / GRID_CSV, index=False)
    print(f"\nGrid saved to {results_dir / GRID_CSV}")

    # Fit best model and get labels
    best_model = DBSCAN(eps=best_eps, min_samples=best_min_samples)
    best_labels = best_model.fit_predict(X_scaled)
    n_clusters_best = len(set(best_labels) - {-1})
    pct_noise_best = 100.0 * np.sum(best_labels == -1) / len(best_labels)
    sil_best = np.nan
    if n_clusters_best > 1:
        sil_best = silhouette_score(
            X_scaled,
            best_labels,
            metric="euclidean",
            sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(best_labels)),
        )

    # PCA once for all plots (same X_scaled)
    pca = PCA(n_components=2, random_state=42)
    X2_pca = pca.fit_transform(X_scaled)

    # PCA plot for best
    plot_pca_clusters(
        X_scaled,
        best_labels,
        best_eps,
        best_min_samples,
        figures_dir,
        title_suffix=" (best)",
        X2=X2_pca,
        pca_obj=pca,
    )
    # PCA plots for top 10 (avoid duplicate if best is first)
    if len(valid) > 0:
        seen = {(best_eps, best_min_samples)}
        for _, row in valid.head(10).iterrows():
            key = (row["eps"], row["min_samples"])
            if key in seen:
                continue
            seen.add(key)
            model = DBSCAN(eps=row["eps"], min_samples=int(row["min_samples"]))
            labels = model.fit_predict(X_scaled)
            plot_pca_clusters(
                X_scaled,
                labels,
                row["eps"],
                int(row["min_samples"]),
                figures_dir,
                X2=X2_pca,
                pca_obj=pca,
            )

    # Additional PCA plots for requested (eps, min_samples) pairs
    for eps, min_samples in [(1.3, 3), (1.9, 3)]:
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X_scaled)
        plot_pca_clusters(
            X_scaled,
            labels,
            eps,
            min_samples,
            figures_dir,
            X2=X2_pca,
            pca_obj=pca,
        )

    # Summary for best
    best_summary = {
        "eps": best_eps,
        "min_samples": best_min_samples,
        "n_clusters": int(n_clusters_best),
        "pct_noise": round(float(pct_noise_best), 2),
        "silhouette": round(float(sil_best), 4) if not np.isnan(sil_best) else None,
    }

    # Evaluation with true labels
    if y_true is not None:
        eval_metrics, count_mat = evaluation_with_labels(
            y_true, best_labels, class_names
        )
        best_summary["ARI"] = eval_metrics["ARI"]
        best_summary["NMI"] = eval_metrics["NMI"]
        print(f"\nBest config ARI: {eval_metrics['ARI']}, NMI: {eval_metrics['NMI']}")

    with open(results_dir / BEST_JSON, "w") as f:
        json.dump(best_summary, f, indent=2)
    print(f"\nBest summary saved to {results_dir / BEST_JSON}")
    print("PCA plots saved to", figures_dir)


if __name__ == "__main__":
    main()
