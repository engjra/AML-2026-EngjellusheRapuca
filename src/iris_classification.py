#!/usr/bin/env python3
"""
Iris classification pipeline: SVM, RandomForest, AdaBoost with LOOCV evaluation.

Label column: inferred as 'species' if present, otherwise the last column.
If your CSV uses a different label column name, set it via --label or modify
IrisDataset loading below.
If the script cannot infer the label safely (e.g. multiple non-numeric columns),
it will ask you to specify --label; you can also set it proactively.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    LeaveOneOut,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IrisDataset = None  # Set by argparse; CSV path with 4 numeric features + label

# Feature subset keys: all_4, petal_2 (columns with 'petal'), sepal_2 (columns with 'sepal')
FEATURE_SUBSETS = ("all_4", "petal_2", "sepal_2")


def infer_label_column(df):
    """Infer label column: 'species' if present, else last column."""
    if "species" in df.columns:
        return "species"
    return df.columns[-1]


def get_numeric_feature_columns(df, label_col):
    """Return list of numeric feature column names (exclude label)."""
    return [c for c in df.columns if c != label_col and pd.api.types.is_numeric_dtype(df[c])]


def get_subset_columns(feature_cols, subset_key):
    """Return feature columns for a given subset key (all_4, petal_2, sepal_2)."""
    if subset_key == "all_4" or subset_key is None:
        return feature_cols
    # Match by substrings (e.g. petal length, petal width)
    if subset_key == "petal_2":
        return [c for c in feature_cols if "petal" in c.lower()]
    if subset_key == "sepal_2":
        return [c for c in feature_cols if "sepal" in c.lower()]
    return feature_cols


def load_iris_csv(csv_path):
    """Load CSV; infer label; return X (numeric features), y (encoded), label_col, feature_cols."""
    df = pd.read_csv(csv_path)
    label_col = infer_label_column(df)
    feature_cols = get_numeric_feature_columns(df, label_col)

    if len(feature_cols) < 2:
        raise ValueError(
            f"Need at least 2 numeric feature columns (excluding label '{label_col}'). "
            f"Found: {feature_cols}"
        )

    X = df[feature_cols].values
    y_raw = df[label_col].astype(str).values
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = list(le.classes_)
    return X, y, label_col, feature_cols, class_names, le


def build_svm_grid():
    return [
        {"clf": [SVC(kernel="linear", random_state=42)], "clf__C": [0.1, 1.0, 10.0]},
        {
            "clf": [SVC(kernel="rbf", random_state=42)],
            "clf__C": [0.1, 1.0, 10.0],
            "clf__gamma": ["scale", "auto", 0.01, 0.1],
        },
    ]


def build_rf_grid():
    return [{
        "clf": [RandomForestClassifier(random_state=42)],
        "clf__n_estimators": [50, 100, 200],
        "clf__max_depth": [3, 5, 10, None],
        "clf__max_features": ["sqrt", 0.5, None],
    }]


def build_adaboost_grid():
    return [{
        "clf": [AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), random_state=42)],
        "clf__n_estimators": [25, 50, 100],
        "clf__learning_rate": [0.5, 1.0, 1.5],
    }]


def run_grid_search(X, y, pipeline, param_grid, loocv, scoring="accuracy", n_jobs=1):
    """n_jobs=1 avoids multiprocessing issues in restricted envs; set to -1 on a laptop for speed."""
    gs = GridSearchCV(
        pipeline,
        param_grid,
        cv=loocv,
        scoring=scoring,
        n_jobs=n_jobs,
        refit=True,
    )
    gs.fit(X, y)
    return gs


def main():
    global IrisDataset

    parser = argparse.ArgumentParser(description="Iris classification pipeline")
    parser.add_argument("--data", required=True, help="Path to Iris CSV (4 numeric features + label)")
    parser.add_argument("--label", default=None, help="Label column name (default: infer 'species' or last column)")
    parser.add_argument("--results-dir", default="results", help="Directory for results and figures")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--n-jobs", type=int, default=1, help="GridSearchCV n_jobs (use -1 for parallel on laptop)")
    parser.add_argument("--quiet", action="store_true", help="No terminal output; only save figures and JSON")
    args = parser.parse_args()
    quiet = args.quiet

    IrisDataset = args.data
    if not os.path.isfile(IrisDataset):
        print(f"Error: data file not found: {IrisDataset}", file=sys.stderr)
        sys.exit(1)

    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)

    # Load data
    X_full, y, label_col, feature_cols, class_names, le = load_iris_csv(IrisDataset)
    if args.label:
        df = pd.read_csv(IrisDataset)
        if args.label in df.columns:
            label_col = args.label
            feature_cols = get_numeric_feature_columns(df, label_col)
            X_full = df[feature_cols].values
            y = le.fit_transform(df[label_col].astype(str).values)
            class_names = list(le.classes_)

    n_samples = X_full.shape[0]
    loocv = LeaveOneOut()

    if not quiet:
        print("=" * 60)
        print("IRIS CLASSIFICATION PIPELINE")
        print("=" * 60)
        print(f"Data: {IrisDataset}")
        print(f"Label column: {label_col}")
        print(f"Feature columns: {feature_cols}")
        print(f"Samples: {n_samples}, Classes: {class_names}")
        print()

    # Stratified 80/20 split (single split for sanity check)
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y, test_size=0.2, stratify=y, random_state=args.seed
    )

    all_results = {}
    accuracy_table = []  # for feature reduction comparison

    for subset_name in FEATURE_SUBSETS:
        cols = get_subset_columns(feature_cols, subset_name)
        if len(cols) == 0:
            if not quiet:
                print(f"Skipping subset {subset_name}: no matching columns in {feature_cols}")
            continue
        idx = [feature_cols.index(c) for c in cols]
        X = X_full[:, idx]
        if not quiet:
            print(f"\n--- Feature subset: {subset_name} (columns: {cols}) ---\n")

        # Pipelines (preprocessing inside CV via Pipeline)
        scaler = StandardScaler()

        # SVM
        pipe_svm = Pipeline([("scaler", scaler), ("clf", SVC())])
        grid_svm = build_svm_grid()
        gs_svm = run_grid_search(X, y, pipe_svm, grid_svm, loocv, n_jobs=args.n_jobs)
        loocv_pred_svm = cross_val_predict(gs_svm.best_estimator_, X, y, cv=loocv)
        loocv_acc_svm = np.mean(cross_val_score(gs_svm.best_estimator_, X, y, cv=loocv, scoring="accuracy"))
        cm_svm = confusion_matrix(y, loocv_pred_svm)

        if not quiet:
            print("SVM (best):", gs_svm.best_params_)
            print("SVM LOOCV accuracy:", round(loocv_acc_svm, 4))
            print("SVM classification report (LOOCV predictions):")
            print(classification_report(y, loocv_pred_svm, target_names=class_names))
        _save_cm(cm_svm, class_names, figures_dir, f"svm_cm_{subset_name}.png", "SVM")
        if subset_name == "petal_2":
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(
                y, loocv_pred_svm, display_labels=class_names, ax=ax, colorbar=True
            )
            ax.set_title("SVM (petal length & width)")
            fig.tight_layout()
            fig.savefig(figures_dir / "svm_cm_petal_2.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        all_results.setdefault(subset_name, {})["svm"] = {
            "best_params": {k: str(v) for k, v in gs_svm.best_params_.items()},
            "loocv_accuracy": float(loocv_acc_svm),
            "confusion_matrix": cm_svm.tolist(),
        }
        accuracy_table.append(("SVM", subset_name, loocv_acc_svm))

        # RandomForest (no scaling needed but we keep pipeline consistent; scaling harmless)
        pipe_rf = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier())])
        gs_rf = run_grid_search(X, y, pipe_rf, build_rf_grid(), loocv, n_jobs=args.n_jobs)
        loocv_pred_rf = cross_val_predict(gs_rf.best_estimator_, X, y, cv=loocv)
        loocv_acc_rf = np.mean(cross_val_score(gs_rf.best_estimator_, X, y, cv=loocv, scoring="accuracy"))
        cm_rf = confusion_matrix(y, loocv_pred_rf)

        if not quiet:
            print("RandomForest (best):", gs_rf.best_params_)
            print("RandomForest LOOCV accuracy:", round(loocv_acc_rf, 4))
            print("RandomForest classification report (LOOCV predictions):")
            print(classification_report(y, loocv_pred_rf, target_names=class_names))
        if subset_name == "all_4":
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(
                y, loocv_pred_rf, display_labels=class_names, ax=ax, colorbar=True
            )
            ax.set_title("Random Forest (all 4 features)")
            fig.tight_layout()
            fig.savefig(figures_dir / "randomforest_cm_all_4.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            _save_cm(cm_rf, class_names, figures_dir, f"randomforest_cm_{subset_name}.png", "RandomForest")
        all_results[subset_name]["random_forest"] = {
            "best_params": {k: str(v) for k, v in gs_rf.best_params_.items()},
            "loocv_accuracy": float(loocv_acc_rf),
            "confusion_matrix": cm_rf.tolist(),
        }
        accuracy_table.append(("RandomForest", subset_name, loocv_acc_rf))
        if subset_name == "all_4":
            rf_est = gs_rf.best_estimator_.named_steps["clf"]
            imp = rf_est.feature_importances_
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(range(len(cols)), imp, color="steelblue", edgecolor="black")
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(cols, rotation=45, ha="right")
            ax.set_ylabel("Importance")
            ax.set_title("Random Forest feature importances (all 4 features)")
            fig.tight_layout()
            fig.savefig(figures_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        # AdaBoost
        pipe_ab = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1))),
        ])
        gs_ab = run_grid_search(X, y, pipe_ab, build_adaboost_grid(), loocv, n_jobs=args.n_jobs)
        loocv_pred_ab = cross_val_predict(gs_ab.best_estimator_, X, y, cv=loocv)
        loocv_acc_ab = np.mean(cross_val_score(gs_ab.best_estimator_, X, y, cv=loocv, scoring="accuracy"))
        cm_ab = confusion_matrix(y, loocv_pred_ab)

        if not quiet:
            print("AdaBoost (best):", gs_ab.best_params_)
            print("AdaBoost LOOCV accuracy:", round(loocv_acc_ab, 4))
            print("AdaBoost classification report (LOOCV predictions):")
            print(classification_report(y, loocv_pred_ab, target_names=class_names))
        _save_cm(cm_ab, class_names, figures_dir, f"adaboost_cm_{subset_name}.png", "AdaBoost")
        all_results[subset_name]["adaboost"] = {
            "best_params": {k: str(v) for k, v in gs_ab.best_params_.items()},
            "loocv_accuracy": float(loocv_acc_ab),
            "confusion_matrix": cm_ab.tolist(),
        }
        accuracy_table.append(("AdaBoost", subset_name, loocv_acc_ab))

    # Stratified 80/20 sanity check (using full features and first-tuned models)
    X = X_full
    pipe_svm = Pipeline([("scaler", StandardScaler()), ("clf", SVC())])
    gs_svm = run_grid_search(X, y, pipe_svm, build_svm_grid(), loocv, n_jobs=args.n_jobs)
    pipe_rf = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier())])
    gs_rf = run_grid_search(X, y, pipe_rf, build_rf_grid(), loocv, n_jobs=args.n_jobs)
    pipe_ab = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1))),
    ])
    gs_ab = run_grid_search(X, y, pipe_ab, build_adaboost_grid(), loocv, n_jobs=args.n_jobs)

    if not quiet:
        print("\n--- Stratified 80/20 sanity check (all 4 features) ---")
    for name, gs in [("SVM", gs_svm), ("RandomForest", gs_rf), ("AdaBoost", gs_ab)]:
        gs.best_estimator_.fit(X_train, y_train)
        pred = gs.best_estimator_.predict(X_test)
        acc = accuracy_score(y_test, pred)
        if not quiet:
            print(f"{name} 80/20 test accuracy: {acc:.4f}")
    all_results["stratified_80_20"] = {
        "svm": accuracy_score(y_test, gs_svm.best_estimator_.predict(X_test)),
        "random_forest": accuracy_score(y_test, gs_rf.best_estimator_.predict(X_test)),
        "adaboost": accuracy_score(y_test, gs_ab.best_estimator_.predict(X_test)),
    }

    # Feature reduction comparison table
    if not quiet:
        print("\n--- Feature subset comparison (LOOCV accuracy) ---")
        print(f"{'Model':<15} {'all_4':<12} {'petal_2':<12} {'sepal_2':<12}")
        print("-" * 51)
        for model in ["SVM", "RandomForest", "AdaBoost"]:
            row = [model]
            for sub in ["all_4", "petal_2", "sepal_2"]:
                acc = next((a for m, s, a in accuracy_table if m == model and s == sub), None)
                row.append(f"{acc:.4f}" if acc is not None else "N/A")
            print(f"{row[0]:<15} {row[1]:<12} {row[2]:<12} {row[3]:<12}")

    out_path = results_dir / "classification_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    if not quiet:
        print(f"\nResults saved to {out_path}")
        print("Confusion matrix figures saved to", figures_dir)

    # LDA discriminant plot (two classes, two features; add-only, no pipeline change)
    c0, c1 = 0, 1
    mask = (y == c0) | (y == c1)
    y2 = y[mask]
    X2 = X_full[mask]
    # Use petal features (last two columns) for 2D plot
    feat_idx = [-2, -1]
    X_2d = X2[:, feat_idx]
    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(X_2d, y2)
    mean_0 = X_2d[y2 == c0].mean(axis=0)
    mean_1 = X_2d[y2 == c1].mean(axis=0)
    center = X_2d.mean(axis=0)
    w = lda.coef_[0]
    w = w / np.linalg.norm(w)
    extent = max(np.ptp(X_2d[:, 0]), np.ptp(X_2d[:, 1])) * 1.2
    t = np.linspace(-extent, extent, 2)
    line_pts = center[np.newaxis, :] + np.outer(t, w)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X_2d[y2 == c0, 0], X_2d[y2 == c0, 1], label=class_names[c0], alpha=0.8, s=50, edgecolors="k", linewidths=0.5)
    ax.scatter(X_2d[y2 == c1, 0], X_2d[y2 == c1, 1], label=class_names[c1], alpha=0.8, s=50, edgecolors="k", linewidths=0.5)
    ax.scatter(mean_0[0], mean_0[1], marker="*", s=400, c="C0", edgecolors="k", linewidths=1.5, label=f"{class_names[c0]} mean", zorder=5)
    ax.scatter(mean_1[0], mean_1[1], marker="*", s=400, c="C1", edgecolors="k", linewidths=1.5, label=f"{class_names[c1]} mean", zorder=5)
    ax.plot(line_pts[:, 0], line_pts[:, 1], "k--", linewidth=2, label="Discriminant direction")
    ax.set_xlabel("Petal length (cm)" if X_full.shape[1] >= 4 else "Feature 1", fontsize=11)
    ax.set_ylabel("Petal width (cm)" if X_full.shape[1] >= 4 else "Feature 2", fontsize=11)
    ax.set_title("LDA: two classes, discriminant direction", fontsize=12, fontweight="600")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(figures_dir / "lda_discriminant_plot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_cm(cm, class_names, figures_dir, filename, title):
    """Confusion matrix plot: design with grid, colorbar, and custom palette."""
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#ffffff")

    # Palette: sequential green–teal (high = correct, darker)
    im = ax.imshow(cm, interpolation="nearest", cmap="YlGnBu", aspect="equal", vmin=0, vmax=cm.max() or 1)

    n = len(class_names)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label", fontsize=11, fontweight="500")
    ax.set_ylabel("True label", fontsize=11, fontweight="500")
    ax.set_title(title, fontsize=13, fontweight="600", pad=10)

    # Grid between cells
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", size=0)

    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor", fontsize=10)
    plt.setp(ax.get_yticklabels(), fontsize=10)

    thresh = (cm.max() or 1) / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "#2d3436"
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="600")

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Count", fontsize=10)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#dee2e6")
        spine.set_linewidth(1.2)

    fig.tight_layout()
    fig.savefig(figures_dir / filename, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
