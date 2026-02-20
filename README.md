# Classification and Clustering with Advanced ML Algorithms

Lab project (WT 2025/2026): supervised classification (SVM, Random Forest, AdaBoost) and unsupervised clustering (DBSCAN) on the Iris dataset.

## Requirements

- Python 3.8 or higher (tested with 3.13)
- Dependencies: `numpy`, `pandas`, `scikit-learn`, `matplotlib`

## Setup

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

## Dataset

- Place the Iris CSV in the project folder. Recommended: `IrisDataset/iris.csv` (or e.g. `iris.csv` in the project root).
- Expected format: 4 numeric feature columns and one label column (e.g. `species`). The label column is inferred automatically.

## Run

**1. Classification** (SVM, Random Forest, AdaBoost with LOOCV):

```bash
python src/iris_classification.py --data IrisDataset/iris.csv
```

Options: `--quiet`, `--results-dir results`, `--label <column>`

**2. Clustering** (DBSCAN):

```bash
python src/iris_dbscan.py --data IrisDataset/iris.csv
```

**3. Discriminant plot** (optional):

```bash
python src/discriminant_exercise.py
```

## Output

| Path | Description |
|------|-------------|
| `results/classification_results.json` | Metrics and confusion matrices |
| `results/dbscan_grid.csv`, `results/dbscan_best.json` | DBSCAN grid and best config |
| `results/figures/*.png` | Plots (confusion matrices, PCA, LDA, feature importance) |

## Submission

PDF report and ZIP (code + dataset). Upload to Moodle; use file names as specified in the lab instructions.
