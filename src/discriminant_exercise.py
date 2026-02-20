#!/usr/bin/env python3
"""
Section 4: Discriminant functions for the normal density.
Given test sets A and B, compute LDA and plot: scatter, class means,
and the line connecting the means (or discriminant direction).
Use: python src/discriminant_exercise.py
Output: figures/discriminant_AB.png (and printed means/covariance for hand comparison)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from pathlib import Path

# Test sets from the lab (rows = features, cols = samples)
# A = [2 2 4 4; 6 0 6 0]  -> 2 features, 4 samples
# B = [8 8 10 10; 2 4 2 4]
A = np.array([[2, 2, 4, 4], [6, 0, 6, 0]])   # shape (2, 4)
B = np.array([[8, 8, 10, 10], [2, 4, 2, 4]])  # shape (2, 4)

# For sklearn: samples as rows, features as columns
X_A = A.T  # (4, 2)
X_B = B.T  # (4, 2)
X = np.vstack([X_A, X_B])
y = np.array([0] * 4 + [1] * 4)  # class 0 = A, class 1 = B

# Class means (for hand computation comparison)
mean_A = X_A.mean(axis=0)
mean_B = X_B.mean(axis=0)
cov_A = np.cov(X_A.T, ddof=0)   # MLE: divide by n (to match slides)
cov_B = np.cov(X_B.T, ddof=0)
print("Class A: mean =", mean_A, "\n  cov =\n", cov_A)
print("Class B: mean =", mean_B, "\n  cov =\n", cov_B)

# LDA
lda = LinearDiscriminantAnalysis(n_components=1)
lda.fit(X, y)
center = X.mean(axis=0)
w = lda.coef_[0] / np.linalg.norm(lda.coef_[0])
t = np.linspace(-5, 5, 2)
line_pts = center[np.newaxis, :] + np.outer(t, w)

# Plot
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(X_A[:, 0], X_A[:, 1], label="Class A", s=80, alpha=0.8, edgecolors="k")
ax.scatter(X_B[:, 0], X_B[:, 1], label="Class B", s=80, alpha=0.8, edgecolors="k")
ax.scatter(mean_A[0], mean_A[1], marker="*", s=300, c="C0", edgecolors="k", label="Mean A", zorder=5)
ax.scatter(mean_B[0], mean_B[1], marker="*", s=300, c="C1", edgecolors="k", label="Mean B", zorder=5)
ax.plot([mean_A[0], mean_B[0]], [mean_A[1], mean_B[1]], "k--", linewidth=1, alpha=0.7, label="Means connection")
ax.plot(line_pts[:, 0], line_pts[:, 1], "g-", linewidth=2, label="LDA discriminant direction")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.set_title("Section 4: Discriminant function — Class A vs B (LDA)")
ax.legend(loc="best")
ax.grid(True, alpha=0.3)
ax.set_aspect("equal", adjustable="datalim")
fig.tight_layout()
out_dir = Path(__file__).resolve().parent.parent / "results" / "figures"
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "discriminant_AB.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Plot saved to results/figures/discriminant_AB.png")
