"""Metric calculations, threshold tuning, confusion matrix and PR curves.

Why these metrics (churn = imbalanced, ~26.5% positives)
--------------------------------------------------------
* PR-AUC (average precision): threshold-free ranking quality that focuses on
  the positive (churn) class; unlike ROC-AUC it is not inflated by the large
  number of easy negatives.
* Recall@Precision>=0.60: "of the churners, how many do we catch if we insist
  that at least 60% of retention offers go to real churners?" - maps directly
  to a retention-campaign budget.
* F1-macro: balanced view of both classes at the chosen operating threshold.
* Expected cost per customer: FN cost 5, FP cost 1 (see config) - the metric
  the decision threshold is actually optimised for.
* ROC-AUC and Brier score are reported for completeness / calibration.
Accuracy is deliberately NOT used for model selection: predicting "no churn"
for everyone already scores ~73%.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config  # noqa: E402


def recall_at_precision(y_true, y_score, min_precision: float = config.TARGET_PRECISION) -> float:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def expected_cost(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE) / len(y_true))


def tune_threshold(y_true, y_score) -> float:
    """Pick the probability threshold that minimises expected business cost.

    Must be called on the VALIDATION set only - tuning on test would leak.
    """
    grid = np.linspace(0.05, 0.95, 181)
    costs = [expected_cost(y_true, (y_score >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def compute_metrics(y_true, y_score, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) > 1
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4) if has_both else None,
        f"recall_at_precision_{config.TARGET_PRECISION:.2f}": round(
            recall_at_precision(y_true, y_score), 4
        ),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "f1_churn": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision_churn": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_churn": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, y_score)), 4),
        "expected_cost_per_customer": round(expected_cost(y_true, y_pred), 4),
        "threshold": round(float(threshold), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


# ---------------------------------------------------------------- plots
def plot_pr_curves(y_true, scores: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y_true, s)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(y_true, s):.3f})")
    ax.axhline(np.mean(y_true), ls="--", c="grey", lw=1, label="No-skill (prevalence)")
    ax.axhline(config.TARGET_PRECISION, ls=":", c="red", lw=1, label="Target precision")
    ax.set_xlabel("Recall (churners caught)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves - test set")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(cm: dict, title: str, out: Path) -> None:
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Pred: stay", "Pred: churn"])
    ax.set_yticks([0, 1], ["Actual: stay", "Actual: churn"])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_threshold_cost(y_true, y_score, chosen: float, out: Path) -> None:
    grid = np.linspace(0.05, 0.95, 181)
    costs = [expected_cost(y_true, (y_score >= t).astype(int)) for t in grid]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(grid, costs)
    ax.axvline(chosen, c="red", ls="--", label=f"Chosen threshold = {chosen:.2f}")
    ax.axvline(0.5, c="grey", ls=":", label="Default 0.50")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Expected cost per customer")
    ax.set_title("Threshold tuning on validation set (FN:FP cost = 5:1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
