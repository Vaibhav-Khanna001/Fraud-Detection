"""Score a model from its fraud scores and choose the cut-off for flagging fraud."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)


def metrics(y, scores, threshold):
    """Flag every row scoring at or above the threshold and report how that did."""
    flagged = np.asarray(scores) >= threshold
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y, flagged, labels=[0, 1]).ravel())
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "pr_auc": float(average_precision_score(y, scores)),
        "threshold": float(threshold),
        "frauds_caught": tp,
        "frauds_missed": fn,
        "false_alarms": fp,
        "genuine_passed": tn,
    }


def best_threshold(y, scores):
    """Return the cut-off with the best F1. Use validation data here, never test."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[f1.argmax()])


def intervals(result, resamples=10_000, seed=42):
    """95% ranges for precision and recall, from redrawing the test rows at random."""
    names = ["frauds_caught", "false_alarms", "frauds_missed", "genuine_passed"]
    counts = np.array([result[name] for name in names])
    total = counts.sum()
    draws = np.random.default_rng(seed).multinomial(total, counts / total, resamples)
    caught, alarms, missed, _ = draws.T
    return {
        "precision": np.percentile(caught / (caught + alarms), [2.5, 97.5]).tolist(),
        "recall": np.percentile(caught / (caught + missed), [2.5, 97.5]).tolist(),
    }