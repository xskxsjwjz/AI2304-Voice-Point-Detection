from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
)


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def evaluate_scores(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score > threshold).astype(np.int64)

    acc = float(accuracy_score(y_true, y_pred))

    # AUC / EER (may fail if only one class present)
    try:
        auc = float(roc_auc_score(y_true, y_score))
        eer = compute_eer(y_true, y_score)
    except Exception:
        auc = float("nan")
        eer = float("nan")

    # precision/recall/f1 (use zero_division=0 to avoid exceptions)
    try:
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
    except Exception:
        precision = float("nan")
        recall = float("nan")
        f1 = float("nan")

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "eer": eer,
        "threshold": float(threshold),
    }
