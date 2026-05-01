import numpy as np

from common.metrics import evaluate_scores


def search_best_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    lo: float = 0.1,
    hi: float = 0.9,
    num: int = 81,
) -> float:
    best_t = 0.5
    best_acc = -1.0
    for t in np.linspace(lo, hi, num):
        m = evaluate_scores(y_true, y_score, threshold=float(t))
        if m["accuracy"] > best_acc:
            best_acc = m["accuracy"]
            best_t = float(t)
    return best_t
