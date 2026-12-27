# src_ecg_1d/training/metrics.py
#
# Evaluation metrics for multi-label ECG classification (PTB-XL superclasses).
#
# PTB-XL is multi-label: a record can carry several superclasses at once, so
# every metric treats each class column as its own binary problem and then
# macro-averages (unweighted mean over classes, so rare HYP counts as much
# as common NORM).
#
# Inputs are numpy arrays (torch tensors are converted):
#   y_true: (N, C) multi-hot {0, 1}
#   y_prob: (N, C) probabilities in [0, 1] (sigmoid of the logits)
#
# Two families:
#   * Threshold-free: AUROC. Uses only the ranking of y_prob within a class:
#     the probability that a random positive scores above a random negative.
#     Selection, early stopping and seed comparison use macro-AUROC.
#   * Threshold-dependent: precision / recall / F1 after binarising
#     y_prob >= threshold (one threshold per class, or one shared scalar).
#     Undefined ratios (e.g. precision with no predicted positives) are 0,
#     the sklearn zero_division=0 convention.

import warnings

import numpy as np
from sklearn.metrics import roc_auc_score


def _np(a) -> np.ndarray:
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a)


def _check(y_true, y_score):
    y_true, y_score = _np(y_true), _np(y_score)
    if y_true.ndim != 2 or y_true.shape != y_score.shape:
        raise ValueError(f"expected matching (N, C) arrays, got {y_true.shape} and {y_score.shape}")
    return y_true.astype(int), y_score.astype(np.float64)


# ----------------------------------------------------------------------
# Threshold-free
# ----------------------------------------------------------------------

def per_class_auroc(y_true, y_prob) -> np.ndarray:
    """ROC AUC per class (sklearn roc_auc_score on each column).

    A class whose column has only positives or only negatives has no defined
    AUROC; it gets NaN and a warning (never silently 0.5).
    """
    y_true, y_prob = _check(y_true, y_prob)
    out = np.full(y_true.shape[1], np.nan)
    for c in range(y_true.shape[1]):
        if np.unique(y_true[:, c]).size < 2:
            warnings.warn(f"class {c}: only one label value present, AUROC undefined (NaN)")
            continue
        out[c] = roc_auc_score(y_true[:, c], y_prob[:, c])
    return out


def macro_auroc(y_true, y_prob) -> float:
    """Unweighted mean of per-class AUROC over classes where it is defined.

    Equals sklearn roc_auc_score(y_true, y_prob, average="macro") whenever
    every class has both labels present.
    """
    return float(np.nanmean(per_class_auroc(y_true, y_prob)))


# ----------------------------------------------------------------------
# Threshold-dependent
# ----------------------------------------------------------------------

def binarize(y_prob, thresholds=0.5) -> np.ndarray:
    """y_prob >= threshold, per class. `thresholds` is a scalar or a (C,) vector."""
    y_prob = _np(y_prob)
    t = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), (y_prob.shape[1],))
    return (y_prob >= t[None, :]).astype(int)


def per_class_precision_recall_f1(y_true, y_prob, thresholds=0.5) -> dict:
    """Per-class precision, recall, F1 and support at the given thresholds.

    Returns {"precision": (C,), "recall": (C,), "f1": (C,), "support": (C,)}.
    """
    # Counted directly rather than via sklearn.precision_recall_fscore_support:
    # with a single class column sklearn reads (N, 1) as a 1-D binary target
    # and labels=[0] then scores the NEGATIVE class.
    y_true, y_prob = _check(y_true, y_prob)
    y_pred = binarize(y_prob, thresholds)
    tp = ((y_pred == 1) & (y_true == 1)).sum(axis=0)
    fp = ((y_pred == 1) & (y_true == 0)).sum(axis=0)
    fn = ((y_pred == 0) & (y_true == 1)).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return {"precision": p, "recall": r, "f1": f, "support": tp + fn}


def per_class_f1(y_true, y_prob, thresholds=0.5) -> np.ndarray:
    return per_class_precision_recall_f1(y_true, y_prob, thresholds)["f1"]


def macro_f1(y_true, y_prob, thresholds=0.5) -> float:
    """Unweighted mean of per-class F1 at the given thresholds."""
    return float(per_class_f1(y_true, y_prob, thresholds).mean())


def subset_accuracy(y_true, y_prob, thresholds=0.5) -> float:
    """Fraction of samples whose whole label vector is predicted exactly (strict)."""
    y_true, y_prob = _check(y_true, y_prob)
    return float((binarize(y_prob, thresholds) == y_true).all(axis=1).mean())


# ----------------------------------------------------------------------
# Everything at once (for JSON / CSV)
# ----------------------------------------------------------------------

def classification_metrics(y_true, y_prob, class_names, thresholds=0.5) -> dict:
    """All metrics above, JSON-ready, with per-class entries keyed by name."""
    y_true, y_prob = _check(y_true, y_prob)
    auroc = per_class_auroc(y_true, y_prob)
    prf = per_class_precision_recall_f1(y_true, y_prob, thresholds)
    t = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), (y_true.shape[1],))
    per_class = {
        name: {
            "auroc": None if np.isnan(auroc[c]) else float(auroc[c]),
            "f1": float(prf["f1"][c]),
            "precision": float(prf["precision"][c]),
            "recall": float(prf["recall"][c]),
            "support": int(prf["support"][c]),
            "threshold": float(t[c]),
        }
        for c, name in enumerate(class_names)
    }
    return {
        "n_samples": int(y_true.shape[0]),
        "macro_auroc": float(np.nanmean(auroc)),
        "macro_f1": float(prf["f1"].mean()),
        "macro_precision": float(prf["precision"].mean()),
        "macro_recall": float(prf["recall"].mean()),
        "subset_accuracy": subset_accuracy(y_true, y_prob, thresholds),
        "per_class": per_class,
    }
