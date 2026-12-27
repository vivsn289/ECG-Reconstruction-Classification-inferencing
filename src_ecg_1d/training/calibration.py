# src_ecg_1d/training/calibration.py
#
# Post-hoc probability calibration and per-class decision thresholds for the
# multi-label classifier. Everything here is fitted on fold 9 (validation)
# only; see scripts/fit_calibration.py.
#
# Why this is needed: training used BCEWithLogitsLoss with pos_weight
# (neg/pos ratio per class), which adds roughly log(pos_weight_c) to every
# logit of class c. The sigmoid outputs are therefore inflated, differently
# per class: a per-class BIAS, not only a scale error.
#
# Methods (z = logit, one column per class c):
#   none               p_c = sigmoid(z_c)                        0 params
#   temperature        p_c = sigmoid(z_c / T)                    1 param
#   class_temperature  p_c = sigmoid(z_c / T_c)                  C params
#   platt              p_c = sigmoid(a_c * z_c + b_c), a_c > 0   2C params
# Temperature methods only rescale: they keep sigmoid(0) = 0.5, so they cannot
# undo a shift. Platt has an intercept b_c, so it can.
#
# All maps are strictly increasing in z_c (T > 0, a_c > 0 are enforced by
# fitting log T / log a), so within a class they preserve the ranking:
# per-class AUROC and the best achievable per-class F1 are unchanged. They
# change what the numbers mean (a calibrated 0.7 means "about 70% of such
# records are positive") and where a given decision threshold sits. They do
# NOT preserve the ranking ACROSS classes, which is why the predicted /
# runner-up class used by ΔIG can change after calibration.
#
# Fitting minimises the plain (unweighted) mean BCE on fold-9 logits with
# L-BFGS in float64. No pos_weight: calibration must match the real
# frequencies, not the reweighted training objective.

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from configs.config_1d import CLASS_NAMES

METHODS = ("none", "temperature", "class_temperature", "platt")


def n_params(method: str, num_classes: int) -> int:
    return {"none": 0, "temperature": 1, "class_temperature": num_classes, "platt": 2 * num_classes}[method]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


# ----------------------------------------------------------------------
# Fitting and applying
# ----------------------------------------------------------------------

def apply_calibration(logits, method: str, params: dict) -> np.ndarray:
    """Calibrated probabilities (N, C) from raw logits (N, C)."""
    z = np.asarray(logits, dtype=np.float64)
    if method == "none":
        return _sigmoid(z)
    if method == "temperature":
        return _sigmoid(z / float(params["T"]))
    if method == "class_temperature":
        return _sigmoid(z / np.asarray(params["T"], dtype=np.float64)[None, :])
    if method == "platt":
        a = np.asarray(params["a"], dtype=np.float64)[None, :]
        b = np.asarray(params["b"], dtype=np.float64)[None, :]
        return _sigmoid(a * z + b)
    raise ValueError(f"unknown calibration method {method!r}")


def fit_calibration(logits, labels, method: str, max_iter: int = 500) -> dict:
    """Fit `method` by minimising mean BCE(sigmoid(f(z)), y) with L-BFGS.

    Returns JSON-ready params: {} | {"T": float} | {"T": [C]} | {"a": [C], "b": [C]}.
    """
    if method == "none":
        return {}
    z = torch.as_tensor(np.asarray(logits, dtype=np.float64))
    y = torch.as_tensor(np.asarray(labels, dtype=np.float64))
    C = z.shape[1]

    if method == "temperature":
        log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        variables = [log_t]
        transform = lambda: z / log_t.exp()  # noqa: E731
    elif method == "class_temperature":
        log_t = torch.zeros(C, dtype=torch.float64, requires_grad=True)
        variables = [log_t]
        transform = lambda: z / log_t.exp()[None, :]  # noqa: E731
    elif method == "platt":
        log_a = torch.zeros(C, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(C, dtype=torch.float64, requires_grad=True)
        variables = [log_a, b]
        transform = lambda: z * log_a.exp()[None, :] + b[None, :]  # noqa: E731
    else:
        raise ValueError(f"unknown calibration method {method!r}")

    opt = torch.optim.LBFGS(variables, lr=1.0, max_iter=max_iter, tolerance_grad=1e-10,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(transform(), y)
        loss.backward()
        return loss

    opt.step(closure)

    if method == "temperature":
        return {"T": float(log_t.exp().item())}
    if method == "class_temperature":
        return {"T": log_t.exp().tolist()}
    return {"a": log_a.exp().tolist(), "b": b.tolist()}


# ----------------------------------------------------------------------
# Calibration metrics (per class; macro = unweighted mean over classes)
# ----------------------------------------------------------------------

def _bin_edges_indices(p_col, n_bins, strategy):
    if strategy == "uniform":
        # equal-width bins on [0, 1]; p = 1.0 goes in the last bin
        idx = np.minimum((p_col * n_bins).astype(int), n_bins - 1)
        return [np.flatnonzero(idx == b) for b in range(n_bins)]
    if strategy == "adaptive":
        # equal-mass bins: sort by p, split into n_bins chunks of (nearly) equal size
        order = np.argsort(p_col, kind="mergesort")
        return np.array_split(order, n_bins)
    raise ValueError(strategy)


def ece_per_class(y_true, y_prob, n_bins: int = 15, strategy: str = "uniform") -> np.ndarray:
    """Expected Calibration Error per class: sum_b (n_b / N) |mean(y)_b - mean(p)_b|.

    strategy="uniform": 15 equal-width bins on [0, 1] (the usual ECE).
    strategy="adaptive": 15 equal-mass bins (each holds ~N/15 records), which
    is less noisy when the probabilities pile up near 0, as they do for a
    rare class such as HYP.
    """
    y, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_prob, dtype=np.float64)
    out = np.zeros(y.shape[1])
    n = y.shape[0]
    for c in range(y.shape[1]):
        for idx in _bin_edges_indices(p[:, c], n_bins, strategy):
            if idx.size:
                out[c] += idx.size / n * abs(y[idx, c].mean() - p[idx, c].mean())
    return out


def brier_per_class(y_true, y_prob) -> np.ndarray:
    y, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_prob, dtype=np.float64)
    return ((p - y) ** 2).mean(axis=0)


def nll_per_class(y_true, y_prob, eps: float = 1e-12) -> np.ndarray:
    """Mean binary cross-entropy per class (the quantity the fits minimise)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=0)


def calibration_metrics(y_true, y_prob, n_bins: int = 15) -> dict:
    """Per-class arrays plus macro means for ECE (both binnings), Brier, NLL."""
    per = {
        "ece_uniform": ece_per_class(y_true, y_prob, n_bins, "uniform"),
        "ece_adaptive": ece_per_class(y_true, y_prob, n_bins, "adaptive"),
        "brier": brier_per_class(y_true, y_prob),
        "nll": nll_per_class(y_true, y_prob),
    }
    return {k: {"per_class": v, "macro": float(v.mean())} for k, v in per.items()}


def reliability_curve(y_true_col, y_prob_col, n_bins: int = 15, strategy: str = "uniform"):
    """(mean predicted, observed frequency, count) per non-empty bin, one class."""
    y, p = np.asarray(y_true_col, dtype=np.float64), np.asarray(y_prob_col, dtype=np.float64)
    rows = [(p[i].mean(), y[i].mean(), i.size) for i in _bin_edges_indices(p, n_bins, strategy) if i.size]
    return tuple(np.array(v) for v in zip(*rows))


def bootstrap_ci(stat_fn, y_true, y_prob, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap over records (rows). stat_fn(y, p) -> scalar or array.

    Returns (point, lo, hi, boot_mean), each shaped like stat_fn's output.
    boot_mean - point estimates the statistic's bias. It matters for ECE:
    binning noise only ever ADDS |error|, so ECE is biased upward and a
    resample adds that bias again; for a well-calibrated model the interval
    can then sit slightly above the point estimate. Report boot_mean with
    ECE so that shift is visible rather than mistaken for an error.
    """
    y, p = np.asarray(y_true), np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    point = np.asarray(stat_fn(y, p), dtype=np.float64)
    reps = np.empty((n_boot,) + point.shape)
    n = y.shape[0]
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        reps[i] = stat_fn(y[idx], p[idx])
    lo, hi = np.nanpercentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return point, lo, hi, np.nanmean(reps, axis=0)


# ----------------------------------------------------------------------
# Per-class decision thresholds
# ----------------------------------------------------------------------

def best_f1_thresholds(y_true, y_prob):
    """Per class, the threshold t maximising F1 of (p >= t).

    Every distinct score is a candidate cut; the returned threshold is the
    midpoint between the chosen score and the next lower distinct score, so
    it is not sitting exactly on a fold-9 value. Ties in F1 go to the higher
    threshold. Returns (thresholds (C,), best_f1 (C,)).
    """
    y, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_prob, dtype=np.float64)
    C = y.shape[1]
    th, best = np.zeros(C), np.zeros(C)
    for c in range(C):
        order = np.argsort(-p[:, c], kind="mergesort")
        ps, ys = p[order, c], y[order, c]
        tp = np.cumsum(ys)
        fp = np.cumsum(1 - ys)
        last_of_value = np.r_[ps[1:] != ps[:-1], True]   # cut after each block of equal scores
        tp, fp, cut_scores = tp[last_of_value], fp[last_of_value], ps[last_of_value]
        f1 = 2 * tp / (tp + fp + ys.sum())               # 2TP / (2TP + FP + FN)
        k = int(np.argmax(f1))                           # first max = highest threshold
        nxt = cut_scores[k + 1] if k + 1 < len(cut_scores) else 0.0
        th[c], best[c] = 0.5 * (cut_scores[k] + nxt), f1[k]
    return th, best


# ----------------------------------------------------------------------
# The saved artifact
# ----------------------------------------------------------------------

def calibration_path_for(checkpoint_path: str) -> str:
    """calibration.json lives next to the checkpoint it was fitted for."""
    return os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "calibration.json")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Calibration:
    method: str
    params: dict
    thresholds: np.ndarray
    class_names: list = field(default_factory=lambda: list(CLASS_NAMES))
    meta: dict = field(default_factory=dict)

    def probs(self, logits) -> np.ndarray:
        """Calibrated probabilities from raw logits, (N, C) or (C,)."""
        z = np.asarray(logits, dtype=np.float64)
        return apply_calibration(z.reshape(-1, z.shape[-1]), self.method, self.params).reshape(z.shape)

    def positives(self, probs) -> np.ndarray:
        """Boolean multi-label decision: calibrated prob >= per-class threshold."""
        return np.asarray(probs) >= self.thresholds

    @classmethod
    def identity(cls, threshold: float = 0.5, num_classes: int = len(CLASS_NAMES)):
        """Uncalibrated sigmoid with one shared threshold (tests / random models only)."""
        return cls("none", {}, np.full(num_classes, float(threshold)), meta={"identity": True})

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "params": self.params,
            "thresholds": {c: float(t) for c, t in zip(self.class_names, self.thresholds)},
            "class_names": list(self.class_names),
            **self.meta,
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, checkpoint_path: str = None) -> "Calibration":
        """Load calibration.json; if checkpoint_path is given, refuse a file
        fitted for different weights (SHA-256 mismatch)."""
        with open(path) as f:
            d = json.load(f)
        if d["class_names"] != list(CLASS_NAMES):
            raise ValueError(f"{path}: class order {d['class_names']} != {list(CLASS_NAMES)}")
        if checkpoint_path is not None:
            want = d.get("checkpoint_sha256")
            got = _sha256(checkpoint_path)
            if want != got:
                raise ValueError(f"{path} was fitted for checkpoint sha256 {str(want)[:12]}..., "
                                 f"but {checkpoint_path} is {got[:12]}...; refit calibration.")
        meta = {k: v for k, v in d.items() if k not in ("method", "params", "thresholds", "class_names")}
        th = np.array([d["thresholds"][c] for c in d["class_names"]], dtype=np.float64)
        return cls(d["method"], d["params"], th, d["class_names"], meta)


def load_calibration_for_checkpoint(checkpoint_path: str) -> Calibration:
    """The calibration.json next to `checkpoint_path`, verified against its SHA-256."""
    path = calibration_path_for(checkpoint_path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No calibration for {checkpoint_path} (expected {path}). Fit it on fold 9 with:\n"
            f"  python -m scripts.fit_calibration --checkpoint {checkpoint_path}")
    return Calibration.load(path, checkpoint_path=checkpoint_path)


# ----------------------------------------------------------------------
# Record-level prediction used by every downstream stage
# ----------------------------------------------------------------------

def record_prediction(window_logits, calibration: Calibration) -> dict:
    """Predicted / runner-up class and calibrated probabilities for one record.

    Record probability = mean over the record's windows of CALIBRATED window
    probabilities (same aggregation as scripts/evaluate_classifier.py).
    Predicted and runner-up = the two highest calibrated probabilities (ΔIG
    contrasts these two). positive_labels = every class whose calibrated
    probability reaches its own fold-9 threshold (the multi-label decision).
    """
    z = np.atleast_2d(np.asarray(window_logits, dtype=np.float64))
    cal = calibration.probs(z).mean(axis=0)
    raw = _sigmoid(z).mean(axis=0)
    order = np.argsort(-cal, kind="mergesort")
    names = calibration.class_names
    return {
        "probs": cal,
        "raw_probs": raw,
        "pred_class": int(order[0]),
        "runner_up_class": int(order[1]),
        "pred_class_name": names[order[0]],
        "runner_up_class_name": names[order[1]],
        "positive_labels": [names[c] for c in np.flatnonzero(calibration.positives(cal))],
        "calibration_method": calibration.method,
    }
