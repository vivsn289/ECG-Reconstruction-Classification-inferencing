# tests/test_calibration.py
#
# Calibration fitting, calibration metrics and threshold selection on
# synthetic data with known answers (no model, no PTB-XL).

import numpy as np
import pytest

from src_ecg_1d.training.calibration import (
    Calibration,
    apply_calibration,
    best_f1_thresholds,
    bootstrap_ci,
    brier_per_class,
    ece_per_class,
    fit_calibration,
    nll_per_class,
    record_prediction,
)
from src_ecg_1d.training.metrics import per_class_auroc, per_class_f1


def _synthetic(a, b, n=200_000, seed=0):
    """Logits z ~ N(0, 2^2); labels drawn from the TRUE model sigmoid(a z + b)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    z = rng.normal(0, 2, size=(n, a.size))
    y = (rng.random((n, a.size)) < 1 / (1 + np.exp(-(a * z + b)))).astype(int)
    return z, y


def test_platt_recovers_known_slope_and_intercept():
    z, y = _synthetic(a=[0.5, 1.5], b=[-1.5, 0.7])
    p = fit_calibration(z, y, "platt")
    np.testing.assert_allclose(p["a"], [0.5, 1.5], atol=0.03)
    np.testing.assert_allclose(p["b"], [-1.5, 0.7], atol=0.03)


def test_temperature_recovers_T_when_there_is_no_shift():
    z, y = _synthetic(a=[0.5, 0.5], b=[0.0, 0.0])          # true T = 2 for both classes
    assert fit_calibration(z, y, "temperature")["T"] == pytest.approx(2.0, abs=0.05)
    np.testing.assert_allclose(fit_calibration(z, y, "class_temperature")["T"], [2.0, 2.0], atol=0.05)


def test_temperature_cannot_remove_a_shift_but_platt_can():
    # a pos_weight-like problem: logits are right in scale but 2 too high
    z, y = _synthetic(a=[1.0], b=[-2.0])
    nll = {m: nll_per_class(y, apply_calibration(z, m, fit_calibration(z, y, m)))[0]
           for m in ("none", "temperature", "platt")}
    assert nll["platt"] < nll["temperature"] - 0.01 < nll["none"]
    # temperature keeps sigmoid(0) = 0.5 whatever T is; Platt moves it to sigmoid(-2)
    assert apply_calibration([[0.0]], "temperature", {"T": 3.0})[0, 0] == 0.5
    assert apply_calibration([[0.0]], "platt", fit_calibration(z, y, "platt"))[0, 0] == pytest.approx(
        1 / (1 + np.exp(2)), abs=0.01)


def test_monotonic_calibration_keeps_auroc_and_best_f1():
    z, y = _synthetic(a=[1.0, 0.4], b=[-2.0, 1.0], n=5000)
    raw = 1 / (1 + np.exp(-z))
    cal = apply_calibration(z, "platt", fit_calibration(z, y, "platt"))
    np.testing.assert_allclose(per_class_auroc(y, cal), per_class_auroc(y, raw), atol=1e-12)
    np.testing.assert_allclose(best_f1_thresholds(y, cal)[1], best_f1_thresholds(y, raw)[1], atol=1e-12)


def test_ece_hand_example_both_binnings():
    # bin [0, 1/15): p=0.05 twice, observed 1/2 -> |0.5-0.05| * 2/4 = 0.225
    # bin [14/15, 1]: p=0.95 twice, observed 1   -> |1-0.95|   * 2/4 = 0.025
    y = np.array([[0], [1], [1], [1]])
    p = np.array([[0.05], [0.05], [0.95], [0.95]])
    assert ece_per_class(y, p, 15, "uniform")[0] == pytest.approx(0.25)
    assert ece_per_class(y, p, 2, "adaptive")[0] == pytest.approx(0.25)   # same 2+2 split
    # one adaptive bin = |mean(y) - mean(p)| = |0.75 - 0.5|
    assert ece_per_class(y, p, 1, "adaptive")[0] == pytest.approx(0.25)


def test_ece_near_zero_when_calibrated():
    rng = np.random.default_rng(1)
    p = rng.random((100_000, 1))
    y = (rng.random((100_000, 1)) < p).astype(int)
    assert ece_per_class(y, p, 15, "uniform")[0] < 0.01
    assert ece_per_class(y, p, 15, "adaptive")[0] < 0.01


def test_brier_hand_example():
    y = np.array([[1], [0]])
    p = np.array([[0.8], [0.4]])
    assert brier_per_class(y, p)[0] == pytest.approx((0.04 + 0.16) / 2)


def test_best_f1_threshold_hand_example():
    # cuts: p>=0.9 F1=2/3, >=0.6 F1=1/2, >=0.4 F1=4/5, >=0.1 F1=2/3 -> cut at 0.4,
    # threshold = midpoint to the next lower score (0.1) = 0.25
    y = np.array([[1], [1], [0], [0]])
    p = np.array([[0.9], [0.4], [0.6], [0.1]])
    th, f1 = best_f1_thresholds(y, p)
    assert th[0] == pytest.approx(0.25) and f1[0] == pytest.approx(0.8)
    assert per_class_f1(y, p, th)[0] == pytest.approx(0.8)     # consistent with metrics.py


def test_bootstrap_ci_brackets_point():
    z, y = _synthetic(a=[1.0], b=[0.0], n=2000)
    pt, lo, hi, _ = bootstrap_ci(lambda yy, pp: ece_per_class(yy, pp)[0], y, 1 / (1 + np.exp(-z)), n_boot=200)
    assert lo <= pt <= hi and hi - lo < 0.1


def test_calibration_roundtrip_and_checkpoint_hash_check(tmp_path):
    ck = tmp_path / "best.pt"
    ck.write_bytes(b"weights")
    import hashlib
    cal = Calibration("platt", {"a": [1, 1, 1, 1, 1], "b": [0, -1, 0, 0, 0]}, np.full(5, 0.3),
                      meta={"checkpoint_sha256": hashlib.sha256(b"weights").hexdigest()})
    path = str(tmp_path / "calibration.json")
    cal.save(path)
    back = Calibration.load(path, checkpoint_path=str(ck))
    assert back.method == "platt" and np.allclose(back.thresholds, 0.3)
    ck.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="refit"):
        Calibration.load(path, checkpoint_path=str(ck))


def test_record_prediction_ranks_on_calibrated_probs():
    # raw: class 0 (logit 2.0) beats class 1 (logit 1.5); Platt shifts class 0 down by 2
    cal = Calibration("platt", {"a": [1] * 5, "b": [-2, 0, 0, 0, 0]}, np.array([0.5, 0.5, 0.9, 0.9, 0.9]))
    logits = np.array([[2.0, 1.5, -3, -3, -3], [2.0, 1.5, -3, -3, -3]])   # two identical windows
    r = record_prediction(logits, cal)
    assert (r["pred_class"], r["runner_up_class"]) == (1, 0)
    np.testing.assert_allclose(r["probs"][0], 0.5)          # sigmoid(2 - 2)
    # NORM 0.5 >= 0.5 and MI sigmoid(1.5)=0.82 >= 0.5; the rest are tiny vs 0.9
    assert r["positive_labels"] == ["NORM", "MI"]
    raw = record_prediction(logits, Calibration.identity())
    assert (raw["pred_class"], raw["runner_up_class"]) == (0, 1)


def test_bootstrap_reports_upward_bias_of_ece_for_calibrated_model():
    # ECE of a perfectly calibrated model is > 0 from bin noise alone, and the
    # bootstrap mean is higher still: boot_mean - point estimates that bias
    rng = np.random.default_rng(3)
    p = rng.random((2000, 1))
    y = (rng.random((2000, 1)) < p).astype(int)
    pt, lo, hi, bm = bootstrap_ci(lambda yy, pp: ece_per_class(yy, pp, 15, "uniform")[0], y, p, 300)
    assert bm > pt > 0 and lo < hi
