# tests/test_metrics.py
#
# Metrics on a tiny hand-made example where every answer is worked out by
# hand below (no model, no data).
#
#            class 0          class 1
#   sample   y   p            y   p
#     0      1   0.9          0   0.2
#     1      1   0.4          1   0.8
#     2      0   0.6          1   0.7
#     3      0   0.1          0   0.3
#
# Class 0 AUROC: positive/negative pairs (0.9>0.6) (0.9>0.1) (0.4<0.6) (0.4>0.1)
#   -> 3 of 4 correctly ordered = 0.75.
# Class 1 AUROC: both positives (0.8, 0.7) above both negatives -> 1.0.
# Macro AUROC = (0.75 + 1.0) / 2 = 0.875.
#
# At threshold 0.5:
#   class 0 preds [1,0,1,0]: TP=1 FP=1 FN=1 -> P=0.5 R=0.5 F1=0.5
#   class 1 preds [0,1,1,0]: TP=2 FP=0 FN=0 -> P=1   R=1   F1=1
#   macro F1 = 0.75; subset accuracy: rows 0 and 3 exactly right -> 0.5
#
# At thresholds [0.35, 0.75]:
#   class 0 preds [1,1,1,0]: TP=2 FP=1 FN=0 -> P=2/3 R=1   F1=0.8
#   class 1 preds [0,1,0,0]: TP=1 FP=0 FN=1 -> P=1   R=0.5 F1=2/3
#   macro F1 = (0.8 + 2/3) / 2 = 11/15

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from src_ecg_1d.training.metrics import (
    binarize,
    classification_metrics,
    macro_auroc,
    macro_f1,
    per_class_auroc,
    per_class_f1,
    per_class_precision_recall_f1,
    subset_accuracy,
)

Y = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
P = np.array([[0.9, 0.2], [0.4, 0.8], [0.6, 0.7], [0.1, 0.3]])


def test_auroc_hand_example():
    np.testing.assert_allclose(per_class_auroc(Y, P), [0.75, 1.0])
    assert macro_auroc(Y, P) == pytest.approx(0.875)
    assert macro_auroc(Y, P) == pytest.approx(roc_auc_score(Y, P, average="macro"))


def test_auroc_is_threshold_free_and_rank_only():
    # any strictly increasing transform of the scores leaves AUROC unchanged
    np.testing.assert_allclose(per_class_auroc(Y, P ** 3), per_class_auroc(Y, P))
    np.testing.assert_allclose(per_class_auroc(Y, np.log(P)), per_class_auroc(Y, P))


def test_auroc_ties_count_half():
    assert per_class_auroc(np.array([[1], [0]]), np.array([[0.5], [0.5]]))[0] == pytest.approx(0.5)


def test_auroc_undefined_class_is_nan_not_half():
    y = np.array([[1, 1], [0, 1], [1, 1]])        # class 1 has no negatives
    p = np.array([[0.9, 0.1], [0.2, 0.5], [0.8, 0.9]])
    with pytest.warns(UserWarning, match="AUROC undefined"):
        auc = per_class_auroc(y, p)
    assert auc[0] == pytest.approx(1.0) and np.isnan(auc[1])
    with pytest.warns(UserWarning):
        assert macro_auroc(y, p) == pytest.approx(1.0)   # mean over defined classes


def test_prf_at_0p5():
    prf = per_class_precision_recall_f1(Y, P, 0.5)
    np.testing.assert_allclose(prf["precision"], [0.5, 1.0])
    np.testing.assert_allclose(prf["recall"], [0.5, 1.0])
    np.testing.assert_allclose(prf["f1"], [0.5, 1.0])
    np.testing.assert_array_equal(prf["support"], [2, 2])
    assert macro_f1(Y, P, 0.5) == pytest.approx(0.75)
    assert subset_accuracy(Y, P, 0.5) == pytest.approx(0.5)


def test_prf_with_threshold_vector():
    t = [0.35, 0.75]
    prf = per_class_precision_recall_f1(Y, P, t)
    np.testing.assert_allclose(prf["precision"], [2 / 3, 1.0])
    np.testing.assert_allclose(prf["recall"], [1.0, 0.5])
    np.testing.assert_allclose(prf["f1"], [0.8, 2 / 3])
    assert macro_f1(Y, P, t) == pytest.approx(11 / 15)


def test_threshold_is_inclusive_and_empty_predictions_score_zero():
    np.testing.assert_array_equal(binarize(np.array([[0.5, 0.49]]), 0.5), [[1, 0]])
    # threshold above every score -> no predicted positives -> P=R=F1=0, no crash
    np.testing.assert_allclose(per_class_f1(Y, P, [1.0, 1.0]), [0.0, 0.0])


def test_accepts_torch_tensors():
    assert macro_auroc(torch.tensor(Y), torch.tensor(P)) == pytest.approx(0.875)


def test_classification_metrics_bundle():
    m = classification_metrics(Y, P, ["A", "B"], thresholds=[0.35, 0.75])
    assert m["n_samples"] == 4
    assert m["macro_auroc"] == pytest.approx(0.875)
    assert m["macro_f1"] == pytest.approx(11 / 15)
    assert m["per_class"]["A"]["f1"] == pytest.approx(0.8)
    assert m["per_class"]["B"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["B"]["threshold"] == 0.75


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        macro_auroc(Y, P[:, :1])


def test_single_class_column_scores_the_positive_class():
    # regression: sklearn treats an (N, 1) indicator as 1-D binary and
    # labels=[0] would score the negative class (P=1, R=0.5 here)
    y = np.array([[1], [1], [0], [0]])
    p = np.array([[0.9], [0.4], [0.6], [0.1]])
    prf = per_class_precision_recall_f1(y, p, 0.25)          # preds [1,1,1,0]
    np.testing.assert_allclose(prf["precision"], [2 / 3])
    np.testing.assert_allclose(prf["recall"], [1.0])
    np.testing.assert_allclose(prf["f1"], [0.8])


def test_prf_matches_sklearn_on_multilabel():
    from sklearn.metrics import precision_recall_fscore_support
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (200, 5))
    p = rng.random((200, 5))
    ours = per_class_precision_recall_f1(y, p, 0.5)
    ref = precision_recall_fscore_support(y, (p >= 0.5).astype(int), average=None, zero_division=0)
    for a, b in zip((ours["precision"], ours["recall"], ours["f1"], ours["support"]), ref):
        np.testing.assert_allclose(a, b)
