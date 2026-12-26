# tests/test_evaluate_classifier.py
#
# scripts/evaluate_classifier.py on a random-init (clean) checkpoint and a
# few fold-9 records: output files, shapes, and window -> record aggregation.

import json

import numpy as np
import torch

from configs.config_1d import NUM_CLASSES
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.utils.checkpoints import save_model_checkpoint
from tests.conftest import requires_ptbxl


def test_fold_defaults_to_9():
    from scripts.evaluate_classifier import parse_args
    assert parse_args([]).fold == 9
    assert parse_args(["--fold", "10"]).fold == 10


def test_aggregate_by_record_is_mean_over_windows():
    from scripts.evaluate_classifier import aggregate_by_record
    w = np.array([[0.2, 0.4], [0.6, 0.8], [0.5, 0.1]])
    mean, counts = aggregate_by_record(w, np.array([0, 0, 1]), 2)
    np.testing.assert_allclose(mean, [[0.4, 0.6], [0.5, 0.1]])
    np.testing.assert_array_equal(counts, [2, 1])


@requires_ptbxl
def test_evaluate_writes_npz_and_json(tmp_path):
    from scripts.evaluate_classifier import main
    torch.manual_seed(0)
    ckpt = str(tmp_path / "ck" / "best.pt")
    save_model_checkpoint(ckpt, ECGClassifier1D(num_classes=NUM_CLASSES).state_dict(), {"run_name": "unit"})
    out = tmp_path / "eval"
    report = main(["--checkpoint", ckpt, "--max-records", "60", "--out-dir", str(out)])
    assert report["fold"] == 9 and report["run_name"] == "unit" and not report["contaminated_checkpoint"]

    d = np.load(out / "unit_fold9.npz")
    n = len(d["ecg_ids"])
    assert n == 60
    assert d["labels"].shape == d["probs"].shape == d["logits"].shape == (n, NUM_CLASSES)
    # PTB-XL: 10 s at 100 Hz = exactly one 1000-sample window per record
    assert (d["windows_per_record"] == 1).all()
    np.testing.assert_allclose(d["probs"], 1 / (1 + np.exp(-d["logits"])), rtol=1e-6)
    np.testing.assert_allclose(d["window_probs"][d["window_record_index"] == 0].mean(0), d["probs"][0])

    j = json.loads((out / "unit_fold9_metrics.json").read_text())
    assert j["aggregation"]["windows_per_record_histogram"] == {"1": 60}
    assert j["provenance"]["git"]["commit"]
    assert set(j["metrics"]["per_class"]) == {"NORM", "MI", "STTC", "CD", "HYP"}

