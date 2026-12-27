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
    report = main(["--checkpoint", ckpt, "--max-records", "60", "--out-dir", str(out), "--allow-dirty"])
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



def _clean_ckpt(tmp_path):
    torch.manual_seed(0)
    ckpt = str(tmp_path / "ck" / "best.pt")
    save_model_checkpoint(ckpt, ECGClassifier1D(num_classes=NUM_CLASSES).state_dict(), {"run_name": "unit"})
    return ckpt


def test_fold10_requires_calibration_and_refuses_allow_dirty(tmp_path):
    import pytest
    from scripts.evaluate_classifier import main
    ckpt = _clean_ckpt(tmp_path)
    with pytest.raises(SystemExit, match="calibration"):
        main(["--checkpoint", ckpt, "--fold", "10", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="allow-dirty"):
        main(["--checkpoint", ckpt, "--fold", "10", "--allow-dirty", "--out-dir", str(tmp_path)])


def test_calibration_for_other_weights_is_refused(tmp_path):
    import pytest
    from scripts.evaluate_classifier import main
    from src_ecg_1d.training.calibration import Calibration
    ckpt = _clean_ckpt(tmp_path)
    cal = str(tmp_path / "calibration.json")
    Calibration("temperature", {"T": 2.0}, np.full(NUM_CLASSES, 0.3),
                meta={"checkpoint_sha256": "0" * 64, "fit_fold": 9}).save(cal)
    with pytest.raises(ValueError, match="refit"):
        main(["--checkpoint", ckpt, "--calibration", cal, "--allow-dirty", "--out-dir", str(tmp_path)])


@requires_ptbxl
def test_evaluate_with_calibration_and_bootstrap(tmp_path):
    from scripts.evaluate_classifier import main
    from src_ecg_1d.training.calibration import Calibration
    from src_ecg_1d.utils.checkpoints import file_sha256
    ckpt = _clean_ckpt(tmp_path)
    cal = str(tmp_path / "calibration.json")
    Calibration("platt", {"a": [1.0] * 5, "b": [-1.0] * 5}, np.full(NUM_CLASSES, 0.3),
                meta={"checkpoint_sha256": file_sha256(ckpt), "fit_fold": 9}).save(cal)
    out = tmp_path / "eval"
    r = main(["--checkpoint", ckpt, "--calibration", cal, "--bootstrap", "20", "--max-records", "80",
              "--allow-dirty", "--out-dir", str(out)])
    d = np.load(out / "unit_fold9.npz")
    np.testing.assert_allclose(d["calibrated_probs"], 1 / (1 + np.exp(-(d["logits"] - 1.0))), rtol=1e-6)
    # a monotonic per-class map leaves AUROC unchanged
    for c in r["metrics"]["per_class"]:
        a0, a1 = r["metrics"]["per_class"][c]["auroc"], r["metrics_calibrated_tuned"]["per_class"][c]["auroc"]
        assert (a0 is None and a1 is None) or abs(a0 - a1) < 1e-12
    assert r["metrics_calibrated_tuned"]["per_class"]["NORM"]["threshold"] == 0.3
    b = r["bootstrap"]["auroc"]["macro"]
    assert b["lo"] <= b["hi"]
    assert {"ece_uniform", "ece_adaptive", "brier", "nll"} <= set(r["calibration_calibrated"])


def test_fold10_refuses_pair_not_in_freeze(tmp_path, monkeypatch):
    import json as _json
    import pytest
    import scripts.evaluate_classifier as ev
    from src_ecg_1d.training.calibration import Calibration
    from src_ecg_1d.utils.checkpoints import file_sha256
    ckpt = _clean_ckpt(tmp_path)
    cal = str(tmp_path / "calibration.json")
    Calibration("temperature", {"T": 2.0}, np.full(NUM_CLASSES, 0.3),
                meta={"checkpoint_sha256": file_sha256(ckpt), "fit_fold": 9}).save(cal)
    # no freeze file at all
    monkeypatch.setattr(ev, "FROZEN_JSON", str(tmp_path / "frozen" / "frozen.json"))
    with pytest.raises(SystemExit, match="freeze"):
        ev.check_frozen(ckpt, cal)
    # a freeze file that is not committed (tmp_path is outside the repo)
    (tmp_path / "frozen").mkdir()
    (tmp_path / "frozen" / "frozen.json").write_text(_json.dumps({"runs": []}))
    with pytest.raises(SystemExit, match="committed"):
        ev.check_frozen(ckpt, cal)
