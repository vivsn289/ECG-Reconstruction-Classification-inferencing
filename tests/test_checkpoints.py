# tests/test_checkpoints.py
#
# The legacy checkpoints/best_model.pt has seen folds 9/10. These tests make
# sure (1) loading it is loud, (2) nothing can overwrite it, (3) a renamed
# copy is still recognised, and (4) new-format checkpoints round-trip.

import os
import shutil

import pytest
import torch

from configs.config_1d import LEGACY_CHECKPOINT_PATH, NUM_CLASSES
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.utils.checkpoints import (
    ContaminatedCheckpointWarning,
    is_contaminated_checkpoint,
    load_model_checkpoint,
    save_model_checkpoint,
)

needs_legacy = pytest.mark.skipif(
    not os.path.exists(LEGACY_CHECKPOINT_PATH),
    reason="legacy checkpoint not in this branch; see tag legacy-snapshot-2026-12",
)


@needs_legacy
def test_loading_legacy_checkpoint_warns(capsys):
    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    with pytest.warns(ContaminatedCheckpointWarning):
        meta = load_model_checkpoint(model, LEGACY_CHECKPOINT_PATH)
    assert meta["contaminated"] is True
    assert "CONTAMINATED CHECKPOINT" in capsys.readouterr().err


@needs_legacy
def test_renamed_copy_is_detected_by_hash(tmp_path):
    copy = tmp_path / "innocent_name.pt"
    shutil.copy(LEGACY_CHECKPOINT_PATH, copy)
    assert is_contaminated_checkpoint(str(copy))
    with pytest.warns(ContaminatedCheckpointWarning):
        load_model_checkpoint(ECGClassifier1D(num_classes=NUM_CLASSES), str(copy))
    # ...and cannot be overwritten either
    with pytest.raises(RuntimeError):
        save_model_checkpoint(str(copy), {}, {})


def test_save_refuses_legacy_path():
    before = os.path.getmtime(LEGACY_CHECKPOINT_PATH) if os.path.exists(LEGACY_CHECKPOINT_PATH) else None
    with pytest.raises(RuntimeError):
        save_model_checkpoint(LEGACY_CHECKPOINT_PATH, {}, {"run_name": "x"})
    after = os.path.getmtime(LEGACY_CHECKPOINT_PATH) if os.path.exists(LEGACY_CHECKPOINT_PATH) else None
    assert before == after


def test_new_checkpoint_roundtrip_with_meta(tmp_path, recwarn):
    torch.manual_seed(0)
    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    path = str(tmp_path / "run" / "best.pt")
    save_model_checkpoint(path, model.state_dict(), {"run_name": "t", "epoch": 3})
    model2 = ECGClassifier1D(num_classes=NUM_CLASSES)
    meta = load_model_checkpoint(model2, path)
    assert meta["run_name"] == "t" and meta["epoch"] == 3 and meta["contaminated"] is False
    assert not [w for w in recwarn if issubclass(w.category, ContaminatedCheckpointWarning)]
    for a, b in zip(model.state_dict().values(), model2.state_dict().values()):
        assert torch.equal(a, b)


# ----------------------------------------------------------------------
# Metric-reporting scripts must REFUSE the legacy checkpoint (not just warn)
# unless --allow-legacy is passed.
# ----------------------------------------------------------------------

from src_ecg_1d.utils.checkpoints import ContaminatedCheckpointError  # noqa: E402
from tests.conftest import requires_ptbxl  # noqa: E402


@needs_legacy
def test_refuse_contaminated_raises_for_legacy_and_renamed_copy(tmp_path):
    copy = tmp_path / "renamed.pt"
    shutil.copy(LEGACY_CHECKPOINT_PATH, copy)
    for path in (LEGACY_CHECKPOINT_PATH, str(copy)):
        with pytest.raises(ContaminatedCheckpointError):
            load_model_checkpoint(ECGClassifier1D(num_classes=NUM_CLASSES), path, refuse_contaminated=True)


def test_refuse_contaminated_accepts_clean_checkpoint(tmp_path):
    path = str(tmp_path / "clean.pt")
    save_model_checkpoint(path, ECGClassifier1D(num_classes=NUM_CLASSES).state_dict(), {"run_name": "clean"})
    meta = load_model_checkpoint(ECGClassifier1D(num_classes=NUM_CLASSES), path, refuse_contaminated=True)
    assert meta["contaminated"] is False


@needs_legacy
def test_evaluate_classifier_refuses_legacy_without_flag(tmp_path):
    from scripts.evaluate_classifier import main
    copy = tmp_path / "renamed.pt"
    shutil.copy(LEGACY_CHECKPOINT_PATH, copy)
    for path in (LEGACY_CHECKPOINT_PATH, str(copy)):
        with pytest.raises(ContaminatedCheckpointError):
            main(["--checkpoint", path, "--out-dir", str(tmp_path)])
    assert not list(tmp_path.glob("*.npz"))        # nothing written


@needs_legacy
def test_confusion_matrix_script_refuses_legacy_without_flag():
    from scripts.generate_confusion_matrix import main
    with pytest.raises(ContaminatedCheckpointError):
        main(["--checkpoint", LEGACY_CHECKPOINT_PATH])


@needs_legacy
@requires_ptbxl
def test_evaluate_classifier_allow_legacy_marks_outputs(tmp_path):
    from scripts.evaluate_classifier import main
    with pytest.warns(ContaminatedCheckpointWarning):
        report = main(["--checkpoint", LEGACY_CHECKPOINT_PATH, "--allow-legacy",
                       "--max-records", "40", "--out-dir", str(tmp_path), "--allow-dirty"])
    assert report["contaminated_checkpoint"] is True
    assert report["run_name"].startswith("LEGACY_CONTAMINATED_")


def test_git_info_ignores_results_but_not_code(monkeypatch):
    import subprocess
    from src_ecg_1d.utils import run_logging

    def fake_run(args, **kw):
        out = {"status": " M results_term/eval/x_metrics.json\n M checkpoints/term/r/calibration.json",
               "rev-parse": "abc"}[args[1]]
        return subprocess.CompletedProcess(args, 0, stdout=out)
    monkeypatch.setattr(subprocess, "run", fake_run)
    info = run_logging.git_info()
    assert info["dirty"] is True and info["dirty_paths"] == ["checkpoints/term/r/calibration.json"]
    assert info["uncommitted_results"] == ["results_term/eval/x_metrics.json"]

    def fake_run2(args, **kw):
        return subprocess.CompletedProcess(args, 0, stdout={"status": " M results_term/a.json", "rev-parse": "abc"}[args[1]])
    monkeypatch.setattr(subprocess, "run", fake_run2)
    assert run_logging.git_info()["dirty"] is False
    assert run_logging.require_clean_tree(False, "t")["commit"] == "abc"
