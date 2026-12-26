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

needs_legacy = pytest.mark.skipif(not os.path.exists(LEGACY_CHECKPOINT_PATH), reason="no legacy checkpoint")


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
