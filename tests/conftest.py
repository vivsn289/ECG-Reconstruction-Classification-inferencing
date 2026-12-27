# tests/conftest.py
#
# Shared fixtures for the smoke tests. Everything runs on CPU so results do
# not depend on whether a GPU is present, and so the suite stays fast.

import os
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
# config paths (DATA_ROOT, CHECKPOINT_DIR) are relative to the repo root
os.chdir(REPO_ROOT)

from configs.config_1d import DATA_ROOT, MODEL_CHECKPOINT, NUM_CLASSES, SAMPLING_RATE  # noqa: E402
from src_ecg_1d.models.ecg_model import ECGClassifier1D  # noqa: E402
from src_ecg_1d.utils.checkpoints import load_model_checkpoint  # noqa: E402

# Legacy file: only used to check it still fits the architecture and is guarded.
CHECKPOINT_PATH = os.path.join("checkpoints", "best_model.pt")
HAVE_PTBXL = os.path.exists(os.path.join(DATA_ROOT, "ptbxl_database.csv"))

requires_ptbxl = pytest.mark.skipif(
    not HAVE_PTBXL, reason=f"PTB-XL not found at {DATA_ROOT}"
)


@pytest.fixture(scope="session")
def device():
    return torch.device("cpu")


@pytest.fixture(scope="session")
def model(device):
    """Classifier in eval mode. Loads the default MODEL_CHECKPOINT
    (checkpoints/term/bce_full_seed42/best.pt) if present, otherwise a
    seeded random init: the smoke tests check shapes and plumbing, not
    accuracy."""
    torch.manual_seed(0)
    m = ECGClassifier1D(num_classes=NUM_CLASSES)
    if os.path.exists(MODEL_CHECKPOINT):
        load_model_checkpoint(m, MODEL_CHECKPOINT, device)
    return m.to(device).eval()


@pytest.fixture(scope="session")
def loader():
    if not HAVE_PTBXL:
        pytest.skip(f"PTB-XL not found at {DATA_ROOT}")
    from src_ecg_1d.data.loaders import PTBXLECGLoader
    return PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)


@pytest.fixture(scope="session")
def fold1_records(loader):
    """First 3 records from strat_fold 1 (training fold), in CSV order."""
    recs = [r for r in loader.get_records() if r["strat_fold"] == 1][:3]
    assert len(recs) == 3
    return recs


@pytest.fixture(scope="session")
def calibration():
    """The fold-9 calibration of MODEL_CHECKPOINT if both exist, else the
    identity (uncalibrated sigmoid, threshold 0.5) for a random-init model."""
    from src_ecg_1d.training.calibration import Calibration, calibration_path_for, load_calibration_for_checkpoint
    if os.path.exists(MODEL_CHECKPOINT) and os.path.exists(calibration_path_for(MODEL_CHECKPOINT)):
        return load_calibration_for_checkpoint(MODEL_CHECKPOINT)
    return Calibration.identity()


@pytest.fixture(scope="session")
def record_delta_ig(model, calibration, loader, fold1_records, device):
    """ΔIG for one real fold-1 record with steps=8, computed once and shared."""
    from src_ecg_1d.contrastive.delta_ig import compute_record_contrastive_ig
    ecg = loader.load_ecg(fold1_records[0]["record_path"])
    delta_ig, attention, meta = compute_record_contrastive_ig(
        model, ecg, device, calibration, include_attention=True, steps=8
    )
    return ecg, delta_ig, attention, meta
