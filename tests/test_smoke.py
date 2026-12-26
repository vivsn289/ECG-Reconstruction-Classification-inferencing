# tests/test_smoke.py
#
# Fast smoke tests: does each stage of the pipeline run and return the
# shapes downstream code expects? These are NOT accuracy tests.
#
# Run from the repo root:  python -m pytest

import numpy as np
import torch

from configs.config_1d import LABEL_ENCODER, NUM_CLASSES, STRIDE, WINDOW_SIZE
from tests.conftest import CHECKPOINT_PATH, requires_ptbxl


def test_model_forward_random_input(model):
    x = torch.randn(2, 12, 1000)
    with torch.no_grad():
        logits = model(x)
        logits_attn, attentions = model(x, return_attention=True)
    assert logits.shape == (2, NUM_CLASSES)
    assert torch.isfinite(logits).all()
    assert torch.allclose(logits, logits_attn)          # eval mode → deterministic
    assert len(attentions) == 2                          # TRANSFORMER_DEPTH
    assert attentions[0].shape[:2] == (2, 4)             # (N, heads, T', T')


def test_checkpoint_loads_into_current_architecture():
    import os
    import pytest
    from src_ecg_1d.models.ecg_model import ECGClassifier1D
    if not os.path.exists(CHECKPOINT_PATH):
        pytest.skip("no checkpoints/best_model.pt")
    sd = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    ECGClassifier1D(num_classes=NUM_CLASSES).load_state_dict(sd, strict=True)


@requires_ptbxl
def test_dataset_loads_three_fold1_records(loader, fold1_records):
    from src_ecg_1d.data.dataset_1d import ECGWindowDataset

    assert all(r["strat_fold"] == 1 for r in fold1_records)
    ds = ECGWindowDataset(
        records=fold1_records, loader=loader,
        window_size=WINDOW_SIZE, stride=STRIDE,
        transform=None, label_encoder=LABEL_ENCODER,
    )
    # PTB-XL records are 10 s @ 100 Hz = 1000 samples -> exactly 1 window each
    assert len(ds) == 3
    for i, rec in enumerate(fold1_records):
        x, y = ds[i]
        assert x.shape == (12, WINDOW_SIZE) and x.dtype == torch.float32
        assert torch.isfinite(x).all()
        assert y.shape == (NUM_CLASSES,)
        expected = {LABEL_ENCODER[c] for c in rec["labels"]}
        assert set(torch.nonzero(y).flatten().tolist()) == expected


@requires_ptbxl
def test_delta_ig_one_record_steps8(record_delta_ig):
    ecg, delta_ig, attention, meta = record_delta_ig
    T = ecg.shape[1]
    assert delta_ig.shape == (12, T)
    assert np.isfinite(delta_ig).all()
    assert np.abs(delta_ig).sum() > 0                    # not all-zero
    assert attention.shape == (T,)
    assert len(meta) >= 1
    for m in meta:
        assert m["pred_class"] != m["runner_up_class"]


@requires_ptbxl
def test_evidence_extraction_returns_items(record_delta_ig):
    from src_ecg_1d.contrastive.evidence import EvidenceItem, extract_evidence

    _, delta_ig, attention, _ = record_delta_ig
    items = extract_evidence(delta_ig, attention_upsampled=attention)
    assert len(items) >= 1
    assert all(isinstance(e, EvidenceItem) for e in items)
    mags = [e.magnitude for e in items]
    assert mags == sorted(mags, reverse=True)
    T = delta_ig.shape[1]
    for e in items:
        assert 0 <= e.start_timestep < e.end_timestep <= T
        assert e.polarity in ("positive", "negative")
