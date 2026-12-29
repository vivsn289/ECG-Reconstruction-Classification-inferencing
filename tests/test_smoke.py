# tests/test_smoke.py
#
# Fast smoke tests: does each stage of the pipeline run and return the
# shapes downstream code expects? These are NOT accuracy tests.
#
# Run from the repo root:  python -m pytest

import numpy as np
import pytest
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
        pytest.skip("legacy checkpoint not in this branch; see tag legacy-snapshot-2026-12")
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
    assert meta["pred_class"] != meta["runner_up_class"]
    assert len(meta["windows"]) >= 1
    # predicted / runner-up are the top two CALIBRATED record probabilities
    order = np.argsort(-meta["probs"], kind="mergesort")
    assert (meta["pred_class"], meta["runner_up_class"]) == (order[0], order[1])
    np.testing.assert_allclose(meta["probs"], np.mean([w["probs"] for w in meta["windows"]], axis=0))


@requires_ptbxl
def test_evidence_extraction_returns_items(record_delta_ig):
    from src_ecg_1d.contrastive.evidence import EvidenceItem, extract_evidence

    _, delta_ig, attention, _ = record_delta_ig
    with pytest.warns(DeprecationWarning):                 # old percentile extraction: comparison only
        items = extract_evidence(delta_ig, attention_upsampled=attention)
    assert len(items) >= 1
    assert all(isinstance(e, EvidenceItem) for e in items)
    mags = [e.magnitude for e in items]
    assert mags == sorted(mags, reverse=True)
    T = delta_ig.shape[1]
    for e in items:
        assert 0 <= e.start_timestep < e.end_timestep <= T
        assert e.polarity in ("positive", "negative")


def test_prompt_block1_shows_calibrated_probs_thresholds_and_contrast():
    from tests.test_rag_evidence import make_evidence
    from src_ecg_1d.generation.prompt_builder import PromptBuilder
    pb = PromptBuilder.__new__(PromptBuilder)          # skip reading the system prompt file
    ev = make_evidence()
    reg = {}
    thr = {"NORM": 0.5, "MI": 0.4, "STTC": 0.45, "CD": 0.3, "HYP": 0.2}
    text = pb._block1(ev, thr, reg)
    assert "calibrated" in text.lower() and "P1" in reg
    assert "Myocardial Infarction (MI): 0.80 (threshold 0.40) -> called POSITIVE" in text
    assert "evidence for MI over NORM" in text
