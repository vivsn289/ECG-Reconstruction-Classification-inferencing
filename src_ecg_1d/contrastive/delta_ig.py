# src_ecg_1d/contrastive/delta_ig.py
#
# Contrastive Integrated Gradients (ΔIG) for ECG explainability.
#
# ΔIG = IG(predicted_class) − IG(runner_up_class)
#
# Positive ΔIG at a (lead, timestep) means that region pushed the model
# toward the predicted class over the runner-up.
# Negative ΔIG means that region would have supported the runner-up instead.
#
# Predicted and runner-up are the two highest CALIBRATED record-level
# probabilities (training.calibration.record_prediction, using the
# calibration.json fitted on fold 9 for this checkpoint). Raw sigmoid outputs
# are inflated by pos_weight differently per class, so ranking classes on
# them would pick a different pair for ~20% of fold-9 records. The same pair
# is used for every window of a record. IG itself still explains raw logits.

import numpy as np
import torch

from configs.config_1d import (
    IG_STEPS,
    WINDOW_SIZE,
    STRIDE,
)
from src_ecg_1d.explainability.integrated_gradients import integrated_gradients
from src_ecg_1d.explainability.attention_utils import aggregate_attention
from src_ecg_1d.explainability.visualization import upsample_attention
from src_ecg_1d.data.windowing import sliding_window
from src_ecg_1d.training.calibration import Calibration, record_prediction


def compute_contrastive_ig(
    model,
    x: torch.Tensor,
    pred_class: int,
    runner_up_class: int,
    baseline: torch.Tensor = None,
    steps: int = IG_STEPS,
) -> torch.Tensor:
    """ΔIG = IG(pred_class) - IG(runner_up_class) for a single ECG window.

    The two target classes are chosen by the caller (normally from
    calibrated record-level probabilities, see compute_record_contrastive_ig),
    so all windows of a record contrast the same pair.

    Args:
        model: ECGClassifier1D in eval mode, on the target device.
        x: input tensor of shape (1, 12, 1000), on the same device as model.
        pred_class, runner_up_class: class indices to contrast.
        baseline: baseline tensor of the same shape as x.
            If None, uses per-channel mean of x broadcast across time.
        steps: number of Riemann approximation steps for IG.

    Returns:
        delta_ig: tensor of shape (12, 1000).
            Positive values support pred_class; negative support runner_up_class.
    """
    if pred_class == runner_up_class:
        raise ValueError("pred_class and runner_up_class must differ")
    model.eval()

    if baseline is None:
        channel_means = x.mean(dim=-1, keepdim=True)  # (1, 12, 1)
        baseline = channel_means.expand_as(x)

    ig_pred = integrated_gradients(model, x, pred_class, baseline, steps)          # (12, 1000)
    ig_runner = integrated_gradients(model, x, runner_up_class, baseline, steps)   # (12, 1000)
    return ig_pred - ig_runner


def compute_record_contrastive_ig(
    model,
    ecg: np.ndarray,
    device: torch.device,
    calibration: Calibration,
    include_attention: bool = True,
    steps: int = IG_STEPS,
    contrast_class=None,
) -> tuple:
    """Compute contrastive IG over all sliding windows of a full ECG recording.

    1. Logits for every window; record prediction from CALIBRATED probabilities
       (mean of calibrated window probabilities; predicted / runner-up = top 2;
       positive_labels = classes at or above their fold-9 thresholds).
    2. ΔIG for that one (predicted, runner-up) pair in every window, stitched
       into a full-length per-lead map with overlap averaging.

    Args:
        model: ECGClassifier1D in eval mode.
        ecg: numpy array of shape (12, total_length) — the full ECG signal.
        device: torch device on which to run inference.
        calibration: Calibration for this checkpoint
            (training.calibration.load_calibration_for_checkpoint). Pass
            Calibration.identity() only for tests on untrained models.
        include_attention: if True, also compute and return a full-length
            attention importance array for use in evidence cross-checking.
        steps: number of IG interpolation steps per window (default IG_STEPS).
        contrast_class: class index to contrast against instead of the
            runner-up, or a callable record -> class index (e.g. the
            runner-up / confusable rule of contrastive.evidence.choose_contrast).
            None = runner-up. The class used is returned as
            record["contrast_class"].

    Returns:
        delta_ig_full: float32 numpy array of shape (12, total_length).
        attention_full: float32 numpy array of shape (total_length,), or None.
        record: dict from training.calibration.record_prediction — "probs"
            (calibrated), "raw_probs", "pred_class", "runner_up_class",
            "pred_class_name", "runner_up_class_name", "positive_labels",
            "calibration_method" — plus "windows": per-window dicts with
            "window_index", "start", "end", "logits", "probs" (calibrated).
    """
    _, total_length = ecg.shape
    windows = sliding_window(ecg, WINDOW_SIZE, STRIDE)
    xs = [torch.tensor(w, dtype=torch.float32).unsqueeze(0).to(device) for w in windows]

    model.eval()
    with torch.no_grad():
        window_logits = np.stack([model(x)[0].float().cpu().numpy() for x in xs])   # (W, C)
    record = record_prediction(window_logits, calibration)
    pred_class = record["pred_class"]
    if contrast_class is None:
        contrast_class = record["runner_up_class"]
    elif callable(contrast_class):
        contrast_class = contrast_class(record)
    contrast_class = int(contrast_class)
    record["contrast_class"] = contrast_class

    delta_ig_accum = np.zeros((12, total_length), dtype=np.float64)
    overlap_count = np.zeros(total_length, dtype=np.float64)
    attn_accum = np.zeros(total_length, dtype=np.float64) if include_attention else None
    attn_overlap = np.zeros(total_length, dtype=np.float64) if include_attention else None

    window_info = []
    for i, x in enumerate(xs):
        start = i * STRIDE
        end = start + WINDOW_SIZE

        # Per-channel mean baseline: shape (1, 12, 1) → expanded to (1, 12, 1000)
        baseline = x.mean(dim=-1, keepdim=True).expand_as(x)
        delta_ig_window = compute_contrastive_ig(model, x, pred_class, contrast_class, baseline, steps=steps)

        delta_ig_accum[:, start:end] += delta_ig_window.cpu().numpy()
        overlap_count[start:end] += 1.0

        window_info.append({
            "window_index": i, "start": start, "end": end,
            "logits": window_logits[i],
            "probs": calibration.probs(window_logits[i]),
        })

        if include_attention:
            with torch.no_grad():
                _, attentions = model(x, return_attention=True)
            importance = aggregate_attention(attentions)         # (1, T=63)
            attn_1d = importance[0].cpu().numpy()               # (T=63,)
            attn_up = upsample_attention(attn_1d, WINDOW_SIZE)  # (1000,)
            attn_accum[start:end] += attn_up
            attn_overlap[start:end] += 1.0

    overlap_count[overlap_count == 0] = 1.0
    delta_ig_full = (delta_ig_accum / overlap_count[np.newaxis, :]).astype(np.float32)

    attention_full = None
    if include_attention:
        attn_overlap[attn_overlap == 0] = 1.0
        attention_full = (attn_accum / attn_overlap).astype(np.float32)

    record["windows"] = window_info
    return delta_ig_full, attention_full, record
