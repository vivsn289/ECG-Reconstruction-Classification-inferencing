# src_ecg_1d/evaluation/faithfulness.py
#
# Faithfulness tests for attribution maps at lead x segment-cell granularity.
# The protocol (every choice, fixed before the fold-10 run) is
# results_term/faithfulness/PROTOCOL.md; scripts/run_faithfulness.py drives
# it and src_ecg_1d/evaluation/faithfulness_report.py turns the raw outputs
# into tables and figures.
#
# Cells
# -----
# A cell is (lead, segment type). Segment types are the 6 labels of
# segments/delineation.py (TP/baseline, P, PR, QRS, ST, T) plus a 7th type
# "unknown" for samples no delineated beat accounts for (cell_mask). The 12
# leads share one set of boundaries (lead-II delineation), so a cell is a
# lead's samples under one label: up to 12 x 7 = 84 cells per record, fewer
# if a label is absent.
#
# Attribution methods (all summed into cells the same way)
# --------------------------------------------------------
#   dig        ΔIG = IG(pred) − IG(runner-up), channel-mean baseline
#   dig_pos    ΔIG, but cells ranked by their POSITIVE part only (secondary)
#   ig_pred    IG(pred), channel-mean baseline
#   gxi        Gradient x Input for the predicted logit
#   amp        |x − channel-mean baseline|; no model involved (control)
#   rand0..4   random cell order (5 seeds)
#   dig_conf   IG(pred) − IG(confusable class) (secondary, see CONFUSABLE)
#
# Why the amplitude control: IG_i = (x_i − b_i) * mean gradient_i, so any
# region far from the baseline (the QRS, a large T wave) collects attribution
# mechanically, whatever the gradient says. |x − b| keeps that factor and
# drops the model entirely. A method is informative only to the extent that
# it beats |x − b|.

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

from src_ecg_1d.explainability.integrated_gradients import _full_precision_fp32
from src_ecg_1d.segments.delineation import FIDUCIALS, L_TP, SEGMENT_NAMES

CELL_TYPES = list(SEGMENT_NAMES) + ["unknown"]
L_UNKNOWN = len(SEGMENT_NAMES)              # 6
N_TYPES = len(CELL_TYPES)                   # 7
RR_GAP_FACTOR = 2.0                         # TP gap with RR > 2 x median RR: probably a missed beat -> unknown
BLUR_SIGMA = 10                             # samples (100 ms at 100 Hz) for the blurred baseline/replacement
SNR_DB = (30.0, 20.0, 10.0)
N_RANDOM = 5

# Most clinically confusable class per predicted class, fixed from the fold-9
# confusion matrix (scripts/faithfulness_fold9_stats.py, results_term/
# faithfulness/fold9_runner_up.md): among fold-9 records whose top-1
# calibrated prediction is c but whose true labels do not include c, the most
# frequent true class.
CONFUSABLE = {"NORM": "MI", "MI": "NORM", "STTC": "MI", "CD": "NORM", "HYP": "STTC"}

# Re-initialisation cascade for the model-randomization check (Adebayo et al.
# 2018): from the output back to the input, cumulative.
CASCADE = ["classifier", "transformer.layers.1", "transformer.layers.0",
           "backbone.stage4", "backbone.stage3", "backbone.stage2", "backbone.stage1"]


# ----------------------------------------------------------------------
# Cells
# ----------------------------------------------------------------------

def _beat_starts(boundaries: np.ndarray) -> list:
    """First labelled sample of each beat, as in delineation.build_mask (rule F6)."""
    i = {k: m for m, k in enumerate(FIDUCIALS)}
    out = []
    for b in boundaries:
        if not (np.isnan(b[i["p_on"]]) or np.isnan(b[i["p_off"]])):
            out.append(b[i["p_on"]])
        elif not np.isnan(b[i["p_off"]]):
            out.append(b[i["p_off"]])
        else:
            out.append(b[i["qrs_on"]])
    return out


def cell_mask(mask: np.ndarray, boundaries: np.ndarray, rr_gap_factor: float = RR_GAP_FACTOR) -> np.ndarray:
    """Delineation mask (labels 0..5) -> cell-type mask (labels 0..6).

    A TP/baseline sample stays TP only if it lies between one beat's T offset
    and the next beat's first labelled sample, with that RR interval at most
    rr_gap_factor x the record's median RR. Every other label-0 sample is
    "unknown" (6): before the first delineated beat, after the last beat's T
    offset (the next beat is outside the record, so the interval may hold its
    P wave), and inside long gaps where a beat was probably missed.
    """
    mask = np.asarray(mask).astype(np.int8).copy()
    T = len(mask)
    b = np.asarray(boundaries)
    if len(b) == 0:
        return np.full(T, L_UNKNOWN, np.int8)
    i = {k: m for m, k in enumerate(FIDUCIALS)}
    starts = _beat_starts(b)
    r = b[:, i["r"]]
    rr = np.diff(r)
    med = np.median(rr) if len(rr) else np.inf
    known = np.zeros(T, bool)
    for j in range(len(b) - 1):
        if rr[j] > rr_gap_factor * med:
            continue
        lo, hi = int(max(b[j, i["t_off"]], 0)), int(min(starts[j + 1], T))
        if hi > lo:
            known[lo:hi] = True
    mask[(mask == L_TP) & ~known] = L_UNKNOWN
    return mask


def cell_sums(attr, cmask: np.ndarray) -> np.ndarray:
    """(..., n_leads, T) attribution -> (..., n_leads, 7) sums per cell."""
    onehot = np.eye(N_TYPES)[np.asarray(cmask)]          # (T, 7)
    return np.asarray(attr, dtype=np.float64) @ onehot


def type_sizes(cmask: np.ndarray) -> np.ndarray:
    return np.bincount(np.asarray(cmask), minlength=N_TYPES)


def cell_shares(attr_abs_cells: np.ndarray) -> np.ndarray:
    tot = attr_abs_cells.sum(axis=(-2, -1), keepdims=True)
    return np.divide(attr_abs_cells, tot, out=np.zeros_like(attr_abs_cells), where=tot > 0)


# ----------------------------------------------------------------------
# Baselines / replacements / noise
# ----------------------------------------------------------------------

def channel_mean(x: np.ndarray) -> np.ndarray:
    """(12, T) -> per-lead mean broadcast over time (the default IG baseline)."""
    return np.broadcast_to(x.mean(axis=-1, keepdims=True), x.shape).copy()


def blurred(x: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    """Gaussian blur along time, per lead (sigma in samples), edges by reflection."""
    return gaussian_filter1d(np.asarray(x, dtype=np.float64), sigma=sigma, axis=-1, mode="reflect").astype(x.dtype)


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """White Gaussian noise per lead at the given SNR (signal power = lead variance)."""
    p = x.var(axis=-1, keepdims=True)
    std = np.sqrt(p / 10 ** (snr_db / 10.0))
    return (x + rng.standard_normal(x.shape) * std).astype(x.dtype)


# ----------------------------------------------------------------------
# Ranking and curves
# ----------------------------------------------------------------------

def cell_order(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Flat indices of valid cells, highest score first (stable for ties)."""
    flat = np.flatnonzero(valid.ravel())
    s = scores.ravel()[flat]
    return flat[np.argsort(-s, kind="mergesort")]


def random_order(valid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    flat = np.flatnonzero(valid.ravel())
    return rng.permutation(flat)


def curve_inputs(x: torch.Tensor, repl: torch.Tensor, cell_masks: torch.Tensor, order: np.ndarray, mode: str):
    """Inputs along a deletion or insertion path.

    x, repl: (C, T). cell_masks: (n_cells_flat, C, T) bool, indexed by flat
    cell id. Returns (K + 1, C, T): step 0 is x (deletion) or repl
    (insertion); step k has the first k cells of `order` replaced by repl
    (deletion) or restored to x (insertion).
    """
    cm = torch.cumsum(cell_masks[torch.as_tensor(order, device=x.device)].to(torch.int16), 0) > 0
    cm = torch.cat([torch.zeros_like(cm[:1]), cm], 0)
    if mode == "deletion":
        return torch.where(cm, repl, x)
    if mode == "insertion":
        return torch.where(cm, x, repl)
    raise ValueError(mode)


def curve_auc(xfrac: np.ndarray, y: np.ndarray) -> float:
    """Trapezoid area of y over xfrac in [0, 1] (xfrac starts at 0, ends at 1)."""
    return float(np.trapezoid(y, xfrac))


@torch.no_grad()
def forward_logits(model, inputs: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    out = []
    with _full_precision_fp32():
        for chunk in inputs.split(batch_size):
            out.append(model(chunk))
    return torch.cat(out)


# ----------------------------------------------------------------------
# Model randomization
# ----------------------------------------------------------------------

def _reset(module: torch.nn.Module):
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()          # Linear, Conv1d, LayerNorm; BatchNorm also resets running stats


def randomized_models(model: torch.nn.Module, seed: int = 0):
    """Yield (stage_name, model) with CASCADE[:k] re-initialised, k = 1..7, cumulative.

    Each layer is re-initialised with PyTorch's default initialiser
    (reset_parameters) under a fixed seed per stage. BatchNorm running stats
    are reset to mean 0 / var 1 as part of that.
    """
    m = copy.deepcopy(model).eval()
    for k, name in enumerate(CASCADE):
        torch.manual_seed(seed * 1000 + k)
        _reset(m.get_submodule(name))
        yield name, m


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation over the flattened valid cells; NaN if constant."""
    a, b = np.ravel(a), np.ravel(b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def stratified_bootstrap(values: np.ndarray, strata: np.ndarray, stat=np.mean, n_boot: int = 2000,
                         seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CI of stat(values), resampling records within each stratum.

    values: (n,) or (n, k) per-record values (NaN rows dropped first).
    Stratified because the subsets are drawn with a fixed quota per predicted
    class; resampling within class keeps that design.
    """
    values = np.asarray(values, dtype=np.float64)
    keep = ~np.isnan(values).reshape(len(values), -1).any(1)
    values, strata = values[keep], np.asarray(strata)[keep]
    if len(values) == 0:
        return {"n": 0, "point": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    point = stat(values)
    boots = np.empty((n_boot,) + np.shape(point))
    for t in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        boots[t] = stat(values[idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {"n": int(len(values)), "point": point.tolist() if np.ndim(point) else float(point),
            "lo": lo.tolist() if np.ndim(lo) else float(lo), "hi": hi.tolist() if np.ndim(hi) else float(hi)}
