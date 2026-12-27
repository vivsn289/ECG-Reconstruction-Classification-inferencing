# src_ecg_1d/contrastive/evidence.py
#
# Structured evidence from contrastive IG (ΔIG) maps.
#
# PRIMARY (signed, lead x segment cells): extract_cell_evidence()
# ---------------------------------------------------------------
# ΔIG = IG(predicted) − IG(contrast), channel-mean baseline. For every cell
# (lead, segment type), with the cell types of evaluation/faithfulness.py
# (TP/baseline, P, PR, QRS, ST, T, unknown; lead-II delineation applied to
# all 12 leads):
#     signed share = Σ ΔIG in the cell / Σ |ΔIG| over the whole record
#     amplitude share = Σ |x − b| in the cell / Σ |x − b| over the record
# Positive share: the cell moved the model towards the predicted class over
# the contrast class, RELATIVE TO A FLAT (channel-mean) BASELINE. Negative:
# towards the contrast class. Why signed: on fold 10 |ΔIG| per cell tracked
# amplitude (ρ 0.79) and survived full model randomization (ρ 0.76), while
# signed ΔIG decorrelated at once (faithfulness/fold10, EXPLORATORY.md).
#
#   - supporting cells: the top EVIDENCE_TOP_K with share >= +EVIDENCE_MIN_SHARE
#   - opposing cells:   the top EVIDENCE_TOP_K with share <= −EVIDENCE_MIN_SHARE
#   - contrast class: the runner-up, unless its calibrated probability is
#     < CONTRAST_MIN_PROB; then the pre-registered confusable class
#     (PROTOCOL.md §9). Which one was used is recorded.
#   - "unknown" cells are never named as a waveform segment.
#   - delineation "failed": lead-level cells only (no segment names).
#   - total net share (Σ signed / Σ |ΔIG|, in [−1, 1]) and the number of
#     supporting cells are recorded: a negative total or < 2 supporting
#     cells means most evidence argues for the contrast class (typical for
#     STTC predictions, because the flat baseline itself resembles STTC).
#
# DEPRECATED, comparison only: extract_evidence() (|ΔIG| above a per-lead
# percentile, merged into time windows, EvidenceItem) and, inside it, the
# fixed-cycle region heuristic estimate_morphology_region() /
# use_legacy_heuristic=True. Never use them for reported results.

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from configs.config_1d import (
    CLASS_NAMES,
    CONFUSABLE_CLASS,
    CONTRAST_MIN_PROB,
    EVIDENCE_MIN_SHARE,
    EVIDENCE_TOP_K,
    LEAD_NAMES,
    SAMPLING_RATE,
)
from src_ecg_1d.segments.delineation import REGION_NAMES, majority_label

UNKNOWN_REGION = "unknown"

# ---- DEPRECATED legacy heuristic (comparison only) ----------------------
# One cardiac cycle is approximated as 1 second (60 BPM) = SAMPLING_RATE samples.
# Morphological boundaries are expressed as fractions of that cycle duration.
_CARDIAC_CYCLE_SAMPLES = SAMPLING_RATE

_MORPHOLOGY_REGIONS = [
    ("P-wave",          0,                           int(0.08 * SAMPLING_RATE)),
    ("QRS",             int(0.08 * SAMPLING_RATE),   int(0.20 * SAMPLING_RATE)),
    ("ST-segment",      int(0.20 * SAMPLING_RATE),   int(0.40 * SAMPLING_RATE)),
    ("T-wave",          int(0.40 * SAMPLING_RATE),   int(0.60 * SAMPLING_RATE)),
    ("U-wave/baseline", int(0.60 * SAMPLING_RATE),   _CARDIAC_CYCLE_SAMPLES),
]

# Clinical descriptor for each (region, polarity) pair, used in the query string.
_REGION_POLARITY_DESCRIPTOR = {
    ("P-wave",          "positive"): "P-wave activation",
    ("P-wave",          "negative"): "P-wave suppression",
    ("QRS",             "positive"): "QRS activation",
    ("QRS",             "negative"): "QRS suppression",
    ("ST-segment",      "positive"): "ST elevation",
    ("ST-segment",      "negative"): "ST depression",
    ("T-wave",          "positive"): "tall T-wave",
    ("T-wave",          "negative"): "T-wave inversion",
    ("U-wave/baseline", "positive"): "U-wave/baseline changes",
    ("U-wave/baseline", "negative"): "U-wave/baseline changes",   # legacy label only
    ("PR-segment",      "positive"): "PR-segment changes",
    ("PR-segment",      "negative"): "PR-segment changes",
    ("TP/baseline",     "positive"): "baseline (TP) changes",
    ("TP/baseline",     "negative"): "baseline (TP) changes",
    (UNKNOWN_REGION,    "positive"): "signal changes (wave not delineated)",
    (UNKNOWN_REGION,    "negative"): "signal changes (wave not delineated)",
}


def get_clinical_descriptor(morphology_region: str, polarity: str) -> str:
    """Map an (morphology_region, polarity) pair to its clinical descriptor,
    e.g. ("ST-segment", "positive") -> "ST elevation".

    Public wrapper around _REGION_POLARITY_DESCRIPTOR so downstream layers
    (Layer 4 prompt construction, Layer 5 verification) can render the
    same clinical term used internally by evidence_to_query(), instead of
    duplicating this mapping.
    """
    return _REGION_POLARITY_DESCRIPTOR.get((morphology_region, polarity), f"{morphology_region} changes")


@dataclass
class EvidenceItem:
    """A single significant attribution window in one ECG lead.

    Produced by extract_evidence() and consumed by evidence_to_query()
    and by downstream RAG layers (retrieval, generation, verification).

    Attributes:
        lead_index: 0-based lead index (0 = "I", ..., 11 = "V6").
        lead_name: human-readable lead label (e.g. "II", "V1").
        start_timestep: inclusive start of the significant window.
        end_timestep: exclusive end of the significant window.
        polarity: "positive" — window favors predicted class;
                  "negative" — window favors runner-up class.
        magnitude: mean absolute ΔIG within this window.
        morphology_region: majority segment label of the window in the
            record's delineation mask: "P-wave", "PR-segment", "QRS",
            "ST-segment", "T-wave", "TP/baseline", or "unknown" (no mask).
            Legacy heuristic labels ("U-wave/baseline" etc.) only with
            use_legacy_heuristic=True.
        attention_agreement: True when the attention rollout also highlights
            this window (only meaningful when attention was passed to
            extract_evidence; otherwise always False).
    """
    lead_index: int
    lead_name: str
    start_timestep: int
    end_timestep: int
    polarity: str
    magnitude: float
    morphology_region: str
    attention_agreement: bool = False
    region_fraction: Optional[float] = None   # share of the window carrying the majority label


def estimate_morphology_region(start: int, end: int) -> str:
    """DEPRECATED (comparison only): fixed-cycle region guess.

    Assumes every beat is exactly 1 s long and starts at t = 0, so the
    labels are not physiological. Use the delineation mask instead
    (extract_evidence(..., segment_mask=...)).

    Maps the window midpoint into one cardiac cycle using modular arithmetic,
    then matches it against standard ECG interval boundaries at SAMPLING_RATE Hz.
    This handles multi-cycle recordings (e.g. 10-second signals at 100 Hz).

    Args:
        start: inclusive start timestep.
        end: exclusive end timestep.

    Returns:
        One of: "P-wave", "QRS", "ST-segment", "T-wave", "U-wave/baseline".
    """
    mid_in_cycle = ((start + end) // 2) % _CARDIAC_CYCLE_SAMPLES

    for name, lo, hi in _MORPHOLOGY_REGIONS:
        if lo <= mid_in_cycle < hi:
            return name

    return "U-wave/baseline"


def _merge_mask_to_windows(mask: np.ndarray, max_gap: int) -> List[tuple]:
    """Convert a boolean mask to (start, end) windows, bridging small gaps.

    Args:
        mask: 1D boolean array of shape (T,).
        max_gap: gaps of this many or fewer False samples between two True
            regions are filled, merging the regions into one window.

    Returns:
        List of (start, end) tuples where end is exclusive.
    """
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return []

    windows = []
    seg_start = int(indices[0])
    seg_end = int(indices[0])

    for idx in indices[1:]:
        idx = int(idx)
        if idx - seg_end <= max_gap:
            seg_end = idx
        else:
            windows.append((seg_start, seg_end + 1))
            seg_start = idx
            seg_end = idx

    windows.append((seg_start, seg_end + 1))
    return windows


def extract_evidence(
    delta_ig: np.ndarray,
    lead_names: List[str] = LEAD_NAMES,
    attention_upsampled: Optional[np.ndarray] = None,
    threshold_percentile: float = 85.0,
    max_gap: int = 20,
    attention_threshold: float = 0.5,
    segment_mask: Optional[np.ndarray] = None,
    use_legacy_heuristic: bool = False,
) -> List[EvidenceItem]:
    """DEPRECATED (comparison only): |ΔIG|-percentile windows.

    Use extract_cell_evidence() (signed lead x segment cells). Kept so the
    old extraction can be compared against the new one.

    For each lead, thresholds the absolute ΔIG to keep the top
    (100 - threshold_percentile)% of timesteps, groups contiguous
    above-threshold regions into windows (bridging small gaps), and
    annotates each window with polarity, magnitude, and morphological region.

    Args:
        delta_ig: numpy array of shape (12, T) — contrastive IG per lead.
        lead_names: list of 12 lead name strings.
        attention_upsampled: optional 1D array of shape (T,) containing
            attention importance scores already upsampled to match T.
            When provided, sets EvidenceItem.attention_agreement.
        threshold_percentile: percentile of |ΔIG| used as the significance
            threshold per lead. Default 85 → top 15% of timesteps.
        max_gap: maximum gap in timesteps between significant regions to
            merge into a single window. Prevents fragmentation from noise.
        attention_threshold: mean attention value in a window above which
            attention_agreement is set to True.
        segment_mask: (T,) labels from segments.delineation (Delineation.mask)
            for this record. None means the record could not be delineated
            (quality "failed"): regions are then "unknown".
        use_legacy_heuristic: DEPRECATED, comparison only. Label regions with
            estimate_morphology_region() and ignore segment_mask.

    Returns:
        List of EvidenceItem objects sorted by magnitude, highest first.
    """
    warnings.warn("extract_evidence (|ΔIG| percentile windows) is deprecated, comparison only; "
                  "use extract_cell_evidence (signed lead x segment cells)", DeprecationWarning, stacklevel=2)
    num_leads, T = delta_ig.shape
    evidence: List[EvidenceItem] = []
    if use_legacy_heuristic:
        warnings.warn("use_legacy_heuristic=True: fixed-cycle region labels are not physiological "
                      "(comparison only)", DeprecationWarning, stacklevel=2)
    elif segment_mask is not None and len(segment_mask) != T:
        raise ValueError(f"segment_mask has length {len(segment_mask)}, ΔIG has T={T}")

    for lead_idx in range(num_leads):
        lead_delta = delta_ig[lead_idx]
        abs_delta = np.abs(lead_delta)

        threshold = float(np.percentile(abs_delta, threshold_percentile))
        if threshold < 1e-10:
            continue

        mask = abs_delta > threshold
        windows = _merge_mask_to_windows(mask, max_gap)

        for start, end in windows:
            window_delta = lead_delta[start:end]
            magnitude = float(np.abs(window_delta).mean())
            polarity = "positive" if float(window_delta.mean()) >= 0 else "negative"
            frac = None
            if use_legacy_heuristic:
                region = estimate_morphology_region(start, end)
            elif segment_mask is None:
                region = UNKNOWN_REGION
            else:
                lab = majority_label(segment_mask, start, end)
                region = REGION_NAMES[lab]
                frac = float(np.mean(np.asarray(segment_mask[start:end]) == lab))

            attn_agree = False
            if attention_upsampled is not None:
                attn_agree = bool(attention_upsampled[start:end].mean() > attention_threshold)

            evidence.append(EvidenceItem(
                lead_index=lead_idx,
                lead_name=lead_names[lead_idx],
                start_timestep=start,
                end_timestep=end,
                polarity=polarity,
                magnitude=magnitude,
                morphology_region=region,
                attention_agreement=attn_agree,
                region_fraction=frac,
            ))

    evidence.sort(key=lambda e: e.magnitude, reverse=True)
    return evidence


def _magnitude_label(magnitude: float, all_magnitudes: List[float]) -> str:
    """Classify a magnitude value as 'strong', 'moderate', or 'weak'."""
    if not all_magnitudes:
        return "moderate"
    p33 = float(np.percentile(all_magnitudes, 33))
    p66 = float(np.percentile(all_magnitudes, 66))
    if magnitude >= p66:
        return "strong"
    if magnitude >= p33:
        return "moderate"
    return "weak"


def evidence_to_query(
    evidence_list: List[EvidenceItem],  # DEPRECATED path (percentile windows); see record_evidence_query
    pred_class_name: str,
    runner_up_class_name: str,
) -> str:
    """Convert evidence items into a natural-language retrieval query string.

    Groups evidence by (morphology_region, polarity), then emits one sentence
    per group describing the affected leads, magnitude label, and class
    association. Designed to be used as a semantic search query in
    RAG Layers 2–3.

    Args:
        evidence_list: list of EvidenceItem objects from extract_evidence().
        pred_class_name: name of the predicted class (e.g. "MI").
        runner_up_class_name: name of the runner-up class (e.g. "STTC").

    Returns:
        Natural-language string, or empty string if evidence_list is empty.

    Example output:
        "ST elevation in leads II, aVF with strong positive contribution
        toward MI over STTC. T-wave inversion in V2 with moderate negative
        contribution favoring STTC."
    """
    if not evidence_list:
        return ""

    all_magnitudes = [e.magnitude for e in evidence_list]

    # Group by (morphology_region, polarity)
    groups: dict = {}
    for item in evidence_list:
        key = (item.morphology_region, item.polarity)
        groups.setdefault(key, []).append(item)

    # Order groups by descending mean magnitude
    sorted_groups = sorted(
        groups.items(),
        key=lambda kv: float(np.mean([e.magnitude for e in kv[1]])),
        reverse=True,
    )

    sentences = []
    for (region, polarity), items in sorted_groups:
        # Collect unique lead names ordered by magnitude (highest first)
        seen: set = set()
        leads = []
        for item in sorted(items, key=lambda e: e.magnitude, reverse=True):
            if item.lead_name not in seen:
                leads.append(item.lead_name)
                seen.add(item.lead_name)

        group_mean_mag = float(np.mean([e.magnitude for e in items]))
        mag_label = _magnitude_label(group_mean_mag, all_magnitudes)
        descriptor = get_clinical_descriptor(region, polarity)
        leads_str = ", ".join(leads)

        if polarity == "positive":
            direction = f"positive contribution toward {pred_class_name} over {runner_up_class_name}"
        else:
            direction = f"negative contribution favoring {runner_up_class_name}"

        sentences.append(
            f"{descriptor} in leads {leads_str} with {mag_label} {direction}"
        )

    return ". ".join(sentences) + "."


# ======================================================================
# PRIMARY: signed ΔIG over lead x segment cells
# ======================================================================

# Cell types of evaluation/faithfulness.py (index = cell-mask label).
CELL_TYPES = ["TP/baseline", "P", "PR", "QRS", "ST", "T", "unknown"]
# Short segment names used in prompts / claims, and their long form.
SEGMENT_SHORT = {"TP/baseline": "TP", "P": "P", "PR": "PR", "QRS": "QRS", "ST": "ST", "T": "T"}
SEGMENT_LONG = {"TP": "TP segment (baseline between beats)", "P": "P wave", "PR": "PR segment",
                "QRS": "QRS complex", "ST": "ST segment", "T": "T wave"}
UNKNOWN_LABEL = "undelineated samples (no wave label)"
LEAD_LEVEL_LABEL = "whole lead (delineation failed, no segment labels)"

FLAG_TEXT = {
    "negative_total": "the record's total net ΔIG is negative: relative to a flat baseline, most "
                      "attribution points towards the contrast class",
    "few_supporting": "fewer than 2 cells support the predicted class",
    "low_probability_contrast": "the contrast class has a calibrated probability below {p:.1f}",
    "confusable_contrast": "the runner-up was below {p:.1f}, so the pre-registered confusable class is used as the contrast",
    "partial_delineation": "delineation quality is partial: segment boundaries are less reliable",
    "failed_delineation": "delineation failed: evidence is lead-level only, without segment names",
}


@dataclass
class CellEvidence:
    """One lead x segment cell of the signed ΔIG map."""
    lead: str                    # "V2"
    lead_index: int
    segment: Optional[str]       # "P" "PR" "QRS" "ST" "T" "TP"; None = unknown region or lead-level
    region_label: str            # text for prompts: "QRS complex", UNKNOWN_LABEL, LEAD_LEVEL_LABEL
    signed_share: float          # Σ ΔIG(cell) / Σ |ΔIG|(record)
    abs_share: float             # Σ |ΔIG|(cell) / Σ |ΔIG|(record)
    amp_share: float             # Σ |x − b|(cell) / Σ |x − b|(record)
    n_samples: int

    @property
    def direction(self) -> str:
        return "supports" if self.signed_share > 0 else ("opposes" if self.signed_share < 0 else "neutral")

    def name(self) -> str:
        return f"{self.lead} {self.segment}" if self.segment else f"{self.lead} ({self.region_label})"


@dataclass
class RecordEvidence:
    """Everything the prompt / verifier need to know about one record's attribution."""
    pred_class: str
    contrast_class: str
    contrast_source: str                 # "runner_up" | "confusable"
    runner_up_class: str
    probs: Dict[str, float]              # calibrated
    positive_labels: List[str]
    delineation_quality: str             # "ok" | "partial" | "failed"
    granularity: str                     # "lead_x_segment" | "lead"
    supporting: List[CellEvidence]
    opposing: List[CellEvidence]
    cells: List[CellEvidence]            # every non-empty cell (verification uses the full table)
    total_net_share: float               # Σ signed / Σ |ΔIG|
    n_supporting: int                    # cells with share >= min_share (all, not only the top k)
    n_opposing: int
    supporting_share_sum: float          # Σ share over ALL supporting cells
    opposing_share_sum: float            # Σ share over ALL opposing cells (negative)
    k: int
    min_share: float
    flags: List[str] = field(default_factory=list)
    ecg_id: Optional[int] = None

    @property
    def contrast_prob(self) -> float:
        return self.probs[self.contrast_class]

    @property
    def weak(self) -> bool:
        return "negative_total" in self.flags or "few_supporting" in self.flags

    def cell(self, lead: str, segment: Optional[str]) -> Optional[CellEvidence]:
        for c in self.cells:
            if c.lead == lead and c.segment == segment:
                return c
        return None

    def flag_texts(self) -> List[str]:
        return [FLAG_TEXT[f].format(p=CONTRAST_MIN_PROB) for f in self.flags]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["contrast_prob"] = self.contrast_prob
        return d


def choose_contrast(probs: Sequence[float], pred_class: int, runner_up_class: int,
                    class_names: Sequence[str] = CLASS_NAMES,
                    min_prob: float = CONTRAST_MIN_PROB, confusable: Dict[str, str] = CONFUSABLE_CLASS):
    """(contrast class index, source): the runner-up unless its calibrated
    probability < min_prob, then the pre-registered confusable class of the
    predicted class (PROTOCOL.md §9)."""
    if probs[runner_up_class] >= min_prob:
        return int(runner_up_class), "runner_up"
    conf = list(class_names).index(confusable[class_names[pred_class]])
    if conf == pred_class:
        raise ValueError("confusable class equals the predicted class")
    return conf, "confusable"


def _cell_table(delta_ig, amp, cmask):
    """Per (lead, cell type) sums. cmask None -> one lead-level column."""
    d = np.asarray(delta_ig, dtype=np.float64)
    a = np.asarray(amp, dtype=np.float64)
    if cmask is None:
        onehot = np.ones((d.shape[1], 1))
    else:
        onehot = np.eye(len(CELL_TYPES))[np.asarray(cmask)]
    return d @ onehot, np.abs(d) @ onehot, a @ onehot, onehot.sum(0).astype(int)


def extract_cell_evidence(
    delta_ig: np.ndarray,
    x: np.ndarray,
    cell_type_mask: Optional[np.ndarray],
    delineation_quality: str,
    probs: Sequence[float],
    pred_class: int,
    contrast_class: int,
    contrast_source: str,
    runner_up_class: int,
    positive_labels: Sequence[str] = (),
    k: int = EVIDENCE_TOP_K,
    min_share: float = EVIDENCE_MIN_SHARE,
    lead_names: Sequence[str] = LEAD_NAMES,
    class_names: Sequence[str] = CLASS_NAMES,
    ecg_id: Optional[int] = None,
) -> RecordEvidence:
    """Signed lead x segment evidence for one record.

    Args:
        delta_ig: (12, T) ΔIG = IG(pred_class) − IG(contrast_class).
        x: (12, T) the input ECG (for amplitude shares; baseline = channel mean,
            the IG baseline).
        cell_type_mask: (T,) labels 0..6 from evaluation.faithfulness.cell_mask
            (CELL_TYPES order), or None when delineation failed -> lead-level.
        delineation_quality: "ok" | "partial" | "failed".
        probs: calibrated probabilities, CLASS_NAMES order.
    """
    failed = delineation_quality == "failed" or cell_type_mask is None
    x = np.asarray(x, dtype=np.float64)
    amp = np.abs(x - x.mean(axis=1, keepdims=True))
    signed, absval, ampc, sizes = _cell_table(delta_ig, amp, None if failed else cell_type_mask)
    tot, tot_amp = absval.sum(), ampc.sum()
    share = signed / tot if tot > 0 else np.zeros_like(signed)

    cells = []
    for li, lead in enumerate(lead_names):
        for t in range(signed.shape[1]):
            if sizes[t] == 0:
                continue
            if failed:
                seg, label = None, LEAD_LEVEL_LABEL
            elif CELL_TYPES[t] == "unknown":
                seg, label = None, UNKNOWN_LABEL
            else:
                seg = SEGMENT_SHORT[CELL_TYPES[t]]
                label = SEGMENT_LONG[seg]
            cells.append(CellEvidence(
                lead=lead, lead_index=li, segment=seg, region_label=label,
                signed_share=float(share[li, t]),
                abs_share=float(absval[li, t] / tot) if tot > 0 else 0.0,
                amp_share=float(ampc[li, t] / tot_amp) if tot_amp > 0 else 0.0,
                n_samples=int(sizes[t])))

    sup_all = sorted([c for c in cells if c.signed_share >= min_share], key=lambda c: -c.signed_share)
    opp_all = sorted([c for c in cells if c.signed_share <= -min_share], key=lambda c: c.signed_share)
    total_net = float(share.sum())
    pred_name, contrast_name = class_names[pred_class], class_names[contrast_class]
    probs_d = {c: float(p) for c, p in zip(class_names, probs)}

    flags = []
    if total_net < 0:
        flags.append("negative_total")
    if len(sup_all) < 2:
        flags.append("few_supporting")
    if probs_d[contrast_name] < CONTRAST_MIN_PROB:
        flags.append("low_probability_contrast")
    if contrast_source == "confusable":
        flags.append("confusable_contrast")
    if delineation_quality == "partial":
        flags.append("partial_delineation")
    if failed:
        flags.append("failed_delineation")

    return RecordEvidence(
        pred_class=pred_name, contrast_class=contrast_name, contrast_source=contrast_source,
        runner_up_class=class_names[runner_up_class], probs=probs_d, positive_labels=list(positive_labels),
        delineation_quality=delineation_quality, granularity="lead" if failed else "lead_x_segment",
        supporting=sup_all[:k], opposing=opp_all[:k], cells=cells, total_net_share=total_net,
        n_supporting=len(sup_all), n_opposing=len(opp_all),
        supporting_share_sum=float(sum(c.signed_share for c in sup_all)),
        opposing_share_sum=float(sum(c.signed_share for c in opp_all)),
        k=k, min_share=min_share, flags=flags, ecg_id=ecg_id)


_CLASS_WORDS = {"NORM": "normal ECG", "MI": "myocardial infarction", "STTC": "ST/T change",
                "CD": "conduction disturbance", "HYP": "hypertrophy"}


def _group_by_region(cells: List[CellEvidence]) -> List[str]:
    groups: Dict[str, List[str]] = {}
    for c in cells:
        key = SEGMENT_LONG[c.segment] if c.segment else ("whole lead" if c.region_label == LEAD_LEVEL_LABEL
                                                          else "undelineated samples")
        groups.setdefault(key, []).append(c.lead)
    return [f"{seg} in {', '.join(leads)}" for seg, leads in groups.items()]


def record_evidence_query(ev: RecordEvidence) -> str:
    """Signed, contrast-phrased summary of a record's evidence.

    Used as the retrieval query and as the case-index evidence summary, e.g.
    "MI (myocardial infarction) versus NORM (normal ECG). Towards MI over NORM:
    QRS complex in V2, V3; T wave in II. Towards NORM over MI: ST segment in
    V5. Total net evidence positive."
    """
    p, c = ev.pred_class, ev.contrast_class
    parts = [f"{p} ({_CLASS_WORDS.get(p, p)}) versus {c} ({_CLASS_WORDS.get(c, c)})."]
    if ev.supporting:
        parts.append(f"Towards {p} over {c}: " + "; ".join(_group_by_region(ev.supporting)) + ".")
    else:
        parts.append(f"No cell supports {p} over {c}.")
    if ev.opposing:
        parts.append(f"Towards {c} over {p}: " + "; ".join(_group_by_region(ev.opposing)) + ".")
    parts.append("Total net evidence " + ("negative" if ev.total_net_share < 0 else "positive") + ".")
    return " ".join(parts)
