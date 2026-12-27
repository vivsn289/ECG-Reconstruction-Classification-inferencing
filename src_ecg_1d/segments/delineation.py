# src_ecg_1d/segments/delineation.py
"""Beat delineation and a per-sample segment mask for PTB-XL records.

Replaces the old fixed-cycle heuristic (contrastive/evidence.py
estimate_morphology_region, which assumed every beat is 1 s long and starts
at t = 0) with real wave boundaries from NeuroKit2.

Pipeline (lead II only)
-----------------------
1. ``nk.ecg_clean(x, sampling_rate=fs)`` (default "neurokit" method:
   0.5 Hz high-pass Butterworth + 50 Hz powerline filter).
2. ``nk.ecg_peaks(clean, sampling_rate=fs)`` for R peaks.
3. ``nk.ecg_delineate(clean, rpeaks, sampling_rate=fs, method="dwt")`` for
   P onset/offset, Q peak, R onset ("ECG_R_Onsets"), R offset
   ("ECG_R_Offsets"), S peak, T onset/peak/offset. One value per R peak,
   NaN if missing. (API checked against neurokit2 0.3.0.)
4. QRS boundaries (``choose_qrs``), rule Q1:
   QRS onset  = Q peak if it lies in [R - 120 ms, R), else R onset if it lies
                in [R - 120 ms, R), else missing.
   QRS offset = R offset if it lies in (R, R + 120 ms], else S peak if it lies
                in (R, R + 120 ms], else missing.
   Why the Q peak: on fold-9 records NeuroKit's dwt "R onset" at 100 Hz lands
   a median 54 ms BEFORE the PTB-XL+ ECGDeli QRS onset (inside the PR
   segment), while the Q peak is a median 8 ms after it (|error| 16 ms). At
   100 Hz the Q peak is about one sample after the true onset. Found on 120
   of the 300 reference-check records; the fixed rule is re-checked on 300
   disjoint fold-9 records (results_term/segments/reference_check.md).

``source_fs`` selects the signal that is delineated: the 100 Hz record the
classifier sees, or the 500 Hz version of the same record with every index
mapped down to 100 Hz by ``round(i / 5)``. The mask is always at 100 Hz
(T = 1000), aligned with the model input. Which one is used by default is
``DEFAULT_SOURCE_FS`` (chosen against PTB-XL+ ECGDeli reference points; see
scripts/delineation_reference_check.py).

Why lead II and one set of boundaries for all leads
---------------------------------------------------
The 12 leads are recorded simultaneously, so a beat's P wave, QRS and T wave
happen at the same instants in every lead; only their shape differs. Lead II
lies close to the usual frontal-plane axis, so P waves and T waves are
usually upright and large there (it is the standard rhythm strip). The lead-II
boundaries are therefore applied to all 12 leads. A lead where a wave is
isoelectric still gets the label of the time interval.

Segment labels (mask values)
----------------------------
    0 TP   TP / baseline / unlabelled: T offset to next P onset, plus anything
           not covered by a delineated beat (edges of the record, beats
           whose QRS could not be delineated, U waves)
    1 P    P onset .. P offset
    2 PR   P offset .. QRS onset (PR segment)
    3 QRS  QRS onset .. QRS offset (J point)
    4 ST   J point .. T onset
    5 T    T onset .. T offset
Intervals are half-open [start, end) in 100 Hz samples.

Validation and fallback rules (applied per beat, in this order)
---------------------------------------------------------------
V1. A detected point outside the record, or out of physiological order, is
    discarded (treated as missing): required order is
    P_on < P_off <= QRS_on < R <= ... < QRS_off <= T_on < T_peak < T_off,
    checked pairwise for the points present. (The QRS ends are already
    restricted to R +- 120 ms by Q1.)
F1. QRS onset missing  -> R peak - 50 ms.            (flag "qrs_on_from_r")
F2. QRS offset (J) missing -> R peak + 60 ms.        (flag "qrs_off_from_r")
    F1/F2 keep the QRS label on every detected beat; the quality flag below
    counts how often they were needed.
F3. T onset missing -> ST ends at J + 80 ms, clipped at the T peak if a T
    peak exists and lies before J + 80 ms.           (flag "t_on_from_j80")
F4. T offset missing -> T peak + 80 ms if a T peak exists, else
    J + 360 ms.                                      (flag "t_off_fallback")
F5. P onset or P offset missing -> no P label for that beat. If P offset is
    present the PR segment is P offset .. QRS onset; if P offset is missing
    there is no PR label either (stays TP/baseline). (flag "no_p")
F6. Overlap between beats: each beat's labels are clipped to end before the
    next beat's first labelled sample (its P onset, else its QRS onset), so
    a late T offset never overwrites the next P wave.
F7. Everything not labelled by F1-F6 is 0 (TP/baseline).

Quality flag per record
-----------------------
failed  : NeuroKit raised, fewer than 3 R peaks, or median RR outside
          [300, 2000] ms (rate outside 30-200 bpm: detection is not trusted).
partial : not failed, but > 30 % of beats needed F1 (QRS onset missing) or
          F2 (QRS offset missing), or > 30 % of beats have neither T onset
          nor T peak (no T-wave anchor; F3 then guesses blindly).
ok      : otherwise.
A partial record still has a full mask; consumers can choose to skip it.
P-wave availability is reported but does not affect the flag: in atrial
fibrillation there is no P wave to find, and that is not a failure.

Cache: data/cache/segments/<method>_<source_fs>hz_v<VERSION>/<ecg_id>.npz
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np

MASK_FS = 100
SEGMENT_NAMES = ["TP/baseline", "P", "PR", "QRS", "ST", "T"]
L_TP, L_P, L_PR, L_QRS, L_ST, L_T = range(6)
# Labels used in EvidenceItem.morphology_region / prompts / verification.
REGION_NAMES = {L_TP: "TP/baseline", L_P: "P-wave", L_PR: "PR-segment", L_QRS: "QRS", L_ST: "ST-segment", L_T: "T-wave"}

LEAD_II = 1
METHOD = "nk_dwt_leadII"
VERSION = 2                    # bump when the rules change: invalidates the cache
DEFAULT_SOURCE_FS = 100        # set from the PTB-XL+ reference check (see module docstring)
CACHE_ROOT = os.path.join("data", "cache", "segments")

FIDUCIALS = ("p_on", "p_off", "qrs_on", "r", "qrs_off", "t_on", "t_peak", "t_off")
_NK_KEYS = {"p_on": "ECG_P_Onsets", "p_off": "ECG_P_Offsets", "q_peak": "ECG_Q_Peaks",
            "r_on": "ECG_R_Onsets", "r_off": "ECG_R_Offsets", "s_peak": "ECG_S_Peaks",
            "t_on": "ECG_T_Onsets", "t_peak": "ECG_T_Peaks", "t_off": "ECG_T_Offsets"}
QRS_WINDOW_MS = 120

_MS = MASK_FS / 1000.0         # samples per ms at 100 Hz


def _ms(x):                    # ms -> 100 Hz samples (rounded)
    return int(round(x * _MS))


@dataclass
class Delineation:
    ecg_id: int
    source_fs: int
    quality: str                         # "ok" | "partial" | "failed"
    quality_reasons: list
    mask: np.ndarray                     # (T,) int8, labels 0..5
    fiducials: dict                      # name -> (n_beats,) float, 100 Hz samples, NaN = missing, BEFORE fallbacks
    boundaries: np.ndarray               # (n_beats, 8) float, FIDUCIALS order, AFTER validation + fallbacks
    flags: dict = field(default_factory=dict)   # fallback name -> (n_beats,) bool
    stats: dict = field(default_factory=dict)


# ----------------------------------------------------------------------
# NeuroKit2
# ----------------------------------------------------------------------

def nk_fiducials(x: np.ndarray, fs: int) -> dict:
    """Raw NeuroKit2 fiducials on one lead, in samples at `fs` (float, NaN = missing)."""
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = nk.ecg_clean(np.asarray(x, dtype=np.float64), sampling_rate=fs)
        _, info = nk.ecg_peaks(clean, sampling_rate=fs)
        r = np.asarray(info["ECG_R_Peaks"], dtype=np.float64)
        out = {"r": r}
        if len(r) < 3:
            return {k: np.full(len(r), np.nan) for k in _NK_KEYS} | {"r": r}
        _, waves = nk.ecg_delineate(clean, info["ECG_R_Peaks"], sampling_rate=fs, method="dwt")
    for k, nk_key in _NK_KEYS.items():
        v = np.asarray(waves.get(nk_key, [np.nan] * len(r)), dtype=np.float64)
        out[k] = v if len(v) == len(r) else np.full(len(r), np.nan)
    return out


def to_mask_fs(fid: dict, fs: int) -> dict:
    """Map fiducials from `fs` to 100 Hz sample indices (round(i * 100 / fs))."""
    f = MASK_FS / fs
    return {k: np.where(np.isnan(v), np.nan, np.round(v * f)) for k, v in fid.items()}


def choose_qrs(fid: dict) -> dict:
    """Rule Q1: QRS onset/offset from the Q peak / R onset and R offset / S peak
    (see module docstring). Returns a dict with keys FIDUCIALS (+ "qrs_src")."""
    r = fid["r"]
    w = QRS_WINDOW_MS * _MS
    def pick(cands, lo, hi):
        out = np.full(len(r), np.nan)
        for c in cands:
            v = fid.get(c, np.full(len(r), np.nan))
            ok = np.isnan(out) & ~np.isnan(v) & (v >= lo) & (v <= hi)
            out[ok] = v[ok]
        return out
    out = {k: fid[k] for k in ("p_on", "p_off", "r", "t_on", "t_peak", "t_off")}
    out["qrs_on"] = pick(("q_peak", "r_on"), r - w, r - 1)
    out["qrs_off"] = pick(("r_off", "s_peak"), r + 1, r + w)
    return out


def fiducials_100(lead_signal: np.ndarray, source_fs: int) -> dict:
    """NeuroKit2 -> 100 Hz indices -> rule Q1. Keys FIDUCIALS; NaN = missing."""
    return choose_qrs(to_mask_fs(nk_fiducials(lead_signal, source_fs), source_fs))


# ----------------------------------------------------------------------
# Rules -> boundaries -> mask
# ----------------------------------------------------------------------

def _validate(b: np.ndarray, T: int) -> np.ndarray:
    """Rule V1 on one beat (FIDUCIALS order); returns a copy with bad points set to NaN."""
    b = b.copy()
    b[(b < 0) | (b >= T)] = np.nan
    i = {k: n for n, k in enumerate(FIDUCIALS)}
    r = b[i["r"]]
    if not np.isnan(b[i["qrs_on"]]) and not b[i["qrs_on"]] < r:
        b[i["qrs_on"]] = np.nan
    if not np.isnan(b[i["qrs_off"]]) and not b[i["qrs_off"]] > r:
        b[i["qrs_off"]] = np.nan
    # pairwise order among the points present (strict except where noted)
    order = [("p_on", "p_off", False), ("p_off", "qrs_on", True), ("p_off", "r", False),
             ("qrs_off", "t_on", True), ("t_on", "t_peak", False), ("t_peak", "t_off", False),
             ("qrs_off", "t_peak", False), ("t_on", "t_off", False), ("r", "t_on", False)]
    for a, c, allow_equal in order:
        va, vc = b[i[a]], b[i[c]]
        if np.isnan(va) or np.isnan(vc):
            continue
        if va > vc or (va == vc and not allow_equal):
            # drop the point that is NOT anchored to the QRS: P side drops the P point,
            # T side drops the T point
            drop = a if a.startswith("p") else c
            b[i[drop]] = np.nan
    return b


def apply_rules(fid100: dict, T: int):
    """Validation + fallbacks F1-F5. Returns (boundaries (n, 8), flags dict)."""
    n = len(fid100["r"])
    raw = np.stack([fid100[k] for k in FIDUCIALS], axis=1) if n else np.zeros((0, len(FIDUCIALS)))
    i = {k: m for m, k in enumerate(FIDUCIALS)}
    flags = {k: np.zeros(n, bool) for k in ("qrs_on_from_r", "qrs_off_from_r", "t_on_from_j80",
                                             "t_off_fallback", "no_p", "no_t_anchor")}
    out = np.full_like(raw, np.nan)
    for j in range(n):
        b = _validate(raw[j], T)
        r = b[i["r"]]
        if np.isnan(b[i["qrs_on"]]):
            b[i["qrs_on"]] = max(r - _ms(50), 0)
            flags["qrs_on_from_r"][j] = True
        if np.isnan(b[i["qrs_off"]]):
            b[i["qrs_off"]] = min(r + _ms(60), T)
            flags["qrs_off_from_r"][j] = True
        if np.isnan(b[i["t_on"]]) and np.isnan(b[i["t_peak"]]):
            flags["no_t_anchor"][j] = True
        if np.isnan(b[i["t_on"]]):
            t_on = b[i["qrs_off"]] + _ms(80)
            if not np.isnan(b[i["t_peak"]]) and b[i["t_peak"]] < t_on:
                t_on = b[i["t_peak"]]
            b[i["t_on"]] = max(t_on, b[i["qrs_off"]])
            flags["t_on_from_j80"][j] = True
        if np.isnan(b[i["t_off"]]):
            b[i["t_off"]] = (b[i["t_peak"]] + _ms(80)) if not np.isnan(b[i["t_peak"]]) else b[i["qrs_off"]] + _ms(360)
            b[i["t_off"]] = max(b[i["t_off"]], b[i["t_on"]])
            flags["t_off_fallback"][j] = True
        if np.isnan(b[i["p_on"]]) or np.isnan(b[i["p_off"]]):
            flags["no_p"][j] = True
        out[j] = b
    return out, flags


def build_mask(boundaries: np.ndarray, T: int) -> np.ndarray:
    """Per-sample labels from per-beat boundaries (rules F5-F7)."""
    i = {k: m for m, k in enumerate(FIDUCIALS)}
    mask = np.full(T, L_TP, dtype=np.int8)
    n = len(boundaries)
    # first labelled sample of each beat (for F6)
    starts = []
    for b in boundaries:
        starts.append(b[i["p_on"]] if not (np.isnan(b[i["p_on"]]) or np.isnan(b[i["p_off"]])) else
                      (b[i["p_off"]] if not np.isnan(b[i["p_off"]]) else b[i["qrs_on"]]))
    for j, b in enumerate(boundaries):
        limit = int(starts[j + 1]) if j + 1 < n else T          # F6
        segs = []
        has_p = not (np.isnan(b[i["p_on"]]) or np.isnan(b[i["p_off"]]))
        if has_p:
            segs.append((L_P, b[i["p_on"]], b[i["p_off"]]))
        if not np.isnan(b[i["p_off"]]):
            segs.append((L_PR, b[i["p_off"]], b[i["qrs_on"]]))
        segs += [(L_QRS, b[i["qrs_on"]], b[i["qrs_off"]]),
                 (L_ST, b[i["qrs_off"]], b[i["t_on"]]),
                 (L_T, b[i["t_on"]], b[i["t_off"]])]
        for label, lo, hi in segs:
            lo, hi = int(max(lo, 0)), int(min(hi, limit, T))
            if hi > lo:
                mask[lo:hi] = label
    return mask


def assess_quality(fid100: dict, flags: dict) -> tuple:
    r = fid100["r"]
    if len(r) < 3:
        return "failed", [f"only {len(r)} R peaks"]
    rr_ms = np.median(np.diff(r)) * 1000.0 / MASK_FS
    if not 300 <= rr_ms <= 2000:
        return "failed", [f"median RR {rr_ms:.0f} ms outside [300, 2000]"]
    reasons = []
    for key, what in (("qrs_on_from_r", "QRS onset"), ("qrs_off_from_r", "QRS offset"),
                      ("no_t_anchor", "T onset and T peak")):
        frac = float(flags[key].mean())
        if frac > 0.30:
            reasons.append(f"{what} missing in {100 * frac:.0f}% of beats")
    return ("partial" if reasons else "ok"), reasons


def delineate(lead_signal: np.ndarray, source_fs: int, T: int = 1000, ecg_id: int = -1) -> Delineation:
    """Delineate one lead sampled at `source_fs`; mask at 100 Hz of length T."""
    try:
        fid = fiducials_100(lead_signal, source_fs)
    except Exception as exc:                       # NeuroKit raises on very noisy / flat signals
        return Delineation(ecg_id, source_fs, "failed", [f"neurokit error: {type(exc).__name__}: {exc}"],
                           np.full(T, L_TP, np.int8), {k: np.zeros(0) for k in FIDUCIALS},
                           np.zeros((0, len(FIDUCIALS))), {}, {"n_beats": 0})
    boundaries, flags = apply_rules(fid, T)
    quality, reasons = assess_quality(fid, flags)
    mask = build_mask(boundaries, T) if quality != "failed" else np.full(T, L_TP, np.int8)
    stats = {"n_beats": int(len(fid["r"])), **{f"frac_{k}": float(v.mean()) if len(v) else 0.0
                                                 for k, v in flags.items()},
             "label_fractions": {SEGMENT_NAMES[k]: float((mask == k).mean()) for k in range(len(SEGMENT_NAMES))}}
    return Delineation(ecg_id, source_fs, quality, reasons, mask, fid, boundaries, flags, stats)


# ----------------------------------------------------------------------
# Records + cache
# ----------------------------------------------------------------------

def hr_path(record_path_100: str) -> str:
    """PTB-XL 500 Hz path for a 100 Hz record path (records100/.._lr -> records500/.._hr)."""
    head, name = os.path.split(record_path_100)
    head = head.replace("records100", "records500")
    return os.path.join(head, name[:-3] + "_hr" if name.endswith("_lr") else name)


def cache_path(ecg_id: int, source_fs: int, root: str = CACHE_ROOT) -> str:
    return os.path.join(root, f"{METHOD}_{source_fs}hz_v{VERSION}", f"{int(ecg_id):05d}.npz")


def _save(d: Delineation, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp, mask=d.mask, boundaries=d.boundaries, quality=d.quality,
        quality_reasons=np.asarray(d.quality_reasons, dtype=str), source_fs=d.source_fs, ecg_id=d.ecg_id,
        **{f"fid_{k}": v for k, v in d.fiducials.items()},
        **{f"flag_{k}": v for k, v in d.flags.items()},
        stats_n_beats=d.stats.get("n_beats", 0))
    os.replace(tmp, path)


def _load(path: str) -> Delineation:
    z = np.load(path, allow_pickle=False)
    fid = {k[4:]: z[k] for k in z.files if k.startswith("fid_")}
    flags = {k[5:]: z[k] for k in z.files if k.startswith("flag_")}
    mask = z["mask"]
    stats = {"n_beats": int(z["stats_n_beats"]),
             **{f"frac_{k}": float(v.mean()) if len(v) else 0.0 for k, v in flags.items()},
             "label_fractions": {SEGMENT_NAMES[k]: float((mask == k).mean()) for k in range(len(SEGMENT_NAMES))}}
    return Delineation(int(z["ecg_id"]), int(z["source_fs"]), str(z["quality"]),
                       [str(s) for s in z["quality_reasons"]], mask, fid, z["boundaries"], flags, stats)


def record_delineation(record: dict, source_fs: int = DEFAULT_SOURCE_FS, T: int = 1000,
                       cache_root: str = CACHE_ROOT, use_cache: bool = True) -> Delineation:
    """Cached delineation for a PTB-XL record dict (needs "ecg_id", "record_path" at 100 Hz)."""
    path = cache_path(record["ecg_id"], source_fs, cache_root)
    if use_cache and os.path.exists(path):
        return _load(path)
    import wfdb
    src = record["record_path"] if source_fs == 100 else hr_path(record["record_path"])
    sig, _ = wfdb.rdsamp(src, channels=[LEAD_II])
    d = delineate(sig[:, 0], source_fs, T=T, ecg_id=int(record["ecg_id"]))
    if use_cache:
        _save(d, path)
    return d


def evidence_mask(record: dict, **kw):
    """Mask for extract_evidence(segment_mask=...): None if delineation failed."""
    d = record_delineation(record, **kw)
    return None if d.quality == "failed" else d.mask


# ----------------------------------------------------------------------
# Using the mask
# ----------------------------------------------------------------------

def majority_label(mask: np.ndarray, start: int, end: int) -> int:
    """Most frequent label in mask[start:end]; ties go to the lower label id."""
    seg = np.asarray(mask[start:end])
    if seg.size == 0:
        return L_TP
    return int(np.bincount(seg, minlength=len(SEGMENT_NAMES)).argmax())


def aggregate_by_segment(delta_ig: np.ndarray, mask: np.ndarray) -> dict:
    """Lead x segment-type summary of a ΔIG map.

    Args:
        delta_ig: (n_leads, T) signed attribution.
        mask: (T,) segment labels 0..5 (same boundaries for every lead).

    Returns:
        {"signed": (n_leads, 6) sum of ΔIG per cell,
         "abs": (n_leads, 6) sum of |ΔIG| per cell,
         "share": (n_leads, 6) abs / total |ΔIG| over all cells (sums to 1;
                  all zeros if ΔIG is identically zero),
         "segment_names": SEGMENT_NAMES,
         "n_samples": (6,) samples of each label in the mask}
    """
    delta_ig = np.asarray(delta_ig, dtype=np.float64)
    mask = np.asarray(mask)
    if delta_ig.ndim != 2 or delta_ig.shape[1] != mask.shape[0]:
        raise ValueError(f"delta_ig {delta_ig.shape} does not match mask {mask.shape}")
    k = len(SEGMENT_NAMES)
    onehot = np.eye(k)[mask]                       # (T, 6)
    signed = delta_ig @ onehot
    absval = np.abs(delta_ig) @ onehot
    total = absval.sum()
    share = absval / total if total > 0 else np.zeros_like(absval)
    return {"signed": signed, "abs": absval, "share": share, "segment_names": list(SEGMENT_NAMES),
            "n_samples": onehot.sum(0).astype(int)}
