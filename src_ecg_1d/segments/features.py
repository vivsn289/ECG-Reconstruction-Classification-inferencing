# src_ecg_1d/segments/features.py
"""Measured waveform features from the lead-II delineation (Prompt 3).

These are MEASUREMENTS of the signal, independent of the classifier and of
ΔIG. They form an optional prompt block (Prompt 6 ablates it) and are the
only thing that may support a waveform claim such as "ST elevation in V2".

Input: the 100 Hz record x (12 x T, millivolts, as stored by PTB-XL; no
filtering) and its Delineation (segments/delineation.py: per-beat boundaries
AFTER validation and fallbacks, the same boundaries for all 12 leads).

FEATURES_VERSION 2 (2026-12-28). Version 1 measured everything on the 100 Hz
signal inside the lead-II QRS window and defined S as the minimum AFTER the R
maximum; validation against PTB-XL+ (results_term/features/validation.md)
found (a) QS complexes read as S = 0 (record 2727: Sokolow-Lyon 3.31 mV "not
met"; 12SL/Uni-G: QS 0.60 mV in V1, criterion met) and (b) a QRS duration
from the lead-II NeuroKit boundaries that is close to noise (r = 0.25 with
12SL; 35% of records called >= 120 ms vs 8%).

Signal: the 500 Hz record when given (x_hr; amplitudes are 100 Hz samples
of a low-passed signal and lose peak height), else the 100 Hz record. The
lead-II delineation (100 Hz indices) is mapped to the signal's rate.

Per beat j (indices at the signal's rate)
-----------------------------------------
global QRS  onset/offset from ALL 12 leads: spatial velocity
            v = sqrt(sum_l (dx_l/dt)^2), 20 ms moving average; walking out
            from the v peak within 25 ms of the delineated R, the complex ends
            where v stays below 10% of its peak for 20 ms. Search window
            R − 150 ms .. R + 200 ms. Parameters chosen on a fold-9 tune set
            of 200 records DISJOINT from the 300 validation records
            (frac 0.10, smoothing 20 ms, gap 20 ms).
QRS_dur     median over beats of (global offset − onset); >= 2 beats needed.
baseline    mean over the PR segment [P offset, QRS onset); without a PR
            segment the 20 ms before QRS onset ("pre-QRS baseline").
R_amp       max(0, max(x[QRS]) − baseline): the tallest positive deflection
            (R or R').
S_amp       max(0, baseline − min(x[QRS])): the DEEPEST NEGATIVE deflection,
            Q, S or QS, as used by Sokolow-Lyon and Cornell (and 12SL Max_S).
            QRS window = global onset..offset, else the lead-II delineation.
            0 means "no deflection of that polarity", which is a measurement.
            NOT MEASURABLE (None, never 0): the extremum lies on the window
            edge and the signal keeps going beyond it (the wave is cut off),
            in more than half of the beats, or fewer than 2 beats.
ST_J60      x[J + 60 ms] − baseline, J = lead-II QRS offset. Not measured if
            J + 60 ms is at/after the T peak or outside the record.
T_pol       over [T onset, T offset): pos = max(x − baseline), neg = min(...):
            upright   pos >= 0.1 mV and neg > −0.1 mV
            inverted  neg <= −0.1 mV and pos < 0.1 mV
            biphasic  both beyond ±0.1 mV
            flat      both within ±0.1 mV
Per lead: median over beats (T polarity: the most frequent category).
A feature is only reported (and only shown in the prompt) if it was measured.

Thresholds and sources
----------------------
- ST elevation: >= 0.1 mV in all leads except V2–V3; in V2–V3 >= 0.2 mV
  (men >= 40 y), >= 0.25 mV (men < 40 y), >= 0.15 mV (women).
  ST depression: <= −0.05 mV.
  Source: Thygesen K, et al. Fourth Universal Definition of Myocardial
  Infarction (2018). Circulation 2018;138:e618–e651 (Table: ECG
  manifestations of acute myocardial ischaemia); same thresholds in Wagner GS,
  et al. AHA/ACCF/HRS Recommendations for the Standardization and
  Interpretation of the ECG, Part VI: Acute Ischemia/Infarction. Circulation
  2009;119:e262–e270.
  DEVIATION: those criteria are defined AT the J point and require two
  contiguous leads and a NEW change; we measure at J + 60 ms (requested
  design: at 100 Hz the delineated J point is uncertain by 10–20 ms and often
  still on the QRS downstroke) and flag single leads. A flag is therefore
  "meets the amplitude threshold in this lead", not a diagnosis.
- T-wave inversion: >= 0.1 mV deep (the "> 1 mm" T inversion of the Fourth
  Universal Definition, above). An inverted T in aVR is expected in normal
  ECGs (Rautaharju PM, et al. AHA/ACCF/HRS Recommendations ..., Part IV: The
  ST Segment, T and U Waves, and the QT Interval. Circulation
  2009;119:e241–e250).
- QRS duration: >= 120 ms prolonged (required for complete LBBB/RBBB);
  110–119 ms borderline (incomplete BBB / nonspecific IVCD range).
  Source: Surawicz B, et al. AHA/ACCF/HRS Recommendations ..., Part III:
  Intraventricular Conduction Disturbances. Circulation 2009;119:e235–e240.
- Voltage criteria for LVH:
  Sokolow–Lyon: S(V1) + max(R(V5), R(V6)) >= 3.5 mV. Sokolow M, Lyon TP. Am
  Heart J 1949;37:161–186.
  Cornell voltage: R(aVL) + S(V3) > 2.8 mV (men), > 2.0 mV (women). Casale PN,
  et al. J Am Coll Cardiol 1985;6:572–580.
  Both reviewed in Hancock EW, et al. AHA/ACCF/HRS Recommendations ...,
  Part V: ECG Changes Associated With Cardiac Chamber Hypertrophy.
  Circulation 2009;119:e251–e261.
  Voltage criteria alone have limited accuracy (Part V); a flag here says
  only that the measured voltage meets the criterion.

Not measured (so no claim about them can be supported): Q waves (10 ms
resolution is too coarse for the 20–30 ms Q-wave duration criteria), RVH
criteria, axis, intervals other than QRS, rhythm.

Uncertainty
-----------
Uncertainty is flagged per feature (ST, R/S amplitude, T polarity) in each
lead: all three if the record's delineation quality is "partial", fewer than
2 beats were delineated, or > 30% of beats had no PR segment (pre-QRS
baseline); ST and R/S if > 30% of beats needed the QRS-from-R fallbacks
F1/F2; T polarity if > 30% needed the T-boundary fallbacks F3/F4; ST also if
fewer than 2 beats gave a J+60 value. Known bias (fold-9 reference
check, results_term/segments/): in genuinely wide QRS the NeuroKit QRS is a
median 50 ms SHORTER than the GE 12SL QRS (rule Q1 caps each side at
R ± 120 ms), so QRS_dur underestimates wide QRS and terminal S waves can be
cut; the record-level QRS note says so. Failed delineation: no features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
from scipy.ndimage import uniform_filter1d

from configs.config_1d import LEAD_NAMES
from src_ecg_1d.segments.delineation import FIDUCIALS, Delineation

MS_PER_SAMPLE = 10
J_OFFSET_SAMPLES = 6                    # 60 ms
ST_ELEV_MV, ST_DEPR_MV = 0.10, -0.05
T_MV = 0.10
QRS_PROLONGED_MS, QRS_BORDERLINE_MS = 120, 110
SOKOLOW_MV = 3.5
CORNELL_MV = {"male": 2.8, "female": 2.0}
UNCERTAIN_FRAC = 0.30
FEATURES_VERSION = 2
# global QRS (spatial velocity); tuned on a fold-9 set disjoint from the validation records
QRS_V_FRAC, QRS_V_SMOOTH_MS, QRS_V_GAP_MS = 0.10, 20, 20
QRS_SEARCH_PRE_MS, QRS_SEARCH_POST_MS, QRS_PEAK_TOL_MS = 150, 200, 50
# Reliability rule (fixed before the validation run): a threshold decision whose %
# agreement with EITHER PTB-XL+ reference (12SL, Uni-G; same measurement point,
# i.e. ST J+60 against Uni-G's interpolated J+60) on the 300 fold-9 validation
# records is below 90% is listed here and always shown as UNCERTAIN
# (results_term/features/validation.md). Keys: "qrs_duration", "qrs_borderline",
# "amplitude", "voltage", "st", "t_polarity", "t_flat".
# Applied 2026-12-28 from results_term/features/after/: QRS >= 110 ms agrees 88.7% with
# Uni-G (and >= 120 ms has sensitivity 0.57-0.65), flat T 89.3% with 12SL. Biphasic T
# passes on % agreement only because it is rare (kappa 0.18 / 0.40; the references
# agree with each other at kappa 0.30), so it is added beyond the rule.
UNRELIABLE: set = {"qrs_duration", "t_flat", "t_biphasic"}

_I = {k: m for m, k in enumerate(FIDUCIALS)}


def st_elevation_threshold(lead: str, sex: Optional[str], age: Optional[float]) -> float:
    """Fourth Universal Definition amplitude thresholds (see module docstring)."""
    if lead not in ("V2", "V3"):
        return ST_ELEV_MV
    if sex == "female":
        return 0.15
    if sex == "male" and age is not None and age < 40:
        return 0.25
    return 0.20                         # men >= 40 y, or sex unknown


@dataclass
class LeadFeatures:
    lead: str
    st_j60_mv: Optional[float]
    st_status: Optional[str]            # "elevated" | "depressed" | "within thresholds" | None
    st_elevation_threshold_mv: float
    r_amp_mv: Optional[float]
    s_amp_mv: Optional[float]
    t_polarity: Optional[str]           # "upright" | "inverted" | "biphasic" | "flat" | None
    n_beats: int
    st_uncertain: bool
    amp_uncertain: bool                 # R / S amplitudes
    t_uncertain: bool
    uncertain_reasons: List[str] = field(default_factory=list)

    @property
    def uncertain(self) -> bool:
        return self.st_uncertain or self.amp_uncertain or self.t_uncertain


@dataclass
class RecordFeatures:
    delineation_quality: str
    sex: Optional[str]
    age: Optional[float]
    qrs_duration_ms: Optional[float]
    qrs_status: Optional[str]           # "prolonged (>= 120 ms)" | "borderline (110-119 ms)" | "normal (< 110 ms)"
    qrs_uncertain: bool
    sokolow_lyon_mv: Optional[float]
    sokolow_lyon_met: Optional[bool]
    cornell_mv: Optional[float]
    cornell_threshold_mv: Optional[float]
    cornell_met: Optional[bool]
    voltage_uncertain: bool
    leads: List[LeadFeatures]
    notes: List[str] = field(default_factory=list)
    signal_fs: int = 100
    version: int = 1

    def lead(self, name: str) -> Optional[LeadFeatures]:
        return next((l for l in self.leads if l.lead == name), None)

    def to_dict(self) -> dict:
        return asdict(self)


def _t_category(pos: float, neg: float) -> str:
    if pos >= T_MV and neg <= -T_MV:
        return "biphasic"
    if pos >= T_MV:
        return "upright"
    if neg <= -T_MV:
        return "inverted"
    return "flat"


def _beat_points(b):
    g = lambda k: b[_I[k]]
    return {k: (None if np.isnan(g(k)) else int(g(k))) for k in FIDUCIALS}


def global_qrs(x: np.ndarray, fs: int, r_idx: int):
    """(onset, offset) of the QRS around R from the 12-lead spatial velocity, or None."""
    ms = lambda v: int(round(v * fs / 1000))
    v = np.sqrt((np.diff(x, axis=1) ** 2).sum(0))
    v = uniform_filter1d(v, max(1, ms(QRS_V_SMOOTH_MS)))
    a, b = r_idx - ms(QRS_SEARCH_PRE_MS), r_idx + ms(QRS_SEARCH_POST_MS)
    g, tol = max(1, ms(QRS_V_GAP_MS)), ms(QRS_PEAK_TOL_MS)
    if a < 0 or b >= len(v):
        return None
    w = v[a:b]
    c = r_idx - a
    lo, hi = max(0, c - tol), min(len(w), c + tol + 1)
    pk = lo + int(np.argmax(w[lo:hi]))
    thr = QRS_V_FRAC * w[pk]
    i = pk
    while i > g and not (w[i - g:i] < thr).all():
        i -= 1
    j = pk
    while j < len(w) - g and not (w[j:j + g] < thr).all():
        j += 1
    if i <= g or j >= len(w) - g:
        return None
    return a + i, a + j + 1                       # [onset, offset), offset exclusive


def _extreme(sig, on, off, kind):
    """Deflection of `kind` ("pos"/"neg") in sig[on:off] relative to 0 (baseline removed);
    None if the extremum is cut off at the window edge."""
    w = sig[on:off]
    i = int(np.argmax(w)) if kind == "pos" else int(np.argmin(w))
    beyond = (lambda a, b: a > b) if kind == "pos" else (lambda a, b: a < b)
    if (i == 0 and on > 0 and beyond(sig[on - 1], w[0])) or \
            (i == len(w) - 1 and off < len(sig) and beyond(sig[off], w[-1])):
        return None
    return max(0.0, float(w[i])) if kind == "pos" else max(0.0, -float(w[i]))


def measure_features(x: np.ndarray, d: Delineation, sex: Optional[str] = None, age: Optional[float] = None,
                     lead_names=LEAD_NAMES, x_hr: Optional[np.ndarray] = None) -> Optional[RecordFeatures]:
    """Per-lead measured features; None if delineation failed. x: 100 Hz record (12 x T);
    x_hr: the 500 Hz record, used for all measurements when given."""
    if d.quality == "failed" or len(d.boundaries) == 0:
        return None
    sig_all = np.asarray(x_hr if x_hr is not None else x, dtype=np.float64)
    fs = 500 if x_hr is not None else 100
    k = fs // 100                                  # delineation (100 Hz) -> signal index
    T = sig_all.shape[1]
    ms = lambda v: int(round(v * fs / 1000))
    flags = d.flags
    n_beats = len(d.boundaries)
    qrs_fb = np.asarray(flags.get("qrs_on_from_r", np.zeros(n_beats, bool))) | \
        np.asarray(flags.get("qrs_off_from_r", np.zeros(n_beats, bool)))
    t_fb = np.asarray(flags.get("t_on_from_j80", np.zeros(n_beats, bool))) | \
        np.asarray(flags.get("t_off_fallback", np.zeros(n_beats, bool)))

    beats = []
    for b in d.boundaries:
        p = _beat_points(b)
        beats.append({key: (None if v is None else min(v * k, T - 1)) for key, v in p.items()})
    starts_next = []
    for j in range(n_beats):
        nxt = beats[j + 1] if j + 1 < n_beats else None
        starts_next.append(T if nxt is None else min(v for v in (nxt["p_on"], nxt["qrs_on"], nxt["r"])
                                                     if v is not None))

    per_lead = {l: {"st": [], "st_beats": [], "r": [], "s": [], "t": [], "t_beats": [], "pre": [],
                    "qrs_beats": []} for l in range(sig_all.shape[0])}
    qrs_d = []
    for j, b in enumerate(beats):
        on, off = b["qrs_on"], b["qrs_off"]
        if on is None or off is None or off <= on:
            continue
        g = global_qrs(sig_all, fs, b["r"]) if b["r"] is not None else None
        if g is not None:
            qrs_d.append((g[1] - g[0]) * 1000 / fs)
        w_on, w_off = g if g is not None else (on, off + k)        # amplitude window [w_on, w_off)
        base_end = min(on, w_on)
        pre_qrs = not (b["p_off"] is not None and base_end - b["p_off"] >= k)
        for l in range(sig_all.shape[0]):
            if pre_qrs and base_end < ms(20):
                continue                    # QRS at the very start of the record: no baseline
            sig = sig_all[l]
            base = float(sig[base_end - ms(20):base_end].mean()) if pre_qrs else float(sig[b["p_off"]:base_end].mean())
            P = per_lead[l]
            P["pre"].append(pre_qrs)
            P["qrs_beats"].append(j)
            P["r"].append(_extreme(sig - base, w_on, w_off, "pos"))
            P["s"].append(_extreme(sig - base, w_on, w_off, "neg"))
            jx = off + ms(60)
            if jx < min(T, starts_next[j]) and (b["t_peak"] is None or jx < b["t_peak"]):
                P["st"].append(float(sig[jx]) - base)
                P["st_beats"].append(j)
            if b["t_on"] is not None and b["t_off"] is not None and b["t_off"] > b["t_on"]:
                seg = sig[b["t_on"]:min(b["t_off"], T)] - base
                if seg.size:
                    P["t"].append(_t_category(float(seg.max()), float(seg.min())))
                    P["t_beats"].append(j)

    def amp(vals):
        """Median over beats where the wave was measurable; None if it was cut off in
        more than half of the beats or fewer than 2 beats remain (never 0 for missing)."""
        ok = [v for v in vals if v is not None]
        return float(np.median(ok)) if len(ok) >= 2 and len(ok) * 2 > len(vals) else None

    partial = d.quality == "partial"
    leads = []
    for l, name in enumerate(lead_names):
        P = per_lead[l]
        common = []
        if partial:
            common.append("delineation quality partial")
        if len(P["qrs_beats"]) < 2:
            common.append("fewer than 2 delineated beats")
        if P["pre"] and np.mean(P["pre"]) > UNCERTAIN_FRAC:
            common.append("no PR segment in most beats (baseline = 20 ms before QRS onset)")
        qrs_bad = bool(P["qrs_beats"]) and qrs_fb[P["qrs_beats"]].mean() > UNCERTAIN_FRAC
        t_bad = bool(P["t_beats"]) and t_fb[P["t_beats"]].mean() > UNCERTAIN_FRAC
        reasons = list(common)
        if qrs_bad:
            reasons.append("QRS boundaries (J point) estimated from the R peak in > 30% of beats: ST, R, S uncertain")
        if t_bad:
            reasons.append("T-wave boundaries estimated in > 30% of beats: T polarity uncertain")
        if len(P["st"]) < 2:
            reasons.append("ST at J+60 ms measurable in fewer than 2 beats")
        st = float(np.median(P["st"])) if len(P["st"]) >= 1 else None
        thr = st_elevation_threshold(name, sex, age)
        st_status = None if st is None else ("elevated" if st >= thr else "depressed" if st <= ST_DEPR_MV
                                             else "within thresholds")
        if P["t"]:
            vals, cnt = np.unique(P["t"], return_counts=True)
            t_pol = str(vals[int(np.argmax(cnt))])
        else:
            t_pol = None
        t_unrel = (t_pol == "flat" and "t_flat" in UNRELIABLE) or (t_pol == "biphasic" and "t_biphasic" in UNRELIABLE)
        if t_unrel:
            reasons.append(f"{t_pol} T agrees < 90% (or kappa < 0.4) with PTB-XL+ reference measurements")
        r_amp, s_amp = amp(P["r"]), amp(P["s"])
        for wave, v in (("R", r_amp), ("Q/S", s_amp)):
            if v is None and P["qrs_beats"]:
                reasons.append(f"{wave} not measurable (cut off at the QRS window edge in most beats)")
        leads.append(LeadFeatures(
            lead=name, st_j60_mv=st, st_status=st_status, st_elevation_threshold_mv=thr,
            r_amp_mv=r_amp, s_amp_mv=s_amp,
            t_polarity=t_pol, n_beats=len(P["qrs_beats"]),
            st_uncertain=bool(common) or qrs_bad or len(P["st"]) < 2 or "st" in UNRELIABLE,
            amp_uncertain=bool(common) or qrs_bad or "amplitude" in UNRELIABLE,
            t_uncertain=bool(common) or t_bad or len(P["t"]) < 2 or "t_polarity" in UNRELIABLE or t_unrel,
            uncertain_reasons=reasons))

    qrs = float(np.median(qrs_d)) if len(qrs_d) >= 2 else None
    qrs_status = None if qrs is None else ("prolonged (>= 120 ms)" if qrs >= QRS_PROLONGED_MS else
                                           "borderline (110-119 ms)" if qrs >= QRS_BORDERLINE_MS else
                                           "normal (< 110 ms)")
    qrs_unc = partial or len(qrs_d) < max(2, n_beats // 2) or "qrs_duration" in UNRELIABLE

    by = {lf.lead: lf for lf in leads}

    def val(lead, attr):
        lf = by.get(lead)
        return None if lf is None else getattr(lf, attr)
    sok = cor = None
    sok_met = cor_met = None
    if None not in (val("V1", "s_amp_mv"), val("V5", "r_amp_mv"), val("V6", "r_amp_mv")):
        sok = val("V1", "s_amp_mv") + max(val("V5", "r_amp_mv"), val("V6", "r_amp_mv"))
        sok_met = sok >= SOKOLOW_MV
    cor_thr = CORNELL_MV.get(sex) if sex else None
    if None not in (val("aVL", "r_amp_mv"), val("V3", "s_amp_mv")):
        cor = val("aVL", "r_amp_mv") + val("V3", "s_amp_mv")
        cor_met = None if cor_thr is None else cor > cor_thr
    volt_unc = any(by[l].amp_uncertain for l in ("V1", "V3", "V5", "V6", "aVL") if l in by) or \
        "voltage" in UNRELIABLE

    notes = [f"QRS duration is measured from all 12 leads (onset to offset of the combined QRS, {fs} Hz).",
             "S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria.",
             "ST is measured at J + 60 ms in single leads; the published criteria use the J point and two "
             "contiguous leads."]
    return RecordFeatures(
        delineation_quality=d.quality, sex=sex, age=age, qrs_duration_ms=qrs, qrs_status=qrs_status,
        qrs_uncertain=bool(qrs_unc), sokolow_lyon_mv=sok, sokolow_lyon_met=sok_met, cornell_mv=cor,
        cornell_threshold_mv=cor_thr, cornell_met=cor_met, voltage_uncertain=bool(volt_unc), leads=leads,
        notes=notes, signal_fs=fs, version=FEATURES_VERSION)
