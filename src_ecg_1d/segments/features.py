# src_ecg_1d/segments/features.py
"""Measured waveform features from the lead-II delineation (Prompt 3).

These are MEASUREMENTS of the signal, independent of the classifier and of
ΔIG. They form an optional prompt block (Prompt 6 ablates it) and are the
only thing that may support a waveform claim such as "ST elevation in V2".

Input: the 100 Hz record x (12 x T, millivolts, as stored by PTB-XL; no
filtering) and its Delineation (segments/delineation.py: per-beat boundaries
AFTER validation and fallbacks, the same boundaries for all 12 leads).

Per beat j and lead l (all indices in 100 Hz samples, 1 sample = 10 ms)
-----------------------------------------------------------------------
baseline   mean of x over the PR segment [P offset, QRS onset). If the beat
           has no P offset or a PR segment shorter than 1 sample: mean of the
           20 ms before QRS onset, and the beat's baseline is marked
           uncertain ("pre-QRS baseline").
ST_J60     x[J + 60 ms] − baseline, J = QRS offset (J point). Not measured if
           J + 60 ms is at/after the T peak (fast rates) or outside the record.
QRS_dur    (QRS offset − QRS onset) * 10 ms. The same for all leads (one set
           of boundaries), so it is reported once per record.
R_amp      max(0, max(x[QRS]) − baseline)
S_amp      max(0, baseline − min(x[QRS] after the R maximum)); for a QS-type
           complex (max <= baseline) the depth of the whole complex.
T_pol      over [T onset, T offset): pos = max(x − baseline), neg = min(...):
           upright   pos >= 0.1 mV and neg > −0.1 mV
           inverted  neg <= −0.1 mV and pos < 0.1 mV
           biphasic  both beyond ±0.1 mV
           flat      both within ±0.1 mV
Per lead: median over beats (T polarity: the most frequent category).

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


def measure_features(x: np.ndarray, d: Delineation, sex: Optional[str] = None, age: Optional[float] = None,
                     lead_names=LEAD_NAMES) -> Optional[RecordFeatures]:
    """Per-lead measured features; None if delineation failed."""
    if d.quality == "failed" or len(d.boundaries) == 0:
        return None
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[1]
    flags = d.flags
    n_beats = len(d.boundaries)
    qrs_fb = np.asarray(flags.get("qrs_on_from_r", np.zeros(n_beats, bool))) | \
        np.asarray(flags.get("qrs_off_from_r", np.zeros(n_beats, bool)))
    t_fb = np.asarray(flags.get("t_on_from_j80", np.zeros(n_beats, bool))) | \
        np.asarray(flags.get("t_off_fallback", np.zeros(n_beats, bool)))

    beats = [_beat_points(b) for b in d.boundaries]
    starts_next = []
    for j in range(n_beats):
        nxt = beats[j + 1] if j + 1 < n_beats else None
        starts_next.append(T if nxt is None else min(v for v in (nxt["p_on"], nxt["qrs_on"]) if v is not None))

    per_lead = {l: {"st": [], "st_beats": [], "r": [], "s": [], "t": [], "t_beats": [], "pre": [], "qrs_beats": []}
                for l in range(x.shape[0])}
    qrs_d = []
    for j, b in enumerate(beats):
        on, off = b["qrs_on"], b["qrs_off"]
        if on is None or off is None or off <= on:
            continue
        qrs_d.append((off - on) * MS_PER_SAMPLE)
        pre_qrs = not (b["p_off"] is not None and on - b["p_off"] >= 1)
        for l in range(x.shape[0]):
            if pre_qrs and on < 1:
                continue                    # QRS at the very start of the record: no baseline
            sig = x[l]
            base = float(sig[max(on - 2, 0):on].mean()) if pre_qrs else float(sig[b["p_off"]:on].mean())
            P = per_lead[l]
            P["pre"].append(pre_qrs)
            P["qrs_beats"].append(j)
            w = sig[on:off + 1]
            im = int(np.argmax(w))
            P["r"].append(max(0.0, float(w[im]) - base))
            tail = w[im:] if w[im] > base else w
            P["s"].append(max(0.0, base - float(tail.min())))
            jx = off + J_OFFSET_SAMPLES
            if jx < min(T, starts_next[j]) and (b["t_peak"] is None or jx < b["t_peak"]):
                P["st"].append(float(sig[jx]) - base)
                P["st_beats"].append(j)
            if b["t_on"] is not None and b["t_off"] is not None and b["t_off"] > b["t_on"]:
                seg = sig[b["t_on"]:min(b["t_off"], T)] - base
                if seg.size:
                    P["t"].append(_t_category(float(seg.max()), float(seg.min())))
                    P["t_beats"].append(j)

    partial = d.quality == "partial"
    leads = []
    for l, name in enumerate(lead_names):
        P = per_lead[l]
        common, reasons = [], []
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
        st = float(np.median(P["st"])) if P["st"] else None
        thr = st_elevation_threshold(name, sex, age)
        st_status = None if st is None else ("elevated" if st >= thr else "depressed" if st <= ST_DEPR_MV
                                             else "within thresholds")
        if P["t"]:
            vals, cnt = np.unique(P["t"], return_counts=True)
            t_pol = str(vals[int(np.argmax(cnt))])
        else:
            t_pol = None
        leads.append(LeadFeatures(
            lead=name, st_j60_mv=st, st_status=st_status, st_elevation_threshold_mv=thr,
            r_amp_mv=float(np.median(P["r"])) if P["r"] else None,
            s_amp_mv=float(np.median(P["s"])) if P["s"] else None,
            t_polarity=t_pol, n_beats=len(P["qrs_beats"]),
            st_uncertain=bool(common) or qrs_bad or len(P["st"]) < 2,
            amp_uncertain=bool(common) or qrs_bad,
            t_uncertain=bool(common) or t_bad or len(P["t"]) < 2,
            uncertain_reasons=reasons))

    qrs = float(np.median(qrs_d)) if qrs_d else None
    qrs_status = None if qrs is None else ("prolonged (>= 120 ms)" if qrs >= QRS_PROLONGED_MS else
                                           "borderline (110-119 ms)" if qrs >= QRS_BORDERLINE_MS else
                                           "normal (< 110 ms)")
    qrs_unc = partial or (qrs_fb.mean() > UNCERTAIN_FRAC if n_beats else True)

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
    volt_unc = any(by[l].amp_uncertain for l in ("V1", "V3", "V5", "V6", "aVL") if l in by)

    notes = ["QRS duration and boundaries come from lead II and are the same for all leads; at 100 Hz "
             "they are resolved to 10 ms.",
             "In genuinely wide QRS the delineated QRS is often shorter than the true QRS (boundaries capped "
             "at R +/- 120 ms), so a wide QRS can be underestimated and terminal S waves cut.",
             "ST is measured at J + 60 ms in single leads; the published criteria use the J point and two "
             "contiguous leads."]
    return RecordFeatures(
        delineation_quality=d.quality, sex=sex, age=age, qrs_duration_ms=qrs, qrs_status=qrs_status,
        qrs_uncertain=bool(qrs_unc), sokolow_lyon_mv=sok, sokolow_lyon_met=sok_met, cornell_mv=cor,
        cornell_threshold_mv=cor_thr, cornell_met=cor_met, voltage_uncertain=bool(volt_unc), leads=leads,
        notes=notes)
