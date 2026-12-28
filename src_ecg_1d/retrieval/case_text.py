# src_ecg_1d/retrieval/case_text.py
#
# Evidence-only text embedded for case retrieval (CASE_TEXT_VERSION 2).
#
# Version 1 embedded contrastive.evidence.record_evidence_query(): every case
# summary began "MI (myocardial infarction) versus NORM (normal ECG). Towards
# MI over NORM: ...", so all summaries shared one template and carried the
# class names. Top-5 cosine similarities were 0.97-1.00 and retrieval mostly
# matched the predicted label, not the evidence.
#
# Version 2 embeds ONLY the evidence: the supporting / opposing cells shown in
# the prompt (lead, segment, signed share), the net share and cell counts, and
# the measured features that were actually measured. No class names, no
# labels, no prediction: those stay in CaseEntry metadata. The same function
# builds the query, so query and cases are embedded alike. Textbook retrieval
# keeps record_evidence_query() (passages are organised by class).

from __future__ import annotations

import re
from typing import List, Optional

from src_ecg_1d.contrastive.evidence import LEAD_LEVEL_LABEL, SEGMENT_LONG, RecordEvidence

CASE_TEXT_VERSION = 2
FORBIDDEN = re.compile(r"\b(?:NORM|MI|STTC|CD|HYP|normal ECG|myocardial|infarct\w*|hypertroph\w*|conduction "
                       r"disturbance|ST/T change)\b", re.I)


def _cell(c) -> str:
    where = SEGMENT_LONG[c.segment] if c.segment else ("whole lead" if c.region_label == LEAD_LEVEL_LABEL
                                                       else "undelineated samples")
    where = where.split(" (")[0]                     # "TP segment (baseline between beats)" -> "TP segment"
    return f"{where} in {c.lead} ({c.signed_share:+.2f})"


def _leads(features, pred) -> List[str]:
    return [lf.lead for lf in features.leads if pred(lf)]


def features_text(f) -> str:
    """Measured features that were actually measured; deviations listed by lead."""
    if f is None:
        return "Measured features: not available."
    out = []
    if f.qrs_duration_ms is not None:
        out.append(f"QRS duration {f.qrs_duration_ms:.0f} ms")
    if f.sokolow_lyon_mv is not None:
        out.append(f"Sokolow-Lyon voltage {f.sokolow_lyon_mv:.1f} mV")
    if f.cornell_mv is not None:
        out.append(f"Cornell voltage {f.cornell_mv:.1f} mV")
    for words, test in (("ST elevation", lambda l: l.st_status == "elevated"),
                        ("ST depression", lambda l: l.st_status == "depressed"),
                        ("T-wave inversion", lambda l: l.t_polarity == "inverted" and l.lead != "aVR"),
                        ("flat T wave", lambda l: l.t_polarity == "flat"),
                        ("biphasic T wave", lambda l: l.t_polarity == "biphasic")):
        leads = _leads(f, test)
        if leads:
            out.append(f"{words} in {', '.join(leads)}")
    return "Measured features: " + ("; ".join(out) if out else "none measured") + "."


def case_evidence_text(ev: RecordEvidence, features=None) -> str:
    """Evidence-only text for case retrieval (no class names, labels or prediction)."""
    parts = ["Attribution evidence."]
    parts.append("Supporting cells: " + ("; ".join(_cell(c) for c in ev.supporting) if ev.supporting else "none") + ".")
    parts.append("Opposing cells: " + ("; ".join(_cell(c) for c in ev.opposing) if ev.opposing else "none") + ".")
    parts.append(f"Net share {ev.total_net_share:+.2f}; {ev.n_supporting} supporting and {ev.n_opposing} opposing "
                 f"cells; delineation {ev.delineation_quality}.")
    parts.append(features_text(features))
    text = " ".join(parts)
    assert not FORBIDDEN.search(text), f"class name in case text: {FORBIDDEN.search(text).group(0)!r}"
    return text


def compact_cells(ev: RecordEvidence) -> list:
    """Every cell as [lead, segment or None, signed share] (stored, not embedded)."""
    return [[c.lead, c.segment, round(float(c.signed_share), 5)] for c in ev.cells]


def compact_features(f) -> Optional[dict]:
    if f is None:
        return None
    return {"qrs_ms": f.qrs_duration_ms, "sokolow_mv": f.sokolow_lyon_mv, "cornell_mv": f.cornell_mv,
            "leads": {lf.lead: [lf.st_j60_mv, lf.r_amp_mv, lf.s_amp_mv, lf.t_polarity] for lf in f.leads}}
