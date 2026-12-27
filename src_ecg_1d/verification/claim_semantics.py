# src_ecg_1d/verification/claim_semantics.py
#
# Rule-based reading of one claim sentence, shared by checks 3 and 4:
#   leads      "V1-V3", "V1–V3", "V1 to V3" are expanded; I, II, III, aVR,
#              aVL, aVF, V1..V6.
#   segments   P, PR, QRS, ST, T, TP (class names such as "STTC" / "ST/T
#              change" are removed first, so they are not read as segments).
#   direction  "towards X over Y" / "favour(s/ing) X over Y" with X, Y class
#              names: "supports" if (X, Y) = (pred, contrast), "opposes" if
#              (contrast, pred), else None.
#   findings   waveform findings (ST elevation / depression, T inversion /
#              flat T, prolonged QRS / bundle branch block, LVH voltage,
#              Q waves), each with a negation flag ("no ST elevation").

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Set

from configs.config_1d import CLASS_NAMES, LEAD_NAMES

_LEAD_TOKEN = r"(?:I{1,3}|aVR|aVL|aVF|V[1-6])"
_LEAD_RE = re.compile(rf"(?<![A-Za-z0-9]){_LEAD_TOKEN}(?![A-Za-z0-9])")
_RANGE_RE = re.compile(r"\bV([1-6])\s*(?:-|–|—|to|through)\s*V?([1-6])\b")
_CLASS_PHRASES = re.compile(r"\bSTTC\b|ST/T[- ]changes?|ST/T|ST-T|\(STTC\)", re.I)

_SEGMENT_PATTERNS = [
    ("QRS", re.compile(r"\bQRS\b", re.I)),
    ("ST", re.compile(r"\bST(?:[- ]segments?)?\b(?![/-]T)")),
    ("PR", re.compile(r"\bPR(?:[- ](?:segment|interval)s?)?\b")),
    ("TP", re.compile(r"\bTP(?:[- ]segments?)?\b")),
    ("P", re.compile(r"\bP[- ]?waves?\b", re.I)),
    ("T", re.compile(r"\bT[- ]?waves?\b|\bT[- ]inversion\b|\binverted T\b", re.I)),
]

_NEG = r"(?:\bno\b|\bnot\b|\bwithout\b|\babsen[tc]e?\b|\bnor\b|\bneither\b|\bdoes not\b|\bdid not\b|\bdo not\b|\bnone\b)"
_FINDINGS = {
    "st_elevation": re.compile(r"\bST(?:[- ]segment)?\s+elevat\w*|\belevat\w*\s+(?:of\s+the\s+)?ST\b|\bSTEMI\b", re.I),
    "st_depression": re.compile(r"\bST(?:[- ]segment)?\s+depress\w*|\bdepress\w*\s+(?:of\s+the\s+)?ST\b", re.I),
    "t_inversion": re.compile(r"\bT[- ]?waves?\s+inver\w*|\binvert\w*\s+T\b|\bT[- ]inversion\b|\bT[- ]wave\s+is\s+inverted\b", re.I),
    "t_flat": re.compile(r"\bflat\w*\s+T\b|\bT[- ]?waves?\s+(?:is\s+|are\s+)?flat\w*", re.I),
    "qrs_prolonged": re.compile(r"\b(?:wide|broad|prolonged|widen\w*)\s+QRS\b|\bQRS\s+(?:is\s+|was\s+)?(?:widen\w*|prolong\w*|wide|broad)\b|\bbundle[- ]branch block\b|\b[LR]BBB\b", re.I),
    "lvh_voltage": re.compile(r"\bvoltage criteri\w*|\bhigh voltage\b|\bincreased voltage\b|\bSokolow\b|\bCornell\b|\bLVH\b", re.I),
    "q_waves": re.compile(r"\bQ[- ]?waves?\b|\bQS complex", re.I),
}


@dataclass
class Finding:
    kind: str
    negated: bool


def _strip_classes(text: str) -> str:
    return _CLASS_PHRASES.sub(" ", text)


def _strip_tags(text: str) -> str:
    return re.sub(r"\[[^\]]*\]", " ", text)


def extract_leads(text: str) -> Set[str]:
    t = _strip_tags(text)
    out = set()
    for a, b in _RANGE_RE.findall(t):
        lo, hi = sorted((int(a), int(b)))
        out |= {f"V{i}" for i in range(lo, hi + 1)}
    t = _RANGE_RE.sub(" ", t)
    for m in _LEAD_RE.finditer(t):
        tok = m.group(0)
        if tok == "I":
            # "I" only as a lead in lead context, not the pronoun
            ctx = t[max(0, m.start() - 12):m.end() + 12]
            if not re.search(r"\bleads?\b|,\s*I\b|\bI\s*,|\bI\s+and\b|\band\s+I\b", ctx):
                continue
        out.add(tok)
    return {l for l in out if l in LEAD_NAMES}


def extract_segments(text: str) -> Set[str]:
    t = _strip_classes(_strip_tags(text))
    return {name for name, rx in _SEGMENT_PATTERNS if rx.search(t)}


def extract_direction(text: str, pred: str, contrast: str) -> Optional[str]:
    t = _strip_tags(text)
    names = "|".join(CLASS_NAMES)
    rx = re.compile(rf"(?:towards?|favou?r\w*|support\w*)\s+(?:the\s+)?(?:class\s+)?\(?({names})\)?\s+"
                    rf"(?:rather\s+than|over|versus|vs\.?)\s+(?:the\s+)?\(?({names})\)?")
    seen = set()
    for x, y in rx.findall(t):
        if (x, y) == (pred, contrast):
            seen.add("supports")
        elif (x, y) == (contrast, pred):
            seen.add("opposes")
    if len(seen) == 1:
        return seen.pop()
    return "mixed" if seen else None


def extract_findings(text: str) -> List[Finding]:
    t = _strip_tags(text)
    out = []
    for kind, rx in _FINDINGS.items():
        for m in rx.finditer(t):
            before = t[max(0, m.start() - 40):m.start()]
            # negation in the same clause, shortly before the finding
            clause = re.split(r"[;:,]|\bbut\b|\bwhile\b|\bwhereas\b", before)[-1]
            out.append(Finding(kind, bool(re.search(_NEG, clause, re.I))))
            break
    return out
