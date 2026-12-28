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
    leads: Set[str] = None          # leads named in the finding's own clause (None = none named there)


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
            # case-insensitive: "Lead I" at the start of a sentence was missed, so a claim
            # about lead I was checked against all leads combined (rag_dev_v2, record 3433)
            if not re.search(r"\bleads?\b|,\s*I\b|\bI\s*,|\bI\s+and\b|\band\s+I\b", ctx, re.I):
                continue
        out.add(tok)
    return {l for l in out if l in LEAD_NAMES}


def extract_segments(text: str) -> Set[str]:
    t = _strip_classes(_strip_tags(text))
    return {name for name, rx in _SEGMENT_PATTERNS if rx.search(t)}


_COUNT_BEFORE = re.compile(r"\bcells?\s+(?:\w+\s+){0,4}$", re.I)


def extract_direction(text: str, pred: str, contrast: str) -> Optional[str]:
    """"supports" (towards pred over contrast), "opposes", "mixed" or None.

    Recognised: "towards / favouring / supporting X over / rather than / versus Y" and
    "towards / for X, not (for) Y". A phrase that only counts cells ("3 cells supporting X
    over Y", "no cells meeting the threshold to support Y over X") states no direction.
    """
    t = _strip_tags(text)
    names = "|".join(CLASS_NAMES)
    rx = re.compile(rf"(?:towards?|favou?r\w*|support\w*|argu\w*\s+for|for)\s+(?:the\s+)?(?:class\s+)?"
                    rf"\(?({names})\)?(?:\s+(?:rather\s+than|over|versus|vs\.?)|,?\s+not(?:\s+for|\s+towards?)?)"
                    rf"\s+(?:the\s+)?\(?({names})\)?")
    seen = set()
    for m in rx.finditer(t):
        if _COUNT_BEFORE.search(t[max(0, m.start() - 40):m.start()]):
            continue
        x, y = m.group(1), m.group(2)
        if (x, y) == (pred, contrast):
            seen.add("supports")
        elif (x, y) == (contrast, pred):
            seen.add("opposes")
    if len(seen) == 1:
        return seen.pop()
    return "mixed" if seen else None


_CLAUSE_SPLIT = re.compile(r";|\bwhile\b|\bwhereas\b|\bbut\b|\bexcept\b|\bhowever\b", re.I)
_POST_NEG = re.compile(r"^\W*(?:\w+\W+){0,3}?(?:(?:is|are|was|were)\s+)?(?:not|no)\s+(?:\w+\s+)?"
                       r"(?:met|present|seen|reached|fulfilled|satisfied|observed|measured|shown)\b|"
                       r"^\W*(?:\w+\W+){0,3}?(?:absent|not met)\b", re.I)


def extract_findings(text: str) -> List[Finding]:
    """Waveform findings with negation ("no ST elevation", "criteria are not met") and the
    leads named in the finding's own clause (clauses split at ; while whereas but except however)."""
    t = _strip_tags(text)
    clauses, pos = [], 0
    for m in _CLAUSE_SPLIT.finditer(t):
        clauses.append((pos, m.start()))
        pos = m.end()
    clauses.append((pos, len(t)))
    out = []
    for kind, rx in _FINDINGS.items():
        for m in rx.finditer(t):
            a, b = next((c for c in clauses if c[0] <= m.start() < c[1]), (0, len(t)))
            before = t[max(a, m.start() - 40):m.start()]
            before = re.split(r"[:,]", before)[-1]
            after = t[m.end():min(b, m.end() + 40)]
            neg = bool(re.search(_NEG, before, re.I)) or bool(_POST_NEG.search(after))
            leads = extract_leads(t[a:b]) or None
            out.append(Finding(kind, neg, leads))
            break
    return out


def _mentions(text: str):
    """Ordered (start, end, kind, value) for lead and segment mentions."""
    t = _strip_classes(_strip_tags(text))
    out = []
    for m in _RANGE_RE.finditer(t):
        lo, hi = sorted((int(m.group(1)), int(m.group(2))))
        out += [(m.start(), m.end(), "lead", f"V{i}") for i in range(lo, hi + 1)]
    masked = _RANGE_RE.sub(lambda m: " " * len(m.group(0)), t)
    for m in _LEAD_RE.finditer(masked):
        if m.group(0) in extract_leads(masked[max(0, m.start() - 12):m.end() + 12]) or m.group(0) != "I":
            out.append((m.start(), m.end(), "lead", m.group(0)))
    for name, rx in _SEGMENT_PATTERNS:
        out += [(m.start(), m.end(), "seg", name) for m in rx.finditer(masked)]
    return sorted(out)


def extract_cells(text: str):
    """Pair each named lead with its nearest segment mention (by character distance).

    "lead II QRS complex, lead aVR T wave" -> {(II, QRS), (aVR, T)};
    "QRS complex in V2, V3" -> {(V2, QRS), (V3, QRS)}.
    Returns (pairs, leads_without_segment, segments_without_lead).
    """
    ms = _mentions(text)
    segs = [m for m in ms if m[2] == "seg"]
    leads = [m for m in ms if m[2] == "lead"]
    pairs, used = set(), set()
    if not segs:
        return pairs, {l[3] for l in leads}, set()
    for l in leads:
        def dist(s):
            return l[0] - s[1] if s[1] <= l[0] else s[0] - l[1]
        best = min(segs, key=dist)
        pairs.add((l[3], best[3]))
        used.add(best)
    return pairs, set(), {s[3] for s in segs if s not in used} if leads else {s[3] for s in segs}


# ---------------------------------------------------------------- multi-label framing
CLASS_RX = {
    "NORM": r"(?:\bNORM\b|\bnormal\s+ECG\b)",
    "MI": r"(?:\bMI\b|\bmyocardial\s+infarction\b)",
    "STTC": r"(?:\bSTTC\b|\bST/T[- ]changes?\b)",
    "CD": r"(?:\bCD\b|\bconduction\s+disturbances?\b)",
    "HYP": r"(?:\bHYP\b|\bhypertroph\w*)",
}
_REJ_VERB = r"(?:rul\w*\s+out|reject\w*|exclud\w*|dismiss\w*|discard\w*|eliminat\w*)"
_GAP3 = r"(?:(?!(?:not|why|that|but)\b)\w+\W+){0,3}?"     # up to 3 words, not across "not why ..."
_ART = r"(?:the\s+)?(?:possibility\s+of\s+)?(?:class\s+)?\(?"
# "... not why HYP was rejected", "this does not mean HYP was ruled out", "never ruled out"
_GUARD = re.compile(r"\b(?:not\s+(?:why|that|because)|does\s*n[o']t\s+mean|do\s*n[o']t\s+mean|never|nor|"
                    r"without\s+implying)\W*(?:\w+\W+){0,3}$", re.I)
_MARGIN = re.compile(r"\bdecision\s+margins?\b|\bmargin\s+of\s+(?:the\s+)?decision\b", re.I)


def rejected_classes(text: str, classes, pred: str) -> List[str]:
    """Classes (from `classes`) that the sentence frames as rejected, ruled out, excluded or
    not predicted ("HYP was ruled out", "predicted MI rather than HYP", "chose MI over HYP",
    "the model did not predict HYP", "HYP lost"). "pushed the model towards MI over/rather than
    HYP" is attribution wording and is not rejection; negated rejection ("HYP was not ruled
    out") is not rejection."""
    t = _strip_tags(text)
    out = []
    for y in classes:
        Y = CLASS_RX.get(y, re.escape(y))
        pats = [
            rf"(?<!\bnot\s)(?<!n't\s){_REJ_VERB}\s+{_ART}{Y}",
            rf"{Y}\)?\W+{_GAP3}(?:was|is|were|are|been|being)\s+(?:also\s+|therefore\s+|effectively\s+|"
            rf"thus\s+)?{_REJ_VERB}",
            rf"{Y}\)?\W+{_GAP3}(?:was|is|were|are)\s+not\s+(?:the\s+)?(?:predict\w*|chos\w*|select\w*|called)\b"
            rf"(?!\s+(?:positive|class|label))",
            rf"(?:chose|chosen|choose|chooses|select\w*|prefer\w*|pick\w*|decid\w*|predict\w*)\s+(?:\S+\s+){{0,4}}?"
            rf"(?:over|against|rather\s+than|instead\s+of)\s+{_ART}{Y}",
            rf"(?:did\s+not|does\s+not|didn't|doesn't)\s+(?:predict|choose|select|call)\s+{_ART}{Y}",
            rf"{Y}\)?\W+(?:\w+\s+){{0,2}}?(?:lost|loses|losing)\b",
            rf"\blos(?:er|ing\s+class)\b[^.]{{0,20}}{Y}",
        ]
        if any(not _GUARD.search(t[max(0, m.start() - 40):m.start()])
               for p in pats for m in re.finditer(p, t, re.I)):
            out.append(y)
            continue
        # bare "rather than / instead of Y" outside the attribution phrase "towards X rather than Y"
        for m in re.finditer(rf"(?:rather\s+than|instead\s+of)\s+{_ART}{Y}", t, re.I):
            if not re.search(rf"towards?\s+(?:the\s+)?(?:class\s+)?\(?{CLASS_RX.get(pred, pred)}\)?\s*$",
                             t[max(0, m.start() - 60):m.start()], re.I):
                out.append(y)
                break
    return out


def mentions_decision_margin(text: str) -> bool:
    return bool(_MARGIN.search(_strip_tags(text)))
