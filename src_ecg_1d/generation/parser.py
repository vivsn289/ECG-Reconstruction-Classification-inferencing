# src_ecg_1d/generation/parser.py
#
# Layer 4: parse tagged LLM output into claims (one per sentence).
#
# Tags: P1 (prediction), E0 (evidence status), E1.. (cells), M1.. (measured
# features), T1.. (textbook), C1.. (cases), and [UNSUPPORTED].
#
# Sentences are split at . ! ? FOLLOWED BY WHITESPACE (or end of line), so
# decimals such as "+0.064" or "0.12 mV" stay inside their sentence. A
# fragment consisting only of tags (e.g. "... NORM. [E1]") is attached to
# the preceding sentence. Markdown headings and short label lines
# ("Summary", "**Attribution evidence:**") and untagged lines ending in ":"
# (list headers) are headings, not claims. Tag
# ranges such as [M2-M13] are expanded.
#
# Claim kinds (classify_claim): "substantive" = about THIS record (its
# prediction, attribution evidence or measurements); "meta" = about the
# references or the report itself ("The retrieved passages describe the
# criteria for MI [T1]", "This explanation is based on ..."). Meta claims are
# flagged, excluded from claim counts and counted per record. A sentence that
# cites a P/E/M tag, or ties a passage or case to a named lead, segment or
# finding of this record, is substantive.

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

TAG_RE = re.compile(r"\b([PETCM]\d+)\b")
_ITEM = r"[PETCM]\d+(?:\s*[-–]\s*[PETCM]?\d+)?"
_GROUP_RE = re.compile(rf"\[\s*({_ITEM}(?:\s*[,;]\s*{_ITEM})*)\s*\]")
_RANGE_ITEM = re.compile(r"([PETCM])(\d+)\s*[-–]\s*[PETCM]?(\d+)")
SECTION_HEADINGS = ("summary", "attribution evidence", "measured findings", "reference context",
                    "limitations and confidence")
_UNSUPPORTED_RE = re.compile(r"\[UNSUPPORTED\]", re.I)
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=\S)")
_LEAD_RE = re.compile(r"\b(I{1,3}|aVR|aVL|aVF|V[1-6])\b")

_CLINICAL_KEYWORDS = [
    "elevation", "depression", "inversion", "inverted", "qrs", "st segment", "st-segment", "p wave", "p-wave",
    "pr segment", "t wave", "t-wave", "lead", "morphology", "arrhythmia", "hypertrophy", "conduction",
    "infarction", "ischemi", "ischaemi", "axis", "bundle branch", "block", "voltage", "q wave", "q-wave",
    "norm", "sttc", "hyp", " mi ", " cd ", "probability", "pushed the model",
]


@dataclass
class ParsedClaim:
    claim_text: str
    tag_ids: List[str] = field(default_factory=list)
    is_unsupported: bool = False
    position: Tuple[int, int] = (0, 0)
    kind: str = "substantive"          # "substantive" | "meta" (classify_claim)
    meta_reason: str = ""


_REF_SUBJECT = re.compile(
    r"\b(?:textbook|passages?|references?|reference\s+(?:material|context)|retrieved|similar\s+(?:training(?:-set)?\s+)?"
    r"cases?|training(?:-set)?\s+cases?|cases?\s+C\d|guidelines?|literature|sources?)\b", re.I)
_REPORT = re.compile(
    r"^(?:\W*)(?:this|the)\s+(?:report|explanation|summary|analysis|section|response|text)\b|\b(?:as\s+(?:noted|stated|"
    r"described|shown)\s+(?:above|below))\b|^(?:\W*)(?:the\s+following|below|above)\b|^\W*in\s+(?:summary|conclusion)\W*$",
    re.I)
_LINK = re.compile(
    r"\b(?:this|the\s+present|the\s+current)\s+(?:record|ecg|tracing|patient)(?:'s)?\b|\bhere\b|\blike\s+this\b|"
    r"\bas\s+in\s+this\b|\bsame\s+(?:leads?|segments?|pattern|cells?|findings?|evidence)\b|\bmatch\w*\b|\bmirror\w*\b|"
    r"\bresembl\w*\b|\bconsistent\s+with\s+(?:this|the\s+measured|the\s+attribution)\b|\bapplies\s+to\b|\bbears?\s+on\b",
    re.I)
_CONCRETE = re.compile(r"\b(?:I{1,3}|aVR|aVL|aVF|V[1-6])\b|\bQRS\b|\bST\b|\bT[- ]?waves?\b|\bP[- ]?waves?\b|\bmV\b|"
                       r"\bms\b|\bSokolow\b|\bCornell\b|\b\d+\.\d+\b")


def classify_claim(text: str, tag_ids: List[str]) -> Tuple[str, str]:
    """("substantive" | "meta", reason). See module docstring."""
    record_tags = [t for t in tag_ids if t[0] in "PEM"]
    ref_tags = [t for t in tag_ids if t[0] in "TC"]
    if record_tags:
        return "substantive", ""
    tied = bool(_LINK.search(text)) and bool(_CONCRETE.search(re.sub(r"\[[^\]]*\]", " ", text)))
    if ref_tags:
        return ("substantive", "") if tied else ("meta", "cites only references, not tied to this record's evidence")
    if _REPORT.search(text):
        return "meta", "about the report itself"
    if _REF_SUBJECT.search(text) and not tied:
        return "meta", "about the references, not tied to this record's evidence"
    return "substantive", ""


@dataclass
class ParsedResponse:
    raw_text: str
    claims: List[ParsedClaim]
    untagged_sentences: List[str]
    headings: List[str] = field(default_factory=list)


def _is_heading(line: str) -> bool:
    s = line.strip()
    if s.startswith("#"):
        return True
    core = s.strip("*_ ").rstrip(":").strip("*_ ")
    if _GROUP_RE.search(s) or _UNSUPPORTED_RE.search(s):
        return False
    if core.lower().startswith(SECTION_HEADINGS) and not re.search(r"[.!?]$", core):
        return True
    if s.rstrip("*_ ").endswith(":"):              # list header "Cells pushing the model towards X over Y:"
        return True                                # (set A: 889); never tagged, never a claim on its own
    return bool(core) and len(core.split()) <= 6 and not re.search(r"[.!?]$", core)


def extract_tag_ids(text: str) -> List[str]:
    out: List[str] = []
    for group in _GROUP_RE.findall(text):
        for t in re.split(r"[,;]", group):
            t = t.strip()
            m = _RANGE_ITEM.fullmatch(t)
            items = [f"{m.group(1)}{i}" for i in range(int(m.group(2)), int(m.group(3)) + 1)] if m else [t]
            for t in items:
                if t and t not in out:
                    out.append(t)
    return out


def has_clinical_content(sentence: str) -> bool:
    low = f" {sentence.lower()} "
    return any(k in low for k in _CLINICAL_KEYWORDS) or bool(_LEAD_RE.search(sentence))


def _sentences(text: str):
    offset = 0
    for line in text.split("\n"):
        start_line = offset
        offset += len(line) + 1
        if not line.strip():
            continue
        if _is_heading(line):
            yield ("heading", line.strip(), start_line, start_line + len(line))
            continue
        body = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line)
        lead = len(line) - len(body)
        pos = 0
        for part in _SPLIT_RE.split(body):
            i = body.find(part, pos)
            pos = i + len(part)
            s = part.strip()
            if s and any(ch.isalpha() for ch in s):
                yield ("sentence", s, start_line + lead + i, start_line + lead + i + len(s))


def parse_llm_response(response_text: str, tag_registry: Dict = None) -> ParsedResponse:
    claims: List[ParsedClaim] = []
    headings: List[str] = []
    for kind, s, a, b in _sentences(response_text):
        if kind == "heading":
            headings.append(s)
            continue
        tags = extract_tag_ids(s)
        only_tags = not re.sub(r"\[[^\]]*\]|[\s.,;:]", "", s)
        if only_tags and claims:                    # "... over NORM. [E1]" -> attach to previous sentence
            prev = claims[-1]
            prev.tag_ids += [t for t in tags if t not in prev.tag_ids]
            prev.is_unsupported |= bool(_UNSUPPORTED_RE.search(s))
            prev.claim_text += " " + s
            prev.position = (prev.position[0], b)
            continue
        claims.append(ParsedClaim(s, tags, bool(_UNSUPPORTED_RE.search(s)), (a, b)))
    for c in claims:
        c.kind, c.meta_reason = classify_claim(c.claim_text, c.tag_ids)
    untagged = [c.claim_text for c in claims if not c.tag_ids and not c.is_unsupported and c.kind == "substantive"
                and has_clinical_content(c.claim_text)]
    return ParsedResponse(response_text, claims, untagged, headings)
