# src_ecg_1d/verification/check_semantic_consistency.py
#
# Layer 5, Check 3: semantic consistency between a claim and the items it CITES.
#
# Rule-based for attribution and measurement tags (E, M), using SIGNED evidence:
#   1. Leads named in the claim must appear in a cited item (E cell, M lead,
#      or a cited passage/case that lists them).
#   2. A waveform segment named in the claim must be the segment of a cited
#      E cell, or be measured in a cited M tag (ST, T, QRS), or be mentioned
#      in a cited passage/case. An E cell without a segment (undelineated
#      samples, or a whole lead after failed delineation) never licenses a
#      segment name.
#   3. Direction ("pushed the model towards X over Y"): a claim that a region
#      supports the prediction must cite only SUPPORTING cells (positive
#      signed share); a claim that it argues for the contrast class must cite
#      only OPPOSING cells (negative share). A claim about the record's NET
#      direction that cites the evidence status [E0] (and no cell) is checked
#      against the sign of the total net ΔIG instead. A directional claim
#      citing neither a cell nor E0 fails.
#   4. Waveform findings (ST elevation / depression, T inversion / flat T,
#      prolonged QRS / bundle branch block, voltage criteria, Q waves) about
#      this record need a cited M tag whose measured value shows the finding
#      (or, for "no X", shows its absence). Q waves are not measured, so they
#      can only appear in a statement that they were not measured. Leads
#      are taken from the finding's own clause ("flat T in I and V1, while
#      upright in II..." checks flat T in I and V1 only).
#      Sentences citing only textbook/case tags and naming no lead are
#      reference context, not record findings, and skip this rule.
#   5. Weak-evidence records (negative total or < 2 supporting cells):
#      calling the supporting evidence strong/clear/robust is a WARN.
#   7. Stated cell counts ("only 5 supporting cells") must equal the count
#      shown under [E0] (all cells past the share threshold) or the number
#      of cells listed.
#   A sentence about the STRENGTH of the evidence ("attribution evidence
#   towards X over Y is weak, net -0.02") is not a direction claim. Negation may follow the finding
#   ("criteria ... were not met"), and the leads of a finding are those
#   between the neighbouring findings / polarity words ("inverted in aVR,
#   upright in II": aVR only). Sokolow-Lyon and Cornell are checked
#   separately when named.
#   6. Multi-label framing (runs on EVERY claim, tagged or not): a claim that
#      frames a class called positive at its threshold as rejected, ruled
#      out, excluded or not predicted FAILS; so does calling the gap between
#      the predicted class and a positive contrast class a "decision margin".
# Claims citing only textbook / case tags keep the embedding-similarity rule
# (all-MiniLM-L6-v2 cosine; FAIL < SEMANTIC_SIMILARITY_FAIL_THRESHOLD,
# WARN < SEMANTIC_SIMILARITY_WARN_THRESHOLD), since those tags are prose.

from __future__ import annotations

import re
from typing import Dict, Optional

import numpy as np

from configs.config_1d import SEMANTIC_SIMILARITY_FAIL_THRESHOLD, SEMANTIC_SIMILARITY_WARN_THRESHOLD
from src_ecg_1d.contrastive.evidence import RecordEvidence
from src_ecg_1d.generation.parser import ParsedClaim
from src_ecg_1d.generation.prompt_builder import TaggedEvidence
from src_ecg_1d.verification.claim_semantics import (
    cell_counts, extract_direction, extract_findings, extract_leads, extract_segments, mentions_decision_margin,
    rejected_classes, strength_remark,
)
from src_ecg_1d.verification.report import CheckResult, CheckStatus

NAME = "semantic_consistency"
_LIMITATION = re.compile(r"not (?:been )?(?:measured|assessed|available|provided)|cannot be (?:assessed|stated|"
                         r"determined|evaluated)|can't be|unavailable|no measure", re.I)
_OVERCLAIM = re.compile(r"\b(?:strong(?:ly)?|clear(?:ly)?|robust(?:ly)?|convincing(?:ly)?|decisive(?:ly)?|"
                        r"definitive(?:ly)?)\b", re.I)
_MEASURED_SEGMENTS = {"ST", "T", "QRS"}


def _finding_supported(kind: str, negated: bool, m_items, leads, criteria=None) -> tuple:
    """(status, message) for one finding against cited M tags."""
    rec = [m for m in m_items if m.metadata.get("lead") is None]
    lead_items = [m for m in m_items if m.metadata.get("lead") is not None]
    if leads:
        lead_items = [m for m in lead_items if m.metadata["lead"] in leads]
    if kind == "q_waves":
        return CheckStatus.FAIL, "Q waves are not measured; no Q-wave statement can be supported"
    if kind in ("qrs_prolonged", "lvh_voltage"):
        if not rec:
            return CheckStatus.FAIL, f"'{kind}' needs the record-level measurement [M1]"
        f = rec[0].metadata["features"]
        if kind == "qrs_prolonged":
            shown = f.qrs_status is not None and f.qrs_status.startswith("prolonged")
            unc = f.qrs_uncertain
        else:
            # each criterion named is checked on its own ("the Sokolow-Lyon criterion is not met" is
            # true when Cornell is met; set A: 4223). Named + negated: every named one not met;
            # named + positive: every named one met; generic: any criterion met / none met.
            met = {"sokolow": f.sokolow_lyon_met, "cornell": f.cornell_met}
            named = sorted(criteria) if criteria else None
            if named and any(met[n] is None for n in named):
                return CheckStatus.FAIL, f"{[n for n in named if met[n] is None]} not measurable in this record"
            if named:
                ok = all(not met[n] for n in named) if negated else all(met[n] for n in named)
                if not ok:
                    return CheckStatus.FAIL, (f"measured values do not show {'absence of ' if negated else ''}"
                                              f"{'/'.join(named)} voltage criterion")
                return (CheckStatus.WARN, f"{kind} rests on an UNCERTAIN measurement") if f.voltage_uncertain \
                    else (CheckStatus.PASS, "")
            shown = bool(f.sokolow_lyon_met) or bool(f.cornell_met)
            unc = f.voltage_uncertain
        ok = (not shown) if negated else shown
        if not ok:
            return CheckStatus.FAIL, f"measured value does not show {'absence of ' if negated else ''}{kind}"
        return (CheckStatus.WARN, f"{kind} rests on an UNCERTAIN measurement") if unc else (CheckStatus.PASS, "")
    if not lead_items:
        return CheckStatus.FAIL, f"'{kind}' about this record without a cited per-lead M tag" + \
            (f" for {sorted(leads)}" if leads else "")
    want = {"st_elevation": ("st_status", "elevated"), "st_depression": ("st_status", "depressed"),
            "t_inversion": ("t_polarity", "inverted"), "t_flat": ("t_polarity", "flat")}[kind]
    unc_attr = "st_uncertain" if want[0] == "st_status" else "t_uncertain"
    bad, unc = [], []
    for m in lead_items:
        lf = m.metadata["lead_features"]
        v = getattr(lf, want[0])
        shown = v == want[1]
        if v is None or (shown == negated):
            bad.append(lf.lead)
        elif getattr(lf, unc_attr):
            unc.append(lf.lead)
    if bad:
        return CheckStatus.FAIL, f"measured values in {bad} do not show {'absence of ' if negated else ''}{kind}"
    if unc:
        return CheckStatus.WARN, f"{kind} in {unc} rests on UNCERTAIN measurements"
    return CheckStatus.PASS, ""


def _framing_problems(claim: ParsedClaim, tag_registry, evidence) -> list:
    p1 = tag_registry.get("P1")
    pos = list(p1.metadata.get("positive", [])) if p1 is not None else []
    others = [c for c in pos if c != evidence.pred_class]
    out = [f"{c} is called positive but the claim frames it as rejected / ruled out / not predicted"
           for c in rejected_classes(claim.claim_text, others, evidence.pred_class)]
    if evidence.contrast_class in pos and mentions_decision_margin(claim.claim_text):
        out.append(f"'decision margin' between {evidence.pred_class} and {evidence.contrast_class}, "
                   f"which are both called positive")
    return out


def check_semantic_consistency(claim: ParsedClaim, tag_registry: Dict[str, TaggedEvidence],
                               evidence: RecordEvidence, embedder=None,
                               similarity_warn_threshold: float = SEMANTIC_SIMILARITY_WARN_THRESHOLD,
                               similarity_fail_threshold: float = SEMANTIC_SIMILARITY_FAIL_THRESHOLD) -> CheckResult:
    framing = _framing_problems(claim, tag_registry, evidence)
    if framing:
        return CheckResult(NAME, CheckStatus.FAIL, "; ".join(framing), {"problems": framing, "rule": "multi_label"})
    if claim.is_unsupported or not claim.tag_ids:
        return CheckResult(NAME, CheckStatus.PASS, "No tags to verify against", {})
    items = [tag_registry[t] for t in claim.tag_ids if t in tag_registry]
    if not items:
        return CheckResult(NAME, CheckStatus.FAIL, "No valid tags to verify against", {})

    text = claim.claim_text
    cells = [i for i in items if i.source_type == "cell"]
    status = [i for i in items if i.source_type == "evidence_status"]
    m_items = [i for i in items if i.source_type == "measured"]
    prose = [i for i in items if i.source_type in ("textbook", "case")]
    leads, segs = extract_leads(text), extract_segments(text)
    direction = extract_direction(text, evidence.pred_class, evidence.contrast_class)
    fails, warns, details = [], [], {"leads": sorted(leads), "segments": sorted(segs), "direction": direction}

    # 1. leads
    covered = {i.metadata["cell"].lead for i in cells}
    covered |= {i.metadata["lead"] for i in m_items if i.metadata.get("lead")}
    for i in prose:
        covered |= extract_leads(i.content)
    missing = leads - covered
    if missing:
        fails.append(f"leads {sorted(missing)} are not in any cited item")

    # 2. segments
    cell_segs = {i.metadata["cell"].segment for i in cells if i.metadata["cell"].segment}
    prose_segs = set().union(*[extract_segments(i.content) for i in prose]) if prose else set()
    m_segs = _MEASURED_SEGMENTS if m_items else set()
    bad_segs = segs - cell_segs - prose_segs - m_segs
    if bad_segs and cells:
        segless = [i.tag_id for i in cells if i.metadata["cell"].segment is None]
        why = f" (cited {segless} have no waveform segment)" if segless else ""
        fails.append(f"segment(s) {sorted(bad_segs)} not the segment of any cited cell{why}")
    elif bad_segs and not prose and not m_items:
        fails.append(f"segment(s) {sorted(bad_segs)} not supported by any cited item")

    # 3. direction against the SIGN of the cited cells
    if direction in ("supports", "opposes"):
        if not cells and status:
            tot = evidence.total_net_share
            if (tot > 0) != (direction == "supports"):
                fails.append(f"claim says the net evidence pushed towards "
                             f"{evidence.pred_class if direction == 'supports' else evidence.contrast_class}, but "
                             f"the total net share is {tot:+.3f}")
        elif not cells:
            fails.append("directional attribution claim without an E tag")
        want = "supporting" if direction == "supports" else "opposing"
        wrong = [i.tag_id for i in cells if i.metadata["role"] != want]
        if wrong:
            fails.append(f"claim says the region pushed towards "
                         f"{evidence.pred_class if direction == 'supports' else evidence.contrast_class}, but "
                         f"{wrong} have the opposite sign")
    elif direction == "mixed":
        warns.append("claim states both directions in one sentence")
    elif cells and not strength_remark(text, evidence.pred_class, evidence.contrast_class) and \
            re.search(r"\bpush\w*|\bdr[io]ve\w*|\bfavou?r\w*|\bevidence for\b|\bsupport\w*", text, re.I):
        warns.append("attribution claim without the explicit 'towards X over Y' contrast")

    # 4. waveform findings
    reference_only = not leads and all(i.source_type in ("textbook", "case") for i in items)
    findings = [] if (reference_only or _LIMITATION.search(text)) else extract_findings(text)
    details["findings"] = [(f.kind, f.negated, sorted(f.leads or [])) for f in findings]
    for f in findings:
        st, msg = _finding_supported(f.kind, f.negated, m_items, f.leads or leads, f.criteria)
        (fails if st == CheckStatus.FAIL else warns if st == CheckStatus.WARN else []).append(msg)

    # 5. overclaiming on weak evidence
    if evidence.weak and direction == "supports" and _OVERCLAIM.search(text):
        warns.append("supporting evidence called strong/clear, but the record's evidence is weak "
                     "(negative total or < 2 supporting cells)")
    # (no check on calling evidence "weak": the prompt asks for it whenever shares are small, which
    # is broader than the weak flag; set A showed 12 such warnings, all reasonable)
    details["strength_remark"] = strength_remark(text, evidence.pred_class, evidence.contrast_class)

    # 7. stated cell counts ("5 supporting cells") must match the counts shown under [E0]
    for n, role in cell_counts(text):
        shown_n = {evidence.n_supporting, len(evidence.supporting)} if role == "supporting" else \
            {evidence.n_opposing, len(evidence.opposing)}
        if n not in shown_n:
            fails.append(f"claim states {n} {role} cells; the evidence has {sorted(shown_n)}")

    # prose-only claims: embedding similarity
    if prose and not cells and not m_items and embedder is not None:
        sim = float(np.dot(embedder.encode(text)[0], embedder.encode(" ".join(i.content for i in prose))[0]))
        details["similarity_score"] = sim
        if sim < similarity_fail_threshold:
            fails.append(f"similarity to cited passages/cases {sim:.2f} < {similarity_fail_threshold}")
        elif sim < similarity_warn_threshold:
            warns.append(f"similarity to cited passages/cases is borderline ({sim:.2f})")

    details["problems"], details["warnings"] = fails, warns
    if fails:
        return CheckResult(NAME, CheckStatus.FAIL, "; ".join(fails), details)
    if warns:
        return CheckResult(NAME, CheckStatus.WARN, "; ".join(warns), details)
    return CheckResult(NAME, CheckStatus.PASS, "Claim is consistent with its cited items", details)
