# src_ecg_1d/verification/check_attribution_crosscheck.py
#
# Layer 5, Check 4: attribution cross-check against the record's FULL signed
# ΔIG cell table (independent of which tags the claim cites).
#
# Applies to claims that state a contrast direction ("pushed the model
# towards X over Y") and name at least one lead or segment. The claimed
# region is the lead x segment cell(s) named; with only leads, the lead's
# summed share; with only segments, the segment's share summed over leads.
# When a claim names both, each lead is paired with its nearest segment
# mention ("lead II QRS complex, lead aVR T wave" -> II QRS, aVR T), not with
# every segment named in the sentence.
#   supports (towards pred over contrast):
#       FAIL if the region's signed share <= 0;
#       FAIL if it is not among the SUPPORTING cells shown in the prompt
#            ("never attribute the decision to a segment that isn't among
#            the supporting cells");
#   opposes (towards contrast over pred):
#       FAIL if the region's signed share >= 0;
#       WARN if it is not among the OPPOSING cells shown.
#   A segment named for a record whose delineation failed (lead-level
#   evidence only), or a cell that does not exist in the record, FAILS.
#   A sentence with both directions ("towards X over Y ..., while ... towards
#   Y") is checked clause by clause. "Lead V6, undelineated samples" is the
#   V6 cell without a segment, not the nearest named segment.
#   A claim never gets checked against more leads than it is about: with
#   only a segment named, the region is the cited E cells of that segment
#   (their leads), and only without such a citation the segment over all
#   leads; with only a lead named, the cited cells of that lead, else the
#   lead's summed share. (rag_dev_v2, 3433: "the QRS complex in Lead I
#   pushed ... [E2]" was checked against QRS over all leads, -0.023, though
#   E2 = lead I QRS +0.034; the lead was also missed, see claim_semantics.)

from __future__ import annotations

import re
from typing import Dict

from configs.config_1d import CLASS_NAMES

from src_ecg_1d.contrastive.evidence import RecordEvidence
from src_ecg_1d.generation.parser import ParsedClaim
from src_ecg_1d.generation.prompt_builder import TaggedEvidence
from src_ecg_1d.verification.claim_semantics import (
    _CLAUSE_SPLIT, extract_cells, extract_direction, extract_leads, extract_segments,
)
from src_ecg_1d.verification.report import CheckResult, CheckStatus

NAME = "attribution_crosscheck"


def check_attribution_crosscheck(claim: ParsedClaim, tag_registry: Dict[str, TaggedEvidence],
                                 evidence: RecordEvidence) -> CheckResult:
    if claim.is_unsupported:
        return CheckResult(NAME, CheckStatus.PASS, "Marked unsupported", {})
    direction = extract_direction(claim.claim_text, evidence.pred_class, evidence.contrast_class)
    if direction == "mixed":
        return _mixed(claim, tag_registry, evidence)
    if direction not in ("supports", "opposes"):
        return CheckResult(NAME, CheckStatus.PASS, "No single-direction attribution claim", {"direction": direction})
    return _check_text(claim.claim_text, direction, claim, tag_registry, evidence)


def _mixed(claim, tag_registry, evidence) -> CheckResult:
    """Both directions in one sentence ("limb leads pushed towards NORM over MI, while anterior
    leads pushed towards MI"): check each clause on its own (set A: 7205)."""
    t = re.sub(r"\[[^\]]*\]", " ", claim.claim_text)
    parts, pos = [], 0
    for m in _CLAUSE_SPLIT.finditer(t):
        parts.append(t[pos:m.start()])
        pos = m.end()
    parts.append(t[pos:])
    results, details = [], {"direction": "mixed", "clauses": []}
    for p in parts:
        d = extract_direction(p, evidence.pred_class, evidence.contrast_class)
        if d is None:
            m = re.search(rf"\btowards?\s+(?:the\s+)?\(?({'|'.join(CLASS_NAMES)})\)?", p)
            d = None if m is None else ("supports" if m.group(1) == evidence.pred_class else
                                        "opposes" if m.group(1) == evidence.contrast_class else None)
        if d not in ("supports", "opposes"):
            continue
        # the sentence cites cells of both signs: each clause uses the cited cells of its own sign
        r = _check_text(p, d, claim, tag_registry, evidence, own_sign_only=True)
        details["clauses"].append({"text": p.strip(), "direction": d, "status": r.status.value, "message": r.message})
        results.append(r)
    fails = [r.message for r in results if r.status == CheckStatus.FAIL]
    warns = [r.message for r in results if r.status == CheckStatus.WARN]
    if fails:
        return CheckResult(NAME, CheckStatus.FAIL, "; ".join(fails), details)
    if warns:
        return CheckResult(NAME, CheckStatus.WARN, "; ".join(warns), details)
    return CheckResult(NAME, CheckStatus.PASS, "Each clause's regions match the signed ΔIG cells", details)


def _check_text(text, direction, claim, tag_registry, evidence, own_sign_only=False) -> CheckResult:
    leads, segs = extract_leads(text), extract_segments(text)
    if not leads and not segs:
        return CheckResult(NAME, CheckStatus.PASS, "Claim names no lead or segment", {"direction": direction})
    if evidence.granularity == "lead" and segs:
        return CheckResult(NAME, CheckStatus.FAIL,
                           f"segment(s) {sorted(segs)} named, but delineation failed (lead-level evidence only)",
                           {"direction": direction})

    listed = evidence.supporting if direction == "supports" else evidence.opposing
    cited = [tag_registry[t].metadata["cell"] for t in claim.tag_ids
             if t in tag_registry and tag_registry[t].source_type == "cell"]
    sign = 1 if direction == "supports" else -1
    if own_sign_only:
        cited = [c for c in cited if sign * c.signed_share > 0]
    regions = []
    if leads and segs:
        pairs, _, _ = extract_cells(text)
        for l, s in sorted(pairs, key=lambda p: (p[0], p[1] or "")):
            c = evidence.cell(l, s)
            regions.append((f"{l} {s or 'undelineated'}", None if c is None else c.signed_share,
                            any(x.lead == l and x.segment == s for x in listed)))
    elif leads:
        for l in sorted(leads):
            mine = [c for c in cited if c.lead == l]
            if mine:
                for c in mine:
                    regions.append((f"{l} {c.segment or c.region_label} (cited)", c.signed_share,
                                    any(x.lead == c.lead and x.segment == c.segment for x in listed)))
                continue
            v = [c.signed_share for c in evidence.cells if c.lead == l]
            regions.append((f"lead {l}", sum(v) if v else None, any(x.lead == l for x in listed)))
    else:
        for s in sorted(segs):
            mine = [c for c in cited if c.segment == s]
            if mine:
                for c in mine:
                    regions.append((f"{c.lead} {s} (cited)", c.signed_share,
                                    any(x.lead == c.lead and x.segment == s for x in listed)))
                continue
            v = [c.signed_share for c in evidence.cells if c.segment == s]
            regions.append((f"{s} (all leads)", sum(v) if v else None, any(x.segment == s for x in listed)))

    fails, warns, table = [], [], {}
    for name, share, shown in regions:
        table[name] = {"signed_share": share, "listed": shown}
        if share is None:
            fails.append(f"{name}: no such cell in this record")
        elif sign * share <= 0:
            fails.append(f"{name}: signed share {share:+.3f} has the wrong sign for this direction")
        elif not shown:
            msg = f"{name}: share {share:+.3f} but not among the {'supporting' if sign > 0 else 'opposing'} cells shown"
            (fails if sign > 0 else warns).append(msg)
    details = {"direction": direction, "regions": table}
    if fails:
        return CheckResult(NAME, CheckStatus.FAIL, "; ".join(fails), details)
    if warns:
        return CheckResult(NAME, CheckStatus.WARN, "; ".join(warns), details)
    return CheckResult(NAME, CheckStatus.PASS, "Claimed regions match the signed ΔIG cells", details)
