# src_ecg_1d/verification/verifier.py
#
# Layer 5: runs the 4 checks on every parsed claim of one generation.
#   1 tag completeness      a clinical claim cites >= 1 tag
#   2 tag validity          every cited tag exists
#   3 semantic consistency  the claim matches its CITED items (signed cells, measured features)
#   4 attribution crosscheck the claim's directional statements match the record's FULL signed ΔIG table

from __future__ import annotations

from typing import List, Optional, Sequence

from src_ecg_1d.contrastive.evidence import RecordEvidence
from src_ecg_1d.generation.generator import GenerationResult
from src_ecg_1d.verification.check_attribution_crosscheck import check_attribution_crosscheck
from src_ecg_1d.verification.check_semantic_consistency import check_semantic_consistency
from src_ecg_1d.verification.check_tag_completeness import check_tag_completeness
from src_ecg_1d.verification.check_tag_validity import check_tag_validity
from src_ecg_1d.verification.report import CheckStatus, ClaimVerification, VerificationReport

def summary_framing(parsed, reg, evidence) -> dict:
    """Record-level: the Summary opens by listing every class called positive and stating
    that ΔIG explains why the predicted class scored above the contrast; if the contrast is
    also positive, it says so explicitly."""
    import re
    p1 = reg.get("P1")
    pos = list(p1.metadata.get("positive", [])) if p1 is not None else []
    claims = parsed.claims
    first = claims[0].claim_text if claims else ""
    head = " ".join(c.claim_text for c in claims[:4])
    problems = []
    if pos:
        missing = [c for c in pos if not re.search(rf"\b{c}\b", first)]
        if missing or "positive" not in first.lower():
            problems.append(f"first sentence does not list every class called positive (missing {missing})")
    elif "positive" not in first.lower():
        problems.append("first sentence does not say that no class is called positive")
    if not re.search(rf"explains why {evidence.pred_class} scored above {evidence.contrast_class}", head):
        problems.append("no statement that ΔIG explains why the predicted class scored above the contrast class")
    if evidence.contrast_class in pos and not re.search(
            rf"both {evidence.pred_class} and {evidence.contrast_class} are called positive.{{0,80}}not why "
            rf"{evidence.contrast_class} was rejected", head, re.I):
        problems.append("contrast class is called positive but the 'both are called positive ... not why "
                        f"{evidence.contrast_class} was rejected' statement is missing")
    return {"ok": not problems, "problems": problems, "positive": pos}


CHECK_NAMES = ["tag_completeness", "tag_validity", "semantic_consistency", "attribution_crosscheck"]


class Verifier:
    def __init__(self, embedder=None, checks: Sequence[str] = tuple(CHECK_NAMES)):
        """embedder: retrieval Embedder for check 3's passage/case similarity
        (pass retriever.embedder to reuse the loaded model). checks: subset to
        run (Prompt 6 ablations); the others are reported as skipped."""
        if embedder is None:
            from src_ecg_1d.retrieval.embedder import Embedder
            embedder = Embedder()
        self.embedder = embedder
        self.checks = list(checks)

    def verify(self, generation_result: GenerationResult, evidence: RecordEvidence) -> VerificationReport:
        reg = generation_result.structured_prompt.tag_registry
        parsed = generation_result.parsed_response
        fns = {
            "tag_completeness": lambda c: check_tag_completeness(c, reg),
            "tag_validity": lambda c: check_tag_validity(c, reg),
            "semantic_consistency": lambda c: check_semantic_consistency(c, reg, evidence, self.embedder),
            "attribution_crosscheck": lambda c: check_attribution_crosscheck(c, reg, evidence),
        }
        cvs = [ClaimVerification(claim=c, check_results=[fns[n](c) for n in self.checks]) for c in parsed.claims]
        return VerificationReport(cvs, parsed.untagged_sentences, self._aggregate(cvs, parsed, reg, evidence))

    def _aggregate(self, vs_all: List[ClaimVerification], parsed, reg=None, evidence=None) -> dict:
        """Counts over SUBSTANTIVE claims only; meta claims (about the references or the report)
        are counted separately (n_meta) and listed."""
        vs = [v for v in vs_all if v.claim.kind != "meta"]
        meta = [v for v in vs_all if v.claim.kind == "meta"]
        total = len(vs)
        count = lambda st: sum(1 for v in vs if v.overall_status == st)
        fails = {n: 0 for n in self.checks}
        warns = {n: 0 for n in self.checks}
        for v in vs:
            for r in v.check_results:
                if r.status == CheckStatus.FAIL:
                    fails[r.check_name] += 1
                elif r.status == CheckStatus.WARN:
                    warns[r.check_name] += 1
        return {"total_claims": total, "passed": count(CheckStatus.PASS), "failed": count(CheckStatus.FAIL),
                "warned": count(CheckStatus.WARN),
                "pass_rate": count(CheckStatus.PASS) / total if total else 0.0,
                "check_failure_counts": fails, "check_warning_counts": warns,
                "untagged_sentence_count": len(parsed.untagged_sentences), "checks_run": self.checks,
                "n_substantive": total, "n_meta": len(meta),
                "meta_claims": [{"text": v.claim.claim_text, "reason": v.claim.meta_reason} for v in meta],
                "summary_framing": summary_framing(parsed, reg, evidence) if reg is not None else None}
