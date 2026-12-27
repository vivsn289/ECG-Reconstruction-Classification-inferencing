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
        return VerificationReport(cvs, parsed.untagged_sentences, self._aggregate(cvs, parsed))

    def _aggregate(self, vs: List[ClaimVerification], parsed) -> dict:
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
                "untagged_sentence_count": len(parsed.untagged_sentences), "checks_run": self.checks}
