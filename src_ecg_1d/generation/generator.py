# src_ecg_1d/generation/generator.py
#
# Layer 4: prompt construction -> LLM call -> response parsing.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from src_ecg_1d.contrastive.evidence import RecordEvidence
from src_ecg_1d.generation.llm_client import AnthropicClient, LLMResponse
from src_ecg_1d.generation.parser import ParsedResponse, parse_llm_response
from src_ecg_1d.generation.prompt_builder import PromptBuilder, StructuredPrompt
from src_ecg_1d.retrieval.retriever import RetrievalResult
from src_ecg_1d.segments.features import RecordFeatures


@dataclass
class GenerationResult:
    structured_prompt: StructuredPrompt
    raw_response: str
    parsed_response: ParsedResponse
    llm: Optional[LLMResponse] = None


class ExplanationGenerator:
    def __init__(self, llm_client: Optional[AnthropicClient], prompt_builder: Optional[PromptBuilder] = None):
        self.llm_client = llm_client
        self.prompt_builder = prompt_builder or PromptBuilder()

    def build_prompt(self, evidence: RecordEvidence, retrieval_result: RetrievalResult,
                     thresholds: Dict[str, float], features: Optional[RecordFeatures] = None,
                     use_features: bool = True) -> StructuredPrompt:
        return self.prompt_builder.build(evidence, retrieval_result, thresholds, features, use_features)

    def generate(self, evidence: RecordEvidence, retrieval_result: RetrievalResult,
                 thresholds: Dict[str, float], features: Optional[RecordFeatures] = None,
                 use_features: bool = True) -> GenerationResult:
        sp = self.build_prompt(evidence, retrieval_result, thresholds, features, use_features)
        resp = self.llm_client.generate(sp.system_prompt, sp.user_prompt)
        return GenerationResult(sp, resp.text, parse_llm_response(resp.text, sp.tag_registry), resp)
