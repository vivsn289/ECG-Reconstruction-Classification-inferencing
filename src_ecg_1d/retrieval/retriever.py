# src_ecg_1d/retrieval/retriever.py
#
# Layer 3: unified retrieval across the textbook (Index A) and case-based
# (Index B) FAISS indices. This is what Layer 4 (prompt construction) calls
# at inference time, using the evidence-grounded query string produced by
# Layer 1 (contrastive/evidence.py::record_evidence_query).

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import json

from configs.config_1d import CASE_INDEX_NAME, CASE_TOP_K, INDEX_DIR, TEXTBOOK_TOP_K
from src_ecg_1d.retrieval.case_index import CaseIndex, CaseResult
from src_ecg_1d.retrieval.embedder import Embedder
from src_ecg_1d.retrieval.textbook_index import TextbookIndex, TextbookResult


@dataclass
class RetrievalResult:
    """Everything retrieved for one inference-time ECG."""
    query_text: str
    textbook_results: List[TextbookResult]
    case_results: List[CaseResult]
    case_query_text: Optional[str] = None     # evidence-only text used for the case index (text v2)


class Retriever:
    """Unified retrieval across textbook and case indices.

    Usage at inference time:
        retriever = Retriever(index_dir="data/indices/")

        # From Layer 1 output (signed lead x segment evidence):
        query = record_evidence_query(record_evidence)

        # Retrieve:
        result = retriever.retrieve(query, textbook_k=5, case_k=5)
    """

    def __init__(self, index_dir: str = INDEX_DIR, embedder: Optional[Embedder] = None,
                 case_dir: Optional[str] = None):
        """Load both indices from disk.

        Args:
            index_dir: directory containing "textbook/" and "case/" subdirectories.
            embedder: optional pre-loaded Embedder (creates one if not provided).
        """
        self.embedder = embedder or Embedder()

        self.textbook_index = TextbookIndex(self.embedder)
        self.textbook_index.load(os.path.join(index_dir, "textbook"))

        self.case_index = CaseIndex(self.embedder)
        self.case_dir = case_dir or os.path.join(index_dir, CASE_INDEX_NAME)
        self.case_index.load(self.case_dir)
        meta = os.path.join(self.case_dir, "build_meta.json")
        self.case_text_version = json.load(open(meta)).get("text_version", 1) if os.path.exists(meta) else 1

    def retrieve(
        self,
        query_text: str,
        textbook_k: int = TEXTBOOK_TOP_K,
        case_k: int = CASE_TOP_K,
        case_query_text: Optional[str] = None,
    ) -> RetrievalResult:
        """Query both indices and return unified results.

        The query_text should come from contrastive.evidence.record_evidence_query().
        """
        textbook_results = self.textbook_index.query(query_text, top_k=textbook_k)
        cq = case_query_text if self.case_text_version >= 2 else query_text
        if self.case_text_version >= 2 and case_query_text is None:
            raise ValueError(f"{self.case_dir} embeds evidence-only text (v{self.case_text_version}): pass "
                             "case_query_text=case_text.case_evidence_text(evidence, features)")
        case_results = self.case_index.query(cq, top_k=case_k)

        return RetrievalResult(
            query_text=query_text,
            textbook_results=textbook_results,
            case_results=case_results,
            case_query_text=cq,
        )
