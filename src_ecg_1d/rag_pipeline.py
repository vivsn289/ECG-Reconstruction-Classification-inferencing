# src_ecg_1d/rag_pipeline.py
#
# One record through Layers 1-5:
#   analyse_record   model -> calibrated prediction -> contrast class
#                    (runner-up, or confusable if runner-up < 0.1) -> ΔIG ->
#                    delineation -> signed lead x segment cells -> measured
#                    features -> retrieval query
#   explain_record   retrieval -> prompt -> LLM -> parse -> verify
# Used by scripts/run_rag_dev.py and retrieval/build_case_index.py.

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from configs.config_1d import CLASS_NAMES, IG_STEPS
from src_ecg_1d.contrastive.delta_ig import compute_record_contrastive_ig
from src_ecg_1d.contrastive.evidence import (
    RecordEvidence, choose_contrast, extract_cell_evidence, record_evidence_query,
)
from src_ecg_1d.evaluation.faithfulness import cell_mask
from src_ecg_1d.segments.delineation import hr_path, record_delineation
from src_ecg_1d.retrieval.case_text import case_evidence_text
from src_ecg_1d.segments.features import RecordFeatures, measure_features


@dataclass
class RecordAnalysis:
    ecg_id: int
    true_labels: list
    evidence: RecordEvidence
    features: Optional[RecordFeatures]
    query: str                  # textbook query (class-named, record_evidence_query)
    delta_ig: np.ndarray
    record_pred: dict
    case_query: str = ""        # evidence-only case query (retrieval/case_text.py)


def analyse_record(model, calibration, loader, record, device, steps: int = IG_STEPS,
                   with_features: bool = True) -> RecordAnalysis:
    x = loader.load_ecg(record["record_path"])
    delin = record_delineation(record)

    def contrast_rule(rp):
        return choose_contrast(rp["probs"], rp["pred_class"], rp["runner_up_class"])[0]

    dig, _, rp = compute_record_contrastive_ig(model, x, device, calibration, include_attention=False,
                                               steps=steps, contrast_class=contrast_rule)
    _, source = choose_contrast(rp["probs"], rp["pred_class"], rp["runner_up_class"])
    cm = None if delin.quality == "failed" else cell_mask(delin.mask, delin.boundaries)
    ev = extract_cell_evidence(dig, x, cm, delin.quality, rp["probs"], rp["pred_class"], rp["contrast_class"],
                               source, rp["runner_up_class"], rp["positive_labels"], ecg_id=int(record["ecg_id"]))
    feats = None
    if with_features:
        import wfdb
        x_hr = wfdb.rdsamp(hr_path(record["record_path"]))[0].T.astype(np.float32)
        feats = measure_features(x, delin, record.get("sex"), record.get("age"), x_hr=x_hr)
    return RecordAnalysis(int(record["ecg_id"]), sorted(record["labels"]), ev, feats,
                          record_evidence_query(ev), dig, rp, case_evidence_text(ev, feats))


def thresholds_dict(calibration) -> dict:
    return {c: float(t) for c, t in zip(calibration.class_names, calibration.thresholds)}


def explain_record(analysis: RecordAnalysis, retriever, generator, verifier, thresholds: dict,
                   use_features: bool = True, call_llm: bool = True) -> dict:
    """Returns {"retrieval", "generation" (or None), "report" (or None), "prompt"}."""
    rr = retriever.retrieve(analysis.query, case_query_text=analysis.case_query)
    if not call_llm:
        sp = generator.build_prompt(analysis.evidence, rr, thresholds, analysis.features, use_features)
        return {"retrieval": rr, "generation": None, "report": None, "prompt": sp}
    gen = generator.generate(analysis.evidence, rr, thresholds, analysis.features, use_features)
    report = verifier.verify(gen, analysis.evidence)
    return {"retrieval": rr, "generation": gen, "report": report, "prompt": gen.structured_prompt}
