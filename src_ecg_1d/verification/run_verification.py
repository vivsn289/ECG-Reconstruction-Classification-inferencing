# src_ecg_1d/verification/run_verification.py
#
# Full pipeline end-to-end test: Layers 1 -> 2/3 -> 4 -> 5.
#
# For each record in EXPLAIN_RECORD_INDICES:
#   1. Layer 1: contrastive IG + evidence extraction
#   2. Layer 2-3: retrieval
#   3. Layer 4: prompt build -> LLM call -> parse
#   4. Layer 5: verify every parsed claim against the evidence
#   5. Print the verification report summary
#   6. Save the full trace to results_1d/verification/pipeline_record_<idx>.json
#
# Usage (from repository root):
#   python -m src_ecg_1d.verification.run_verification [--allow-legacy]
#
# Its verification metrics are reported, so it refuses the contaminated
# legacy checkpoint unless --allow-legacy is passed.
#
# Requires ANTHROPIC_API_KEY (or OPENAI_API_KEY, with LLM_PROVIDER="openai"
# in configs/config_1d.py) set in the environment.

import argparse
import dataclasses
import json
import os
from enum import Enum

import torch

from configs.config_1d import (
    CHECKPOINT_DIR,
    DATA_ROOT,
    EXPLAIN_RECORD_INDICES,
    LEAD_NAMES,
    LLM_PROVIDER,
    NUM_CLASSES,
    SAMPLING_RATE,
    VERIFICATION_OUTPUT_DIR,
)
from configs.config_1d import MODEL_CHECKPOINT
from src_ecg_1d.utils.checkpoints import load_model_checkpoint
from src_ecg_1d.contrastive.delta_ig import compute_record_contrastive_ig
from src_ecg_1d.training.calibration import load_calibration_for_checkpoint
from src_ecg_1d.contrastive.evidence import evidence_to_query, extract_evidence
from src_ecg_1d.segments.delineation import evidence_mask
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.generation.generator import ExplanationGenerator
from src_ecg_1d.generation.llm_client import build_llm_client
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.retrieval.retriever import Retriever
from src_ecg_1d.verification.verifier import Verifier

CHECKPOINT_PATH = MODEL_CHECKPOINT   # override with env ECG_CHECKPOINT=...
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _json_default(obj):
    """json.dump fallback: unwrap Enums to their value, dataclass-ify the rest."""
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    return str(obj)


def run_pipeline(model, calibration, loader, records, retriever, generator, verifier, record_idx: int) -> None:
    """Run the full Layer 1-5 pipeline for one record."""
    record = records[record_idx]
    ecg = loader.load_ecg(record["record_path"])  # (12, T)
    true_labels = sorted(record["labels"])

    print(f"\n{'=' * 70}")
    print(f"[INFO] Record {record_idx} | True labels: {true_labels} | Shape: {ecg.shape}")

    # ── Layer 1: Contrastive IG + evidence ──────────────────────────────────
    print("[LAYER 1] Computing contrastive IG + evidence ...")
    delta_ig_full, attention_full, rec_pred = compute_record_contrastive_ig(
        model, ecg, DEVICE, calibration, include_attention=True
    )

    # calibrated record-level probabilities; same pair ΔIG contrasted
    pred_probs = [float(p) for p in rec_pred["probs"]]
    pred_class = rec_pred["pred_class_name"]
    runner_up_class = rec_pred["runner_up_class_name"]
    positive_labels = rec_pred["positive_labels"]

    evidence = extract_evidence(delta_ig_full, lead_names=LEAD_NAMES, attention_upsampled=attention_full,
                                segment_mask=evidence_mask(record))
    print(f"  Predicted: {pred_class}  |  Runner-up: {runner_up_class}  |  {len(evidence)} evidence items")

    # ── Layer 2-3: Retrieval ─────────────────────────────────────────────────
    print("[LAYER 2-3] Retrieving textbook passages + similar cases ...")
    query = evidence_to_query(evidence, pred_class, runner_up_class)
    retrieval_result = retriever.retrieve(query)
    print(
        f"  Retrieved {len(retrieval_result.textbook_results)} textbook passages, "
        f"{len(retrieval_result.case_results)} similar cases"
    )

    # ── Layer 4: Prompt build -> LLM call -> parse ──────────────────────────
    print("[LAYER 4] Building prompt and calling the LLM ...")
    generation_result = generator.generate(
        pred_class=pred_class,
        runner_up_class=runner_up_class,
        pred_probs=pred_probs,
        evidence_items=evidence,
        retrieval_result=retrieval_result,
        positive_labels=positive_labels,
    )
    print(f"  {len(generation_result.parsed_response.claims)} claims parsed from the LLM response")

    # ── Layer 5: Verification ───────────────────────────────────────────────
    print("[LAYER 5] Verifying claims against evidence ...")
    report = verifier.verify(generation_result, delta_ig=delta_ig_full, lead_names=LEAD_NAMES)

    print("\n[VERIFICATION REPORT]")
    print(report.summary())

    # ── Save full pipeline trace to disk ────────────────────────────────────
    os.makedirs(VERIFICATION_OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(VERIFICATION_OUTPUT_DIR, f"pipeline_record_{record_idx}.json")

    trace = {
        "record_idx": record_idx,
        "true_labels": true_labels,
        "prediction": {
            "pred_class": pred_class,
            "runner_up_class": runner_up_class,
            "pred_probs": pred_probs,
            "raw_probs": [float(p) for p in rec_pred["raw_probs"]],
            "positive_labels": positive_labels,
            "calibration_method": rec_pred["calibration_method"],
        },
        "evidence_items": [dataclasses.asdict(e) for e in evidence],
        "retrieval": {
            "query": query,
            "textbook_results": [dataclasses.asdict(r) for r in retrieval_result.textbook_results],
            "case_results": [dataclasses.asdict(r) for r in retrieval_result.case_results],
        },
        "structured_prompt": {
            "system_prompt": generation_result.structured_prompt.system_prompt,
            "user_prompt": generation_result.structured_prompt.user_prompt,
            "tag_registry": {
                tag_id: dataclasses.asdict(tagged)
                for tag_id, tagged in generation_result.structured_prompt.tag_registry.items()
            },
        },
        "raw_response": generation_result.raw_response,
        "parsed_claims": [dataclasses.asdict(c) for c in generation_result.parsed_response.claims],
        "untagged_sentences": generation_result.parsed_response.untagged_sentences,
        "verification": {
            "claim_verifications": [
                {
                    "claim": dataclasses.asdict(cv.claim),
                    "overall_status": cv.overall_status.value,
                    "check_results": [dataclasses.asdict(r) for r in cv.check_results],
                }
                for cv in report.claim_verifications
            ],
            "aggregate_metrics": report.aggregate_metrics,
        },
    }

    with open(out_path, "w") as f:
        json.dump(trace, f, indent=2, default=_json_default)
    print(f"\n[SAVED] {out_path}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="End-to-end RAG + verification on EXPLAIN_RECORD_INDICES.")
    p.add_argument("--allow-legacy", action="store_true",
                   help="permit the contaminated legacy checkpoint (debugging only; never report)")
    args = p.parse_args(argv)
    print(f"[INFO] Device: {DEVICE}")

    model = ECGClassifier1D(num_classes=NUM_CLASSES).to(DEVICE)
    load_model_checkpoint(model, CHECKPOINT_PATH, DEVICE, refuse_contaminated=not args.allow_legacy)
    model.eval()
    calibration = load_calibration_for_checkpoint(CHECKPOINT_PATH)   # fold-9 calibration + thresholds

    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    records = loader.get_records()

    retriever = Retriever()
    llm_client = build_llm_client(provider=LLM_PROVIDER)
    generator = ExplanationGenerator(llm_client=llm_client)
    # Reuse the retriever's already-loaded embedder instead of loading a
    # second copy of the sentence-transformers model for Check 3.
    verifier = Verifier(embedder=retriever.embedder)

    for record_idx in EXPLAIN_RECORD_INDICES:
        run_pipeline(model, calibration, loader, records, retriever, generator, verifier, record_idx)


if __name__ == "__main__":
    main()
