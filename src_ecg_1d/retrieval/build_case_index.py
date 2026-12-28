# src_ecg_1d/retrieval/build_case_index.py
#
# Build Index B (similar training cases) from strat_fold 1-8 ONLY.
#
# For every training record: calibrated prediction -> contrast class
# (runner-up, or the confusable class if the runner-up < 0.1) -> ΔIG
# (IG_STEPS) -> lead-II delineation -> signed lead x segment cells ->
# measured features (500 Hz) -> evidence-only text (retrieval/case_text.py,
# CASE_TEXT_VERSION 2: cells, net share, measured features; no class names,
# labels or prediction), embedded with all-MiniLM-L6-v2 into a FAISS
# inner-product index. Labels, prediction, the class-named summary, every
# cell and the features are stored as metadata. Progress is checkpointed
# (--resume).
#
#   python -m src_ecg_1d.retrieval.build_case_index --seed 0 --limit 50 --out-dir data/indices/case_v2_limit50
#   python -m src_ecg_1d.retrieval.build_case_index --seed 0            # full build, data/indices/case_v2
#
# Provenance (checkpoint + calibration SHA-256, git commit, config, embedder)
# goes to <out-dir>/build_meta.json and results_term/rag_indices/<out-dir name>/.

import argparse
import dataclasses
import json
import os
import time

import torch

from configs.config_1d import CASE_INDEX_CHECKPOINT_INTERVAL, CASE_INDEX_NAME, DATA_ROOT, INDEX_DIR, MODEL_CHECKPOINT, NUM_CLASSES, SAMPLING_RATE
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.rag_pipeline import analyse_record
from src_ecg_1d.retrieval.case_index import CaseEntry, CaseIndex
from src_ecg_1d.retrieval.case_text import CASE_TEXT_VERSION, compact_cells, compact_features
from src_ecg_1d.segments.features import FEATURES_VERSION
from src_ecg_1d.retrieval.embedder import Embedder
from src_ecg_1d.training.calibration import calibration_path_for, load_calibration_for_checkpoint
from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint
from src_ecg_1d.utils.run_logging import save_run_config

TRAIN_FOLDS = set(range(1, 9))          # strat_fold protocol: 1-8 train, 9 val, 10 test


def entry_from_analysis(a) -> CaseEntry:
    ev = a.evidence
    return CaseEntry(record_id=a.ecg_id, evidence_summary=a.query, true_labels=a.true_labels,
                     pred_class=ev.pred_class, runner_up_class=ev.runner_up_class,
                     pred_probs=[ev.probs[c] for c in ev.probs], contrast_class=ev.contrast_class,
                     contrast_source=ev.contrast_source, total_net_share=ev.total_net_share,
                     n_supporting=ev.n_supporting, delineation_quality=ev.delineation_quality,
                     embedded_text=a.case_query, text_version=CASE_TEXT_VERSION, cells=compact_cells(ev),
                     features=compact_features(a.features))


def _save_progress(path, last, entries):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump({"last_processed_index": last, "entries": [dataclasses.asdict(e) for e in entries]}, open(tmp, "w"))
    os.replace(tmp, path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="torch seed (the build itself is deterministic)")
    ap.add_argument("--out-dir", default=os.path.join(INDEX_DIR, CASE_INDEX_NAME))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N training records (smoke test)")
    ap.add_argument("--checkpoint-interval", type=int, default=CASE_INDEX_CHECKPOINT_INTERVAL)
    ap.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
    model.to(device).eval()
    cal = load_calibration_for_checkpoint(args.checkpoint)

    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    recs = [r for r in loader.get_records() if r["strat_fold"] in TRAIN_FOLDS]
    if args.limit:
        recs = recs[:args.limit]
    assert all(r["strat_fold"] in TRAIN_FOLDS for r in recs)
    print(f"[INFO] {len(recs)} training records (strat_fold 1-8), device {device}")

    prog = os.path.join(args.out_dir, "build_progress.json")
    entries, start, skipped = [], 0, []
    if args.resume and os.path.exists(prog):
        d = json.load(open(prog))
        entries, start = [CaseEntry(**e) for e in d["entries"]], d["last_processed_index"] + 1
        print(f"[INFO] resuming at {start} ({len(entries)} entries)")
    t0 = time.perf_counter()
    for i in range(start, len(recs)):
        try:
            entries.append(entry_from_analysis(analyse_record(model, cal, loader, recs[i], device,
                                                              with_features=True)))
        except Exception as exc:                                   # noqa: BLE001
            skipped.append({"ecg_id": int(recs[i]["ecg_id"]), "error": f"{type(exc).__name__}: {exc}"})
            print(f"[WARN] skip ecg_id={recs[i]['ecg_id']}: {exc}")
        if (i + 1) % args.checkpoint_interval == 0:
            _save_progress(prog, i, entries)
        if (i + 1) % 100 == 0 or i + 1 == len(recs):
            el = time.perf_counter() - t0
            done = i + 1 - start
            print(f"  {i + 1}/{len(recs)}  {el:.0f} s  ETA {(len(recs) - i - 1) * el / done:.0f} s", flush=True)
    _save_progress(prog, len(recs) - 1, entries)
    secs = time.perf_counter() - t0

    emb = Embedder()
    idx = CaseIndex(emb)
    idx.build(entries)
    idx.save(args.out_dir)
    meta = {"n_entries": len(entries), "n_skipped": len(skipped), "skipped": skipped, "folds": sorted(TRAIN_FOLDS),
            "limit": args.limit, "seconds": secs, "seconds_per_record": secs / max(1, len(recs) - start),
            "checkpoint": args.checkpoint, "checkpoint_sha256": file_sha256(args.checkpoint),
            "calibration_sha256": file_sha256(calibration_path_for(args.checkpoint)),
            "summary_function": "contrastive.evidence.record_evidence_query (metadata only)",
            "embedded_text_function": "retrieval.case_text.case_evidence_text", "text_version": CASE_TEXT_VERSION,
            "features_version": FEATURES_VERSION,
            "embedder": emb.provenance()}
    json.dump(meta, open(os.path.join(args.out_dir, "build_meta.json"), "w"), indent=2)
    tag = os.path.basename(os.path.normpath(args.out_dir))
    save_run_config(os.path.join("results_term", "rag_indices", tag), vars(args), meta)
    print(f"[DONE] {len(entries)} cases ({len(skipped)} skipped) -> {args.out_dir}  ({secs:.0f} s)")


if __name__ == "__main__":
    main()
