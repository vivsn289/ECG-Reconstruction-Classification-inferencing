# scripts/compare_region_labels.py
#
# How much do the evidence region labels change when the deprecated
# fixed-cycle heuristic (1-s beats starting at t=0) is replaced by the real
# delineation mask?  On N random fold-9 records: compute ΔIG with the frozen
# model + calibration (bce_full_seed42), extract evidence windows once (the
# windows do not depend on the labels), label each window both ways, and
# report the old -> new confusion matrix. Also reports where |ΔIG| falls by
# segment type (aggregate_by_segment), against each segment's share of time.
#
# Usage: python -m scripts.compare_region_labels --seed 0 --n-records 100

import argparse
import json
import os
import sys
import warnings

import numpy as np
import torch

from configs.config_1d import DATA_ROOT, LEAD_NAMES, MODEL_CHECKPOINT, NUM_CLASSES, SAMPLING_RATE
from src_ecg_1d.contrastive.delta_ig import compute_record_contrastive_ig
from src_ecg_1d.contrastive.evidence import UNKNOWN_REGION, extract_evidence
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.segments.delineation import REGION_NAMES, SEGMENT_NAMES, aggregate_by_segment, record_delineation
from src_ecg_1d.training.calibration import load_calibration_for_checkpoint
from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

OUT_DIR = os.path.join("results_term", "segments")
OLD = ["P-wave", "QRS", "ST-segment", "T-wave", "U-wave/baseline"]
NEW = [REGION_NAMES[k] for k in range(len(SEGMENT_NAMES))] + [UNKNOWN_REGION]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-records", type=int, default=100)
    p.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)
    git = require_clean_tree(args.allow_dirty, "region-label comparison")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
    model.to(device).eval()
    calibration = load_calibration_for_checkpoint(args.checkpoint)

    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    fold9 = [r for r in loader.get_records() if r["strat_fold"] == 9]
    rng = np.random.default_rng(args.seed)
    chosen = [fold9[i] for i in sorted(rng.choice(len(fold9), args.n_records, replace=False))]

    conf = np.zeros((len(OLD), len(NEW)), dtype=int)
    conf_ok = np.zeros_like(conf)
    shares, time_shares, per_record = [], [], []
    quality_counts = {}
    for rec in chosen:
        d = record_delineation(rec)
        quality_counts[d.quality] = quality_counts.get(d.quality, 0) + 1
        ecg = loader.load_ecg(rec["record_path"])
        dig, attn, pred = compute_record_contrastive_ig(model, ecg, device, calibration, include_attention=True)
        mask = None if d.quality == "failed" else d.mask
        new = extract_evidence(dig, LEAD_NAMES, attn, segment_mask=mask)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            old = extract_evidence(dig, LEAD_NAMES, attn, use_legacy_heuristic=True)
        key = lambda e: (e.lead_index, e.start_timestep, e.end_timestep)
        old_by = {key(e): e.morphology_region for e in old}
        changed = 0
        for e in new:
            o, n = OLD.index(old_by[key(e)]), NEW.index(e.morphology_region)
            conf[o, n] += 1
            if d.quality == "ok":
                conf_ok[o, n] += 1
            changed += OLD[o] != e.morphology_region
        if mask is not None:
            agg = aggregate_by_segment(dig, mask)
            shares.append(agg["share"].sum(0))
            time_shares.append(agg["n_samples"] / len(mask))
        per_record.append({"ecg_id": int(rec["ecg_id"]), "quality": d.quality, "pred": pred["pred_class_name"],
                           "runner_up": pred["runner_up_class_name"], "n_windows": len(new), "changed": changed})

    n_win = int(conf.sum())
    # a label "changes" unless old and new name the same wave
    same = sum(conf[OLD.index(n), NEW.index(n)] for n in OLD if n in NEW)
    shares, time_shares = np.array(shares), np.array(time_shares)
    out = {"n_records": len(chosen), "n_windows": n_win, "n_changed": int(n_win - same),
           "frac_changed": float((n_win - same) / n_win), "quality_counts": quality_counts,
           "old_labels": OLD, "new_labels": NEW, "confusion": conf.tolist(), "confusion_ok_records": conf_ok.tolist(),
           "dig_abs_share_by_segment_mean": dict(zip(SEGMENT_NAMES, shares.mean(0).tolist())),
           "time_share_by_segment_mean": dict(zip(SEGMENT_NAMES, time_shares.mean(0).tolist())),
           "per_record": per_record, "checkpoint": args.checkpoint, "checkpoint_sha256": file_sha256(args.checkpoint),
           "git": git, "args": vars(args), "command": " ".join(sys.argv), "config_1d": config_snapshot()}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "region_label_change.json"), "w") as f:
        json.dump(out, f, indent=2)

    def table(c):
        L = ["| old \\ new | " + " | ".join(NEW) + " | total |", "|---" * (len(NEW) + 2) + "|"]
        for i, o in enumerate(OLD):
            L.append(f"| {o} | " + " | ".join(str(v) for v in c[i]) + f" | {c[i].sum()} |")
        L.append("| total | " + " | ".join(str(v) for v in c.sum(0)) + f" | {c.sum()} |")
        return L
    L = ["# Evidence region labels: old fixed-cycle heuristic vs delineation mask", "",
         f"{len(chosen)} random fold-9 records (seed {args.seed}), frozen bce_full_seed42 + calibration, "
         f"ΔIG with IG_STEPS from config; delineation quality {quality_counts}. Same evidence windows, "
         "labelled both ways.", "",
         f"**{n_win - same} of {n_win} windows ({100 * (n_win - same) / n_win:.1f}%) change label** "
         "(\"U-wave/baseline\" -> \"TP/baseline\" counts as a change).", "",
         "## Confusion matrix (rows: old label, columns: new label), all records", "", *table(conf), "",
         "## Only records with quality ok", "", *table(conf_ok), "",
         "## Where |ΔIG| falls (records not failed; mean over records)", "",
         "| segment | share of total abs ΔIG | share of time |", "|---|---|---|"]
    for s in SEGMENT_NAMES:
        L.append(f"| {s} | {100 * out['dig_abs_share_by_segment_mean'][s]:.1f}% | "
                 f"{100 * out['time_share_by_segment_mean'][s]:.1f}% |")
    L.append("")
    with open(os.path.join(OUT_DIR, "region_label_change.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
