# scripts/evaluate_classifier.py
#
# Evaluate a classifier checkpoint on one PTB-XL strat_fold and save
# everything later steps need (calibration, thresholds, tables):
#
#   results_term/eval/<run_name>_fold<k>.npz
#       ecg_ids              (R,)     record ids, in PTB-XL CSV order
#       labels               (R, C)   multi-hot ground truth
#       probs                (R, C)   record-level probabilities = mean of the
#                                     record's window probabilities (metrics use these)
#       logits               (R, C)   mean of the record's window logits
#       windows_per_record   (R,)
#       window_logits        (W, C)   raw per-window logits
#       window_probs         (W, C)   sigmoid(window_logits)
#       window_record_index  (W,)     row in the record arrays each window belongs to
#       class_names          (C,)
#       calibrated_probs     (R, C)   only with --calibration: mean of calibrated window probs
#   results_term/eval/<run_name>_fold<k>_metrics.json
#       "metrics": macro / per-class AUROC, F1, precision, recall on the raw
#       sigmoid probabilities at --threshold (0.5); "calibration_raw":
#       ECE (15 equal-width and 15 equal-mass bins), Brier, NLL of the raw
#       probabilities. With --calibration also "metrics_calibrated_tuned"
#       (calibrated probs, fold-9 per-class thresholds), "metrics_calibrated_0p5"
#       and "calibration_calibrated". With --bootstrap N, 95% percentile CIs
#       over records. Plus the window-aggregation rule and window counts,
#       checkpoint identity (path, SHA-256, training metadata), git commit,
#       args and config.
#
# Fold discipline: default fold is 9 (validation). Fold 10 is the test fold:
# it is evaluated only when --fold 10 is passed explicitly, only with a
# frozen --calibration, only from a clean git tree, and only once per run
# name (an existing fold-10 result is never overwritten).
#
# Reportable runs need a clean working tree (CLAUDE.md); --allow-dirty is
# for development and is refused on fold 10.
#
# The legacy checkpoints/best_model.pt (or any file with its SHA-256) has
# seen folds 9/10: loading it raises ContaminatedCheckpointError unless
# --allow-legacy is passed, and then the outputs are marked contaminated.
#
# Usage (from the repo root):
#   python -m scripts.evaluate_classifier --checkpoint checkpoints/term/bce_full_seed42/best.pt
#   python -m scripts.evaluate_classifier --checkpoint ... --calibration checkpoints/term/<run>/calibration.json \
#       --fold 10 --bootstrap 1000                                     # final test, once

import argparse
import datetime
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

from configs.config_1d import (
    CLASS_NAMES,
    DATA_ROOT,
    LABEL_ENCODER,
    MODEL_CHECKPOINT,
    NUM_CLASSES,
    PREDICTION_THRESHOLD,
    SAMPLING_RATE,
    STRIDE,
    WINDOW_SIZE,
)
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.data.windowing import sliding_window
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.training.calibration import Calibration, bootstrap_ci, calibration_metrics, ece_per_class
from src_ecg_1d.training.metrics import classification_metrics, per_class_auroc, per_class_f1
from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

OUT_DIR = os.path.join("results_term", "eval")
TEST_FOLD = 10
FROZEN_JSON = os.path.join("results_term", "frozen", "frozen.json")


def check_frozen(checkpoint, calibration_path):
    """Fold 10 only: the checkpoint/calibration pair must be listed in the
    COMMITTED results_term/frozen/frozen.json (scripts.freeze_for_test)."""
    import subprocess
    if not os.path.exists(FROZEN_JSON):
        raise SystemExit(f"[ERROR] fold 10 needs a freeze first: {FROZEN_JSON} not found "
                         "(python -m scripts.freeze_for_test ...).")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", FROZEN_JSON], capture_output=True).returncode == 0
    unchanged = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", os.path.dirname(FROZEN_JSON)]).returncode == 0
    if not (tracked and unchanged):
        raise SystemExit(f"[ERROR] {FROZEN_JSON} must be committed and unmodified before fold 10.")
    with open(FROZEN_JSON) as f:
        frozen = json.load(f)
    ck, cal = file_sha256(checkpoint), file_sha256(calibration_path)
    for e in frozen["runs"]:
        if e["checkpoint_sha256"] == ck and e["calibration_sha256"] == cal:
            return e
    raise SystemExit(f"[ERROR] {checkpoint} + {calibration_path} are not the frozen pair in {FROZEN_JSON}.")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on one PTB-XL strat_fold.")
    p.add_argument("--checkpoint", default=MODEL_CHECKPOINT,
                   help="default: configs.config_1d.MODEL_CHECKPOINT (env ECG_CHECKPOINT overrides)")
    p.add_argument("--fold", type=int, default=9, choices=range(1, 11), metavar="{1..10}",
                   help="strat_fold to evaluate (default 9 = validation; 10 = test, explicit only)")
    p.add_argument("--run-name", default=None,
                   help="output prefix (default: run_name stored in the checkpoint, else its folder name)")
    p.add_argument("--threshold", type=float, default=PREDICTION_THRESHOLD,
                   help="single decision threshold for F1/precision/recall (default %(default)s)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0,
                   help="recorded for provenance; evaluation itself has no randomness")
    p.add_argument("--allow-legacy", action="store_true",
                   help="permit the contaminated legacy checkpoint (debugging only; never report)")
    p.add_argument("--calibration", default=None,
                   help="calibration.json (from scripts.fit_calibration) to apply; required for fold 10")
    p.add_argument("--bootstrap", type=int, default=0,
                   help="number of bootstrap resamples (over records) for 95%% CIs; 0 = none")
    p.add_argument("--allow-dirty", action="store_true",
                   help="development only: allow uncommitted changes (refused on fold 10)")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--max-records", type=int, default=None, help="debug/tests only: first N records of the fold")
    return p.parse_args(argv)


def build_windows(loader, records):
    """Same preprocessing as ECGWindowDataset(transform=None): raw signal,
    sliding windows of WINDOW_SIZE with STRIDE, float32."""
    windows, owner, labels = [], [], np.zeros((len(records), NUM_CLASSES), dtype=np.int64)
    for i, rec in enumerate(records):
        ecg = loader.load_ecg(rec["record_path"])
        w = sliding_window(ecg, window_size=WINDOW_SIZE, stride=STRIDE)
        if not w:
            raise ValueError(f"record {rec['ecg_id']} is shorter than one window ({ecg.shape[1]} < {WINDOW_SIZE})")
        windows.extend(w)
        owner.extend([i] * len(w))
        for c in rec["labels"]:
            labels[i, LABEL_ENCODER[c]] = 1
    return np.stack(windows).astype(np.float32), np.asarray(owner), labels


@torch.no_grad()
def predict_logits(model, windows, device, batch_size):
    out = []
    for i in range(0, len(windows), batch_size):
        x = torch.from_numpy(windows[i:i + batch_size]).to(device)
        out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def aggregate_by_record(window_values, owner, n_records):
    """Mean over each record's windows -> (n_records, C)."""
    sums = np.zeros((n_records, window_values.shape[1]), dtype=np.float64)
    np.add.at(sums, owner, window_values)
    counts = np.bincount(owner, minlength=n_records)
    return sums / counts[:, None], counts


def _jsonable(d):
    """calibration_metrics() output with numpy arrays turned into {class: value}."""
    return {k: {"macro": v["macro"], "per_class": dict(zip(CLASS_NAMES, map(float, v["per_class"])))}
            for k, v in d.items()}


def bootstrap_block(labels, probs, cal_probs, threshold, tuned, n_boot, seed):
    """95% percentile bootstrap CIs over records for the headline numbers.

    Each statistic is a vector [macro, per-class...] so per-class CIs come
    from the same resamples.
    """
    def vec(per):
        return np.r_[np.nanmean(per), per]

    stats = {
        "auroc": lambda y, p: vec(per_class_auroc(y, p)),
        "f1_raw_0p5": lambda y, p: vec(per_class_f1(y, p, threshold)),
        "ece_uniform_raw": lambda y, p: vec(ece_per_class(y, p, 15, "uniform")),
        "ece_adaptive_raw": lambda y, p: vec(ece_per_class(y, p, 15, "adaptive")),
        "brier_raw": lambda y, p: vec(((p - y) ** 2).mean(0)),
    }
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # a resample can miss a class -> NaN AUROC, ignored by nanpercentile
        for name, fn in stats.items():
            out[name] = _ci_dict(*bootstrap_ci(fn, labels, probs, n_boot, seed))
        if cal_probs is not None:
            cal_stats = {
                "f1_calibrated_tuned": lambda y, p: vec(per_class_f1(y, p, tuned)),
                "ece_uniform_calibrated": stats["ece_uniform_raw"],
                "ece_adaptive_calibrated": stats["ece_adaptive_raw"],
                "brier_calibrated": stats["brier_raw"],
            }
            for name, fn in cal_stats.items():
                out[name] = _ci_dict(*bootstrap_ci(fn, labels, cal_probs, n_boot, seed))
    out["_note"] = (f"{n_boot} percentile-bootstrap resamples of records (seed {seed}); boot_mean - point is the "
                    "bootstrap bias estimate (upward for ECE); raw and calibrated "
                    "statistics use the same resample indices. Thresholds and calibration are fixed "
                    "(fold 9), so these CIs cover test-set sampling only, not refitting.")
    return out


def _ci_dict(point, lo, hi, boot_mean):
    keys = ["macro"] + list(CLASS_NAMES)
    return {k: {"point": float(a), "lo": float(b), "hi": float(c), "boot_mean": float(m)}
            for k, a, b, c, m in zip(keys, point, lo, hi, boot_mean)}


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Refuse the legacy checkpoint before touching any data.
    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    meta = load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=not args.allow_legacy)
    model.to(device).eval()

    if args.fold == TEST_FOLD:
        if args.allow_dirty:
            raise SystemExit("[ERROR] --allow-dirty is not allowed on fold 10.")
        if not args.calibration:
            raise SystemExit("[ERROR] fold 10 is evaluated only with frozen calibration: pass --calibration.")
        if args.max_records:
            raise SystemExit("[ERROR] --max-records is not allowed on fold 10.")
    git_at_start = require_clean_tree(args.allow_dirty, f"evaluation on fold {args.fold}")
    frozen_entry = check_frozen(args.checkpoint, args.calibration) if args.fold == TEST_FOLD else None
    calibration = None
    if args.calibration:
        calibration = Calibration.load(args.calibration, checkpoint_path=args.checkpoint)   # sha256 must match
        if calibration.meta.get("fit_fold") != 9:
            raise SystemExit(f"[ERROR] {args.calibration} was not fitted on fold 9.")

    run_name = args.run_name or meta.get("run_name") or os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
    if meta["contaminated"]:
        run_name = f"LEGACY_CONTAMINATED_{run_name}"
    stem = os.path.join(args.out_dir, f"{run_name}_fold{args.fold}")
    if args.fold == TEST_FOLD and os.path.exists(stem + "_metrics.json"):
        raise SystemExit(f"[ERROR] {stem}_metrics.json exists: fold 10 is evaluated once per model. "
                         "Not overwriting it.")

    if args.fold == TEST_FOLD:
        print("[NOTICE] Evaluating on fold 10 (TEST). Do this once, with frozen calibration/thresholds.")
    elif args.fold <= 8:
        print(f"[NOTICE] fold {args.fold} is a TRAINING fold; these numbers are not held-out.")

    t0 = time.perf_counter()
    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    records = [r for r in loader.get_records() if r["strat_fold"] == args.fold]
    if args.max_records:
        records = records[: args.max_records]
    windows, owner, labels = build_windows(loader, records)
    print(f"[DATA] fold {args.fold}: {len(records)} records, {len(windows)} windows "
          f"({time.perf_counter() - t0:.0f}s)")

    t0 = time.perf_counter()
    window_logits = predict_logits(model, windows, device, args.batch_size)
    window_probs = 1.0 / (1.0 + np.exp(-window_logits.astype(np.float64)))
    probs, counts = aggregate_by_record(window_probs, owner, len(records))
    logits, _ = aggregate_by_record(window_logits.astype(np.float64), owner, len(records))
    print(f"[MODEL] inference {time.perf_counter() - t0:.1f}s on {device}")

    wpr = {str(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))}
    aggregation = {
        "rule": "record probability = mean of the record's window probabilities; "
                "record logit = mean of window logits (saved for calibration). "
                "Metrics are computed on record probabilities.",
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "n_windows": int(len(windows)),
        "windows_per_record_histogram": wpr,
        "windows_per_record_min": int(counts.min()),
        "windows_per_record_max": int(counts.max()),
        "windows_per_record_mean": float(counts.mean()),
    }
    print(f"[AGG] windows per record: {wpr} (record prob = mean of window probs)")

    metrics = classification_metrics(labels, probs, CLASS_NAMES, thresholds=args.threshold)
    calib_raw = _jsonable(calibration_metrics(labels, probs))
    extra = {"calibration_raw": calib_raw}
    cal_probs = None
    if calibration is not None:
        cal_window = calibration.probs(window_logits)
        cal_probs, _ = aggregate_by_record(cal_window, owner, len(records))
        extra.update({
            "calibration_file": {"path": args.calibration, "method": calibration.method,
                                 "params": calibration.params,
                                 "thresholds": dict(zip(CLASS_NAMES, calibration.thresholds.tolist()))},
            "metrics_calibrated_tuned": classification_metrics(labels, cal_probs, CLASS_NAMES,
                                                               thresholds=calibration.thresholds),
            "metrics_calibrated_0p5": classification_metrics(labels, cal_probs, CLASS_NAMES, thresholds=0.5),
            "calibration_calibrated": _jsonable(calibration_metrics(labels, cal_probs)),
        })
    if args.bootstrap:
        t0 = time.perf_counter()
        extra["bootstrap"] = bootstrap_block(labels, probs, cal_probs, args.threshold,
                                             None if calibration is None else calibration.thresholds,
                                             args.bootstrap, args.seed)
        print(f"[BOOT] {args.bootstrap} resamples in {time.perf_counter() - t0:.0f}s")

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez_compressed(
        stem + ".npz",
        ecg_ids=np.asarray([r["ecg_id"] for r in records]),
        labels=labels,
        probs=probs,
        logits=logits,
        windows_per_record=counts,
        window_logits=window_logits,
        window_probs=window_probs,
        window_record_index=owner,
        class_names=np.asarray(CLASS_NAMES),
        **({} if cal_probs is None else {"calibrated_probs": cal_probs}),
    )
    report = {
        "run_name": run_name,
        "fold": args.fold,
        "contaminated_checkpoint": meta["contaminated"],
        "checkpoint": {
            "path": args.checkpoint,
            "sha256": file_sha256(args.checkpoint),
            "meta": {k: v for k, v in meta.items() if k not in ("checkpoint_path",)},
        },
        "aggregation": aggregation,
        "metrics": metrics,
        **extra,
        "provenance": {
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
            "args": vars(args),
            "git": git_at_start,
            "device": str(device),
            "config_1d": config_snapshot(),
        },
        "outputs": {"npz": stem + ".npz"},
        "frozen_entry": None if frozen_entry is None else {
            k: frozen_entry[k] for k in ("run", "checkpoint_sha256", "calibration_sha256")},
    }
    with open(stem + "_metrics.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"[RESULT] fold {args.fold} | macro-AUROC {metrics['macro_auroc']:.4f} | "
          f"macro-F1@{args.threshold:g} {metrics['macro_f1']:.4f}")
    for c, m in metrics["per_class"].items():
        auc = "  n/a " if m["auroc"] is None else f"{m['auroc']:.4f}"
        print(f"  {c:5s} AUROC {auc}  F1 {m['f1']:.4f}  P {m['precision']:.4f}  "
              f"R {m['recall']:.4f}  n+ {m['support']}")
    print(f"  ECE (15 equal-width) raw: {calib_raw['ece_uniform']['macro']:.4f}  "
          f"Brier raw: {calib_raw['brier']['macro']:.4f}")
    if calibration is not None:
        mt, cc = extra["metrics_calibrated_tuned"], extra["calibration_calibrated"]
        print(f"[CALIBRATED {calibration.method}] macro-F1@tuned {mt['macro_f1']:.4f} | "
              f"ECE (15 equal-width) {cc['ece_uniform']['macro']:.4f} | Brier {cc['brier']['macro']:.4f}")
    print(f"[SAVED] {stem}.npz\n[SAVED] {stem}_metrics.json")
    return report


if __name__ == "__main__":
    main()
