# scripts/select_rag_sets.py
#
# Fixed record sets for the rag_dev_v3 verifier development (fold 9 only):
#   set A  20 records: DEVELOP the verifier's negation / method-remark rules here
#   set B  20 records: MEASURE false-fail / false-pass rates here, no changes after
# Stratified by predicted class (calibrated top-1, the class ΔIG explains):
# 4 records per class per set. Rule: fold-9 records minus the 5 rag_dev
# records, grouped by predicted class; each group shuffled with numpy
# default_rng(seed) (one generator, classes in CLASS_NAMES order); the first
# 4 go to A, the next 4 to B. All delineation qualities are eligible.
# Predictions come from results_term/eval/<run>_fold9.npz (window logits;
# one 10-s window per record) through the frozen calibration, exactly as
# training/calibration.record_prediction; the file's SHA-256 is recorded.
#
#   python -m scripts.select_rag_sets --seed 0
# Output: results_term/rag_dev_v3/sets.json (+ run_config.json next to it)

import argparse
import json
import os
import sys

import numpy as np

from configs.config_1d import CLASS_NAMES, MODEL_CHECKPOINT
from src_ecg_1d.training.calibration import load_calibration_for_checkpoint, record_prediction
from src_ecg_1d.utils.checkpoints import file_sha256
from src_ecg_1d.utils.run_logging import require_clean_tree, save_run_config

ORIGINAL_5 = [21837, 2727, 3433, 17165, 7856]           # results_term/rag_dev, rag_dev_v2
PER_CLASS = 4
RULE = ("fold-9 records minus the 5 rag_dev records, grouped by calibrated predicted class; each group shuffled "
        "with numpy default_rng(seed) (one generator, classes in CLASS_NAMES order); first 4 -> A, next 4 -> B; "
        "all delineation qualities eligible")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fixed fold-9 record sets A / B for rag_dev_v3 (" + RULE + ")")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    ap.add_argument("--out", default=os.path.join("results_term", "rag_dev_v3"))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    git = require_clean_tree(args.allow_dirty, "select_rag_sets")
    run = os.path.basename(os.path.dirname(args.checkpoint))
    npz = os.path.join("results_term", "eval", f"{run}_fold9.npz")
    if not os.path.exists(npz):
        sys.exit(f"{npz} missing: python -m scripts.evaluate_classifier --fold 9 (about 15 s)")
    z = np.load(npz, allow_pickle=True)
    cal = load_calibration_for_checkpoint(args.checkpoint)
    ids = z["ecg_ids"].astype(int)
    wl, wri = z["window_logits"], z["window_record_index"]
    pred = {}
    for i, eid in enumerate(ids):
        rp = record_prediction(wl[wri == i], cal)
        pred[int(eid)] = rp["pred_class_name"]
    rng = np.random.default_rng(args.seed)
    sets = {"A": [], "B": []}
    by_class = {}
    for c in CLASS_NAMES:
        pool = sorted(e for e, p in pred.items() if p == c and e not in ORIGINAL_5)
        order = [pool[i] for i in rng.permutation(len(pool))]
        if len(order) < 2 * PER_CLASS:
            sys.exit(f"only {len(order)} fold-9 records predicted {c}")
        sets["A"] += order[:PER_CLASS]
        sets["B"] += order[PER_CLASS:2 * PER_CLASS]
        by_class[c] = {"A": order[:PER_CLASS], "B": order[PER_CLASS:2 * PER_CLASS], "pool": len(pool)}
    out = {"seed": args.seed, "fold": 9, "rule": RULE,
           "original_5": ORIGINAL_5, "A": sets["A"], "B": sets["B"], "by_predicted_class": by_class,
           "predictions_from": npz, "predictions_sha256": file_sha256(npz),
           "checkpoint_sha256": file_sha256(args.checkpoint)}
    assert not set(out["A"]) & set(out["B"]) and not (set(out["A"]) | set(out["B"])) & set(ORIGINAL_5)
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, "sets.json"), "w"), indent=2)
    save_run_config(os.path.join(args.out, "sets_run"), vars(args), {"git_at_start": git})
    print(json.dumps({k: out[k] for k in ("A", "B")}, indent=1))
    print({c: v["pool"] for c, v in by_class.items()})


if __name__ == "__main__":
    main()
