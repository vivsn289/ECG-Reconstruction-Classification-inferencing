# scripts/faithfulness_fold9_stats.py
#
# Fold-9 facts that fix two choices of the faithfulness protocol BEFORE any
# fold-10 attribution is computed:
#   1. Runner-up check: how often is the calibrated runner-up probability
#      below 0.1? (> 30 % of records would make the confusable-class variant
#      mandatory.)
#   2. The most clinically confusable class per predicted class: among fold-9
#      records whose top-1 calibrated prediction is c but whose true labels do
#      NOT include c, the most frequent true class (directional confusion
#      matrix C[pred, true]).
# Uses the saved fold-9 window logits (scripts/evaluate_classifier.py) and the
# frozen calibration. Output: results_term/faithfulness/fold9_runner_up.{json,md}.
#
# Usage: python -m scripts.faithfulness_fold9_stats --seed 0

import argparse
import json
import os
import sys

import numpy as np

from configs.config_1d import CLASS_NAMES, MODEL_CHECKPOINT
from src_ecg_1d.evaluation.faithfulness import CONFUSABLE
from src_ecg_1d.training.calibration import load_calibration_for_checkpoint
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

OUT = os.path.join("results_term", "faithfulness")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="unused (no randomness); script convention")
    p.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)
    git = require_clean_tree(args.allow_dirty, "fold-9 runner-up stats")
    run = os.path.basename(os.path.dirname(args.checkpoint))
    z = np.load(os.path.join("results_term", "eval", f"{run}_fold9.npz"))
    cal = load_calibration_for_checkpoint(args.checkpoint)
    probs = cal.probs(z["window_logits"].astype(np.float64))      # one window per record at 100 Hz
    y = z["labels"]
    order = np.argsort(-probs, 1, kind="mergesort")
    top, ru = order[:, 0], order[:, 1]
    pru = probs[np.arange(len(probs)), ru]
    C = np.zeros((5, 5), int)
    for i in range(len(probs)):
        if y[i, top[i]] == 0:
            C[top[i]] += y[i].astype(int)
    derived = {CLASS_NAMES[c]: CLASS_NAMES[int(np.argmax(np.where(np.arange(5) == c, -1, C[c])))] for c in range(5)}
    out = {"n_records": int(len(probs)), "frac_runner_up_lt_0.1": float(np.mean(pru < 0.1)),
           "by_pred": {CLASS_NAMES[c]: {"n": int((top == c).sum()), "frac_runner_up_lt_0.1": float(np.mean(pru[top == c] < 0.1))}
                       for c in range(5)},
           "rule": "confusable variant mandatory if > 30% of records have runner-up probability < 0.1",
           "triggered": bool(np.mean(pru < 0.1) > 0.30),
           "confusion_pred_true_when_top1_wrong": C.tolist(), "confusable_derived": derived,
           "confusable_in_code": CONFUSABLE, "matches_code": derived == CONFUSABLE,
           "pred_x_runner_up": np.array([[int(((top == a) & (ru == b)).sum()) for b in range(5)] for a in range(5)]).tolist(),
           "git": git, "args": vars(args), "command": " ".join(sys.argv), "config_1d": config_snapshot()}
    assert out["matches_code"], f"CONFUSABLE in faithfulness.py {CONFUSABLE} != derived {derived}"
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "fold9_runner_up.json"), "w"), indent=2)
    L = ["# Fold-9 runner-up statistics and confusable classes", "",
         f"{len(probs)} fold-9 records, frozen Platt calibration of {run}.", "",
         f"Runner-up calibrated probability < 0.1: **{100 * out['frac_runner_up_lt_0.1']:.1f}%** of records "
         f"(rule: > 30% makes the confusable variant mandatory → {'triggered' if out['triggered'] else 'not triggered'}).", "",
         "| predicted class | n | runner-up < 0.1 | confusable class |", "|---|---|---|---|"]
    for c in CLASS_NAMES:
        b = out["by_pred"][c]
        L.append(f"| {c} | {b['n']} | {100 * b['frac_runner_up_lt_0.1']:.0f}% | {derived[c]} |")
    L += ["", "Directional confusion C[pred, true] over fold-9 records whose top-1 class is NOT among their true labels "
          "(rows: predicted, columns: true labels present; a multi-label record counts in each of its classes):", "",
          "| pred \\ true | " + " | ".join(CLASS_NAMES) + " |", "|---|" + "---|" * 5]
    for c in range(5):
        L.append(f"| {CLASS_NAMES[c]} | " + " | ".join(str(v) for v in C[c]) + " |")
    L += ["", "Confusable(c) = argmax over c' ≠ c of C[c, c']. HYP → STTC rests on few records (7 vs 5).", ""]
    open(os.path.join(OUT, "fold9_runner_up.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
