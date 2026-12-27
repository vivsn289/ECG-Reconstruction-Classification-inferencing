# scripts/freeze_for_test.py
#
# Freeze everything the single fold-10 evaluation depends on, BEFORE it runs:
# for each run, the checkpoint SHA-256 and the calibration.json (method,
# params, thresholds, its own SHA-256 and the commit it was fitted at).
#
# Writes results_term/frozen/FROZEN.md (human-readable) and
# results_term/frozen/frozen.json (read by evaluate_classifier --fold 10,
# which refuses any checkpoint/calibration pair not listed here). Commit both
# before running fold 10. Nothing listed may change after fold 10 is run.
#
# Usage:
#   python -m scripts.freeze_for_test --runs bce_full_seed42 bce_full_seed43 bce_full_seed44 --primary bce_full_seed42

import argparse
import datetime
import json
import os

from configs.config_1d import TERM_CHECKPOINT_DIR
from src_ecg_1d.training.calibration import Calibration
from src_ecg_1d.utils.checkpoints import file_sha256
from src_ecg_1d.utils.run_logging import require_clean_tree

FROZEN_DIR = os.path.join("results_term", "frozen")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--primary", required=True, help="the model carried forward (MODEL_CHECKPOINT default)")
    p.add_argument("--seed", type=int, default=0, help="provenance only")
    args = p.parse_args(argv)
    assert args.primary in args.runs
    git = require_clean_tree(False, "freezing")      # no override: the freeze must point at a commit

    if os.path.exists(os.path.join(FROZEN_DIR, "frozen.json")):
        raise SystemExit("[ERROR] results_term/frozen/frozen.json already exists; a freeze is never rewritten.")

    entries = []
    for run in args.runs:
        ck = os.path.join(TERM_CHECKPOINT_DIR, run, "best.pt")
        cal_path = os.path.join(TERM_CHECKPOINT_DIR, run, "calibration.json")
        cal = Calibration.load(cal_path, checkpoint_path=ck)            # verifies the SHA-256 link
        if cal.meta.get("fit_fold") != 9:
            raise SystemExit(f"[ERROR] {cal_path} was not fitted on fold 9")
        with open(cal_path) as f:
            cal_json = json.load(f)
        entries.append({
            "run": run, "primary": run == args.primary,
            "checkpoint": ck, "checkpoint_sha256": file_sha256(ck),
            "calibration": cal_path, "calibration_sha256": file_sha256(cal_path),
            "method": cal.method, "params": cal.params,
            "thresholds": dict(zip(cal.class_names, cal.thresholds.tolist())),
            "calibration_fitted_at_commit": cal_json["git"]["commit"],
            "calibration_json": cal_json,
        })

    frozen = {"created": datetime.datetime.now().isoformat(timespec="seconds"),
              "frozen_at_commit": git["commit"], "runs": entries,
              "rule": "Nothing listed here may be changed after the fold-10 evaluation."}
    os.makedirs(FROZEN_DIR, exist_ok=True)
    with open(os.path.join(FROZEN_DIR, "frozen.json"), "w") as f:
        json.dump(frozen, f, indent=2)

    L = ["# FROZEN: inputs of the single fold-10 evaluation", "",
         f"Frozen {frozen['created']} at commit `{git['commit']}` (clean tree, branch {git['branch']}).", "",
         "**Nothing listed here may be changed after the fold-10 evaluation.** "
         "`scripts/evaluate_classifier.py --fold 10` refuses any checkpoint/calibration pair "
         "whose SHA-256 is not in `frozen.json` next to this file.", "",
         "Everything below was chosen on PTB-XL strat_fold 9 only (training on folds 1-8): "
         "the best epoch (val macro-AUROC), the carried-forward seed, the calibration method "
         "(5-fold CV inside fold 9), its parameters, and the per-class thresholds (max fold-9 F1 "
         "of calibrated probabilities).", ""]
    for e in entries:
        L += [f"## {e['run']}{'  (primary: MODEL_CHECKPOINT default)' if e['primary'] else ''}", "",
              f"- checkpoint: `{e['checkpoint']}` (not in git; retrain with "
              f"`python -m src_ecg_1d.train_1d --run-name {e['run']} --seed {e['run'].rsplit('seed', 1)[-1]}`)",
              f"- checkpoint SHA-256: `{e['checkpoint_sha256']}`",
              f"- calibration: `{e['calibration']}`, SHA-256 `{e['calibration_sha256']}`, "
              f"fitted at commit `{e['calibration_fitted_at_commit']}`",
              f"- method: **{e['method']}**, p_c = sigmoid(a_c * z_c + b_c)", "",
              "| Class | a_c | b_c | threshold (calibrated prob) |", "|---|---|---|---|"]
        for i, c in enumerate(e["thresholds"]):
            L.append(f"| {c} | {e['params']['a'][i]:.6f} | {e['params']['b'][i]:.6f} | {e['thresholds'][c]:.6f} |")
        L += ["", "<details><summary>calibration.json contents</summary>", "", "```json",
              json.dumps(e["calibration_json"], indent=2), "```", "", "</details>", ""]
    with open(os.path.join(FROZEN_DIR, "FROZEN.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L[:12]))
    print(f"[SAVED] {FROZEN_DIR}/FROZEN.md and frozen.json; commit them before running fold 10.")


if __name__ == "__main__":
    main()
