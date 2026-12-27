# scripts/summarize_test_eval.py
#
# Tables and figures for the single fold-10 evaluation (reads only what
# evaluate_classifier --fold 10 --calibration ... --bootstrap N wrote).
#
#   results_term/eval/fold10_summary.md / .json
#     1. per-class + macro AUROC, F1 at 0.5 (raw) vs tuned thresholds
#        (calibrated), precision/recall, ECE (15 equal-width / equal-mass) and
#        Brier before vs after calibration: each seed, then mean ± std.
#     2. the primary run with 95% bootstrap CIs.
#     3. fold 9 vs fold 10 for every run (the overfitting-to-fold-9 check).
#     4. Strodthoff et al. (2021) reference rows.
#   results_term/calibration/<primary>/reliability_fold10.png
#
# Usage:
#   python -m scripts.summarize_test_eval --runs bce_full_seed42 bce_full_seed43 bce_full_seed44 --primary bce_full_seed42

import argparse
import json
import os

import numpy as np

from configs.config_1d import CLASS_NAMES
from scripts.fit_calibration import plot_reliability
from scripts.summarize_seed_runs import STRODTHOFF_2021
from src_ecg_1d.utils.run_logging import git_info

EVAL_DIR = os.path.join("results_term", "eval")
KEYS = ["macro"] + CLASS_NAMES


def load(run, fold):
    with open(os.path.join(EVAL_DIR, f"{run}_fold{fold}_metrics.json")) as f:
        return json.load(f)


def row_values(j):
    """{metric: {macro/class: value}} for one evaluation JSON."""
    raw, tuned = j["metrics"], j.get("metrics_calibrated_tuned")
    cr, cc = j["calibration_raw"], j.get("calibration_calibrated")

    def pc(m, key, macro_key):
        return {"macro": m[macro_key], **{c: m["per_class"][c][key] for c in CLASS_NAMES}}

    def cal(m, key):
        return {"macro": m[key]["macro"], **m[key]["per_class"]}

    v = {"auroc": pc(raw, "auroc", "macro_auroc"),
         "f1_raw_0p5": pc(raw, "f1", "macro_f1"),
         "precision_raw_0p5": pc(raw, "precision", "macro_precision"),
         "recall_raw_0p5": pc(raw, "recall", "macro_recall"),
         "ece_uniform_raw": cal(cr, "ece_uniform"), "ece_adaptive_raw": cal(cr, "ece_adaptive"),
         "brier_raw": cal(cr, "brier")}
    if tuned is not None:
        v.update({"f1_cal_tuned": pc(tuned, "f1", "macro_f1"),
                  "precision_cal_tuned": pc(tuned, "precision", "macro_precision"),
                  "recall_cal_tuned": pc(tuned, "recall", "macro_recall"),
                  "ece_uniform_cal": cal(cc, "ece_uniform"), "ece_adaptive_cal": cal(cc, "ece_adaptive"),
                  "brier_cal": cal(cc, "brier")})
    return v


LABELS = {
    "auroc": "AUROC", "f1_raw_0p5": "F1 @0.5 (raw)", "f1_cal_tuned": "F1 @tuned (cal.)",
    "precision_raw_0p5": "Precision @0.5 (raw)", "recall_raw_0p5": "Recall @0.5 (raw)",
    "precision_cal_tuned": "Precision @tuned", "recall_cal_tuned": "Recall @tuned",
    "ece_uniform_raw": "ECE 15 eq-width, raw", "ece_uniform_cal": "ECE 15 eq-width, cal.",
    "ece_adaptive_raw": "ECE 15 eq-mass, raw", "ece_adaptive_cal": "ECE 15 eq-mass, cal.",
    "brier_raw": "Brier, raw", "brier_cal": "Brier, cal.",
}


def table_mean_std(per_run):
    metrics = list(per_run[0].keys())
    head = "| Metric | " + " | ".join(KEYS) + " |"
    L = [head, "|---|" + "---|" * len(KEYS)]
    stats = {}
    for m in metrics:
        arr = np.array([[r[m][k] for k in KEYS] for r in per_run], dtype=float)
        mean, std = arr.mean(0), arr.std(0, ddof=1) if len(arr) > 1 else np.zeros(len(KEYS))
        stats[m] = {k: {"mean": float(a), "std": float(b)} for k, a, b in zip(KEYS, mean, std)}
        L.append(f"| {LABELS[m]} | " + " | ".join(f"{a:.3f} ± {b:.3f}" for a, b in zip(mean, std)) + " |")
    return L, stats


def table_per_run(runs, per_run, metrics):
    L = []
    for m in metrics:
        L += [f"**{LABELS[m]}**", "", "| Run | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
        for run, r in zip(runs, per_run):
            L.append(f"| {run} | " + " | ".join(f"{r[m][k]:.3f}" for k in KEYS) + " |")
        L.append("")
    return L


def table_ci(j):
    b = j["bootstrap"]
    names = [("auroc", "AUROC"), ("f1_raw_0p5", "F1 @0.5 (raw)"), ("f1_calibrated_tuned", "F1 @tuned (cal.)"),
             ("ece_uniform_raw", "ECE 15 eq-width, raw"), ("ece_uniform_calibrated", "ECE 15 eq-width, cal."),
             ("ece_adaptive_raw", "ECE 15 eq-mass, raw"), ("ece_adaptive_calibrated", "ECE 15 eq-mass, cal."),
             ("brier_raw", "Brier, raw"), ("brier_calibrated", "Brier, cal.")]
    L = ["| Metric | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for key, lab in names:
        L.append(f"| {lab} | " + " | ".join(
            f"{b[key][k]['point']:.3f} [{b[key][k]['lo']:.3f}, {b[key][k]['hi']:.3f}]" for k in KEYS) + " |")
    return L


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--primary", required=True)
    p.add_argument("--seed", type=int, default=0, help="provenance only")
    args = p.parse_args(argv)

    j10 = [load(r, 10) for r in args.runs]
    j9 = [load(r, 9) for r in args.runs]
    for j in j10:
        assert j["calibration_file"]["method"] and j["frozen_entry"] is not None, "fold-10 run without freeze"
    v10 = [row_values(j) for j in j10]
    n10 = j10[0]["metrics"]["n_samples"]

    L = ["# Fold-10 (test) evaluation, run once after freezing", "",
         f"PTB-XL strat_fold 10, {n10} records with at least one superdiagnostic label; "
         "training on folds 1-8; best epoch, seed, calibration (Platt) and per-class thresholds all "
         "chosen on fold 9 and frozen in `results_term/frozen/FROZEN.md` before this run.", "",
         "Raw = sigmoid of the logits (pos_weight-inflated); cal. = Platt-calibrated; tuned = per-class "
         "thresholds maximising fold-9 F1 of calibrated probabilities.", "",
         f"## 1. Mean ± std across {len(args.runs)} seeds (sample std)", ""]
    t, stats = table_mean_std(v10)
    L += t + ["", "### Per seed", ""]
    L += table_per_run(args.runs, v10, ["auroc", "f1_raw_0p5", "f1_cal_tuned", "ece_uniform_raw",
                                        "ece_uniform_cal", "brier_raw", "brier_cal"])
    prim = j10[args.runs.index(args.primary)]
    L += [f"## 2. {args.primary} (primary) with 95% bootstrap CIs", "",
          f"{prim['bootstrap']['_note']}", ""] + table_ci(prim) + [""]

    L += ["## 3. Fold 9 (validation) vs fold 10 (test)", "",
          "| Run | macro-AUROC f9 | macro-AUROC f10 | macro-F1@0.5 raw f9 | f10 | macro-F1@tuned f9 (in-sample) | f10 | ECE-w cal f9 (held-out CV) | f10 |",
          "|---|---|---|---|---|---|---|---|---|"]
    cmp_rows = []
    for run, a, b in zip(args.runs, j9, j10):
        with open(os.path.join("results_term", "calibration", run, "calibration_report.json")) as f:
            rep = json.load(f)
        f9_tuned = rep["fold9_insample"]["macro_f1_calibrated_tuned"]
        f9_ece = rep["comparison"][rep["method_used"]]["oof_pooled"]["ece_uniform"]
        row = [a["metrics"]["macro_auroc"], b["metrics"]["macro_auroc"], a["metrics"]["macro_f1"],
               b["metrics"]["macro_f1"], f9_tuned, b["metrics_calibrated_tuned"]["macro_f1"],
               f9_ece, b["calibration_calibrated"]["ece_uniform"]["macro"]]
        cmp_rows.append(dict(run=run, values=row))
        L.append(f"| {run} | " + " | ".join(f"{x:.3f}" for x in row) + " |")

    L += ["", "## 4. Reference: Strodthoff et al. (2021)", "",
          "| Model | super-diag. macro AUC (test, ± max dev. of 95% bootstrap CI) |", "|---|---|"]
    for name, auc, dev in STRODTHOFF_2021:
        L.append(f"| {name.replace('Strodthoff et al. 2021: ', '')} | {auc:.3f} (±{dev:.3f}) |")
    m = stats["auroc"]["macro"]
    pa = prim["bootstrap"]["auroc"]["macro"]
    L += [f"| **ours, mean ± std over {len(args.runs)} seeds** | **{m['mean']:.3f} ± {m['std']:.3f}** |",
          f"| **ours, {args.primary}** | **{pa['point']:.3f} [{pa['lo']:.3f}, {pa['hi']:.3f}]** |", ""]

    out = os.path.join(EVAL_DIR, "fold10_summary")
    with open(out + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    with open(out + ".json", "w") as f:
        json.dump({"runs": args.runs, "primary": args.primary, "mean_std": stats,
                   "per_run": dict(zip(args.runs, v10)), "fold9_vs_fold10": cmp_rows,
                   "primary_bootstrap": prim["bootstrap"], "git": git_info()}, f, indent=2)

    d = np.load(prim["outputs"]["npz"])
    plot_reliability(d["labels"], d["probs"], d["calibrated_probs"], "platt",
                     os.path.join("results_term", "calibration", args.primary, "reliability_fold10.png"),
                     f"{args.primary}, fold 10 (test): raw vs frozen fold-9 Platt calibration")
    print("\n".join(L))
    print(f"[SAVED] {out}.md / .json, reliability_fold10.png")


if __name__ == "__main__":
    main()
