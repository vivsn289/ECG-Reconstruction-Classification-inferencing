# scripts/fit_calibration.py
#
# Fit post-hoc calibration + per-class decision thresholds for one checkpoint,
# on fold 9 ONLY, from the logits saved by scripts/evaluate_classifier.py.
#
# 1. Method comparison by 5-fold cross-validation INSIDE fold 9: for each of
#    none / temperature / class_temperature / platt, fit on 4/5 of the fold-9
#    records and score the held-out 1/5 (NLL, Brier, ECE). Every record is
#    scored exactly once by a model that did not see it.
# 2. Selection rule, fixed before looking at results: walk from the simplest
#    method (fewest parameters) upwards; a more complex method replaces the
#    current choice only if it is CLEARLY better on held-out macro NLL:
#    better in >= 4 of 5 folds AND mean paired improvement > 2 standard errors.
#    (--method forces a method, e.g. to fit seeds 43/44 "the same way" as 42;
#    the CV comparison is still run and reported.)
# 3. Fit the chosen method on all of fold 9; choose per-class thresholds that
#    maximise fold-9 F1 of the CALIBRATED probabilities.
# 4. Write checkpoints/term/<run>/calibration.json (method, params, thresholds,
#    fold, checkpoint SHA-256, git commit) and results_term/calibration/<run>/
#    (comparison tables, per-class calibration metrics with bootstrap CIs,
#    reliability diagrams, and how many fold-9 records change predicted /
#    runner-up class).
#
# Usage:
#   python -m scripts.fit_calibration --checkpoint checkpoints/term/bce_full_seed42/best.pt
#   python -m scripts.fit_calibration --checkpoint checkpoints/term/bce_full_seed43/best.pt --method platt

import argparse
import datetime
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from configs.config_1d import CLASS_NAMES, MODEL_CHECKPOINT  # noqa: E402
from src_ecg_1d.training.calibration import (  # noqa: E402
    METHODS,
    Calibration,
    apply_calibration,
    best_f1_thresholds,
    bootstrap_ci,
    calibration_metrics,
    calibration_path_for,
    ece_per_class,
    fit_calibration,
    n_params,
    reliability_curve,
)
from src_ecg_1d.training.metrics import per_class_auroc, per_class_precision_recall_f1  # noqa: E402
from src_ecg_1d.utils.checkpoints import file_sha256  # noqa: E402
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree  # noqa: E402

FIT_FOLD = 9
EVAL_DIR = os.path.join("results_term", "eval")
OUT_ROOT = os.path.join("results_term", "calibration")
C_RAW, C_CAL, INK, INK2, GRID = "#f47230", "#257de0", "#191919", "#666666", "#e6e6e6"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Fit calibration + thresholds on fold 9.")
    p.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    p.add_argument("--method", default="auto", choices=("auto",) + METHODS)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="CV split and bootstrap seed")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--allow-dirty", action="store_true",
                   help="development only: allow uncommitted changes (results must not be reported)")
    return p.parse_args(argv)


def load_fold9(checkpoint, allow_dirty):
    """The fold-9 eval outputs for this checkpoint, checked to be the right ones."""
    sha = file_sha256(checkpoint)
    candidates = [f for f in os.listdir(EVAL_DIR) if f.endswith(f"_fold{FIT_FOLD}_metrics.json")]
    for f in sorted(candidates):
        with open(os.path.join(EVAL_DIR, f)) as fh:
            j = json.load(fh)
        if j["checkpoint"]["sha256"] == sha and j["fold"] == FIT_FOLD and not j["contaminated_checkpoint"]:
            if j["provenance"]["git"]["dirty"] and not allow_dirty:
                raise SystemExit(f"[ERROR] {f} was produced from a dirty tree; re-run evaluate_classifier "
                                 "from a clean commit (or pass --allow-dirty for development).")
            npz = j["outputs"]["npz"]
            return j, np.load(npz), npz, sha
    raise SystemExit(f"[ERROR] no fold-{FIT_FOLD} evaluation of {checkpoint} (sha {sha[:12]}) in {EVAL_DIR}; run\n"
                     f"  python -m scripts.evaluate_classifier --checkpoint {checkpoint}")


def cv_compare(z_win, y_win, rec_of_win, n_records, k, seed):
    """Out-of-fold predictions and per-fold scores for every method.

    Splits are over RECORDS (windows of a record stay together); calibration
    is fitted and applied per window, and record probability = mean of its
    calibrated window probabilities, as everywhere else.
    """
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    y_rec = np.zeros((n_records, y_win.shape[1]))
    y_rec[rec_of_win] = y_win
    oof = {m: np.zeros(y_rec.shape) for m in METHODS}
    oof_pred_tuned = {m: np.zeros(y_rec.shape, dtype=int) for m in METHODS}
    fold_scores = {m: [] for m in METHODS}
    fold_params = {m: [] for m in METHODS}
    for train_rec, test_rec in kf.split(np.arange(n_records)):
        tr_w, te_w = np.isin(rec_of_win, train_rec), np.isin(rec_of_win, test_rec)
        for m in METHODS:
            params = fit_calibration(z_win[tr_w], y_win[tr_w], m)
            fold_params[m].append(params)
            p_tr = _record_mean(apply_calibration(z_win[tr_w], m, params), rec_of_win[tr_w], n_records)[train_rec]
            p_te = _record_mean(apply_calibration(z_win[te_w], m, params), rec_of_win[te_w], n_records)[test_rec]
            oof[m][test_rec] = p_te
            th, _ = best_f1_thresholds(y_rec[train_rec], p_tr)       # thresholds also from the 4/5 only
            oof_pred_tuned[m][test_rec] = (p_te >= th).astype(int)
            cm = calibration_metrics(y_rec[test_rec], p_te)
            fold_scores[m].append({k2: v["macro"] for k2, v in cm.items()})
    return y_rec, oof, oof_pred_tuned, fold_scores, fold_params


def _record_mean(p_win, rec_of_win, n_records):
    s = np.zeros((n_records, p_win.shape[1]))
    np.add.at(s, rec_of_win, p_win)
    cnt = np.bincount(rec_of_win, minlength=n_records)
    return s / np.maximum(cnt, 1)[:, None]


def select_method(fold_scores, k):
    """Simplest method that no more complex method clearly beats (held-out macro NLL)."""
    nll = {m: np.array([s["nll"] for s in fold_scores[m]]) for m in METHODS}
    current, steps = "none", []
    for cand in METHODS[1:]:
        d = nll[current] - nll[cand]                   # > 0: candidate better on that fold
        se = d.std(ddof=1) / np.sqrt(k)
        wins = int((d > 0).sum())
        clearly = bool(d.mean() > 0 and wins >= k - 1 and d.mean() > 2 * se)
        steps.append({"current": current, "candidate": cand, "mean_nll_improvement": float(d.mean()),
                      "se": float(se), "folds_better": wins, "clearly_better": clearly})
        if clearly:
            current = cand
    return current, steps


def f1_from_preds(y, pred):
    tp = ((pred == 1) & (y == 1)).sum(0)
    return 2 * tp / np.maximum(2 * tp + ((pred == 1) & (y == 0)).sum(0) + ((pred == 0) & (y == 1)).sum(0), 1)


def ranking_changes(p_raw, p_cal):
    o_raw, o_cal = np.argsort(-p_raw, 1, kind="mergesort"), np.argsort(-p_cal, 1, kind="mergesort")
    pred = o_raw[:, 0] != o_cal[:, 0]
    runner = o_raw[:, 1] != o_cal[:, 1]
    pair = (o_raw[:, 0] != o_cal[:, 0]) | (o_raw[:, 1] != o_cal[:, 1])
    trans = {}
    for a, b in zip(o_raw[pred, 0], o_cal[pred, 0]):
        key = f"{CLASS_NAMES[a]}->{CLASS_NAMES[b]}"
        trans[key] = trans.get(key, 0) + 1
    return {"n_records": int(len(p_raw)), "predicted_class_changed": int(pred.sum()),
            "runner_up_changed": int(runner.sum()), "predicted_or_runner_up_changed": int(pair.sum()),
            "predicted_class_transitions": dict(sorted(trans.items(), key=lambda kv: -kv[1]))}


def plot_reliability(y, p_raw, p_cal, method, path, title):
    fig, axes = plt.subplots(2, len(CLASS_NAMES), figsize=(3.3 * len(CLASS_NAMES), 6.6), sharex=True, sharey=True)
    for r, strategy in enumerate(("uniform", "adaptive")):
        for c, name in enumerate(CLASS_NAMES):
            ax = axes[r, c]
            ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
            for p, col, lab in ((p_raw, C_RAW, "raw sigmoid"), (p_cal, C_CAL, f"{method} (held-out)")):
                mp, fo, n = reliability_curve(y[:, c], p[:, c], 15, strategy)
                ax.plot(mp, fo, color=col, lw=2, marker="o", ms=4, label=lab)
            e_raw = ece_per_class(y[:, [c]], p_raw[:, [c]], 15, strategy)[0]
            e_cal = ece_per_class(y[:, [c]], p_cal[:, [c]], 15, strategy)[0]
            ax.text(0.03, 0.97, f"ECE raw {e_raw:.3f}\nECE cal {e_cal:.3f}", transform=ax.transAxes,
                    va="top", fontsize=8, color=INK)
            if r == 0:
                ax.set_title(f"{name} (n+ {int(y[:, c].sum())})", fontsize=10, color=INK)
            if c == 0:
                ax.set_ylabel(f"observed frequency\n({'15 equal-width' if strategy == 'uniform' else '15 equal-mass'} bins)",
                              color=INK2, fontsize=9)
            if r == 1:
                ax.set_xlabel("mean predicted probability", color=INK2, fontsize=9)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(color=GRID, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, y=0.995, fontsize=10, color=INK)
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    git = require_clean_tree(args.allow_dirty, "calibration fitting")
    ev, d, npz_path, ck_sha = load_fold9(args.checkpoint, args.allow_dirty)
    run = ev["run_name"]
    out_dir = os.path.join(OUT_ROOT, run)
    os.makedirs(out_dir, exist_ok=True)

    z_win, rec_of_win = d["window_logits"].astype(np.float64), d["window_record_index"]
    labels = d["labels"].astype(int)
    y_win = labels[rec_of_win]
    n_rec = len(labels)
    p_raw = d["probs"]
    assert list(d["class_names"]) == CLASS_NAMES

    # ---- 1-2. CV comparison and selection ---------------------------------------------
    y_rec, oof, oof_pred, fold_scores, fold_params = cv_compare(z_win, y_win, rec_of_win, n_rec,
                                                               args.cv_folds, args.seed)
    auto_method, steps = select_method(fold_scores, args.cv_folds)
    method = auto_method if args.method == "auto" else args.method
    print(f"[CV] rule selects: {auto_method} | using: {method}")

    comparison = {}
    for m in METHODS:
        pooled = calibration_metrics(y_rec, oof[m])
        per_fold = np.array([[s[k] for k in ("nll", "brier", "ece_uniform", "ece_adaptive")] for s in fold_scores[m]])
        comparison[m] = {
            "n_params": n_params(m, len(CLASS_NAMES)),
            "oof_pooled": {k: v["macro"] for k, v in pooled.items()},
            "oof_pooled_per_class": {k: dict(zip(CLASS_NAMES, map(float, v["per_class"]))) for k, v in pooled.items()},
            "per_fold_mean": dict(zip(("nll", "brier", "ece_uniform", "ece_adaptive"), per_fold.mean(0).tolist())),
            "per_fold_std": dict(zip(("nll", "brier", "ece_uniform", "ece_adaptive"), per_fold.std(0, ddof=1).tolist())),
            "oof_macro_f1_tuned_thresholds": float(f1_from_preds(y_rec, oof_pred[m]).mean()),
            "oof_f1_tuned_per_class": dict(zip(CLASS_NAMES, map(float, f1_from_preds(y_rec, oof_pred[m])))),
            "fold_params": fold_params[m],
        }

    # ---- 3. Final fit on all of fold 9 + thresholds ------------------------------------
    params = fit_calibration(z_win, y_win, method)
    p_cal = _record_mean(apply_calibration(z_win, method, params), rec_of_win, n_rec)
    thresholds, best_f1 = best_f1_thresholds(labels, p_cal)
    raw_th, raw_best_f1 = best_f1_thresholds(labels, p_raw)
    prf_raw05 = per_class_precision_recall_f1(labels, p_raw, 0.5)
    prf_tuned = per_class_precision_recall_f1(labels, p_cal, thresholds)
    np.testing.assert_allclose(per_class_auroc(labels, p_cal), per_class_auroc(labels, p_raw), atol=1e-9)
    np.testing.assert_allclose(best_f1, raw_best_f1, atol=1e-9)

    # ---- calibration metrics with bootstrap CIs (raw vs held-out calibrated) ----------
    def ci(stat, p):
        pt, lo, hi, bm = bootstrap_ci(lambda yy, pp: (lambda v: np.r_[v.mean(), v])(stat(yy, pp)), labels, p,
                                      args.bootstrap, args.seed)
        return {k: {"point": float(a), "lo": float(b), "hi": float(c), "boot_mean": float(m)}
                for k, a, b, c, m in zip(["macro"] + CLASS_NAMES, pt, lo, hi, bm)}

    ece_u = lambda yy, pp: ece_per_class(yy, pp, 15, "uniform")    # noqa: E731
    ece_a = lambda yy, pp: ece_per_class(yy, pp, 15, "adaptive")   # noqa: E731
    brier = lambda yy, pp: ((pp - yy) ** 2).mean(0)                # noqa: E731
    cal_table = {
        name: {"raw": ci(fn, p_raw), "calibrated_heldout": ci(fn, oof[method]),
               "calibrated_insample": ci(fn, p_cal)}
        for name, fn in (("ece_uniform", ece_u), ("ece_adaptive", ece_a), ("brier", brier))
    }

    changes = ranking_changes(p_raw, p_cal)
    label_set_changed = int((((p_raw >= 0.5) != (p_cal >= thresholds)).any(1)).sum())

    # ---- 4. Save the artifact ----------------------------------------------------------
    cal_path = calibration_path_for(args.checkpoint)
    note = ("Per-class calibration maps are strictly increasing, so they do not change per-class AUROC or "
            "the best achievable per-class F1; they change what the probabilities mean and where the "
            "decision threshold sits. They can change the ranking ACROSS classes (predicted/runner-up).")
    cal = Calibration(method, params, thresholds, list(CLASS_NAMES), meta={
        "fit_fold": FIT_FOLD,
        "fit_on": "record-level fold-9 logits (window logits; 1 window per record) from evaluate_classifier",
        "n_records": int(n_rec),
        "threshold_rule": "per class, maximise fold-9 F1 of calibrated probability >= t; t = midpoint "
                          "between the chosen fold-9 score and the next lower one",
        "fold9_best_f1": dict(zip(CLASS_NAMES, map(float, best_f1))),
        "selection": {"rule": "simplest method not clearly beaten on 5-fold CV held-out macro NLL "
                              "(better in >= 4/5 folds and mean improvement > 2 SE)",
                      "rule_selected": auto_method, "used": method, "forced": args.method != "auto",
                      "steps": steps},
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": ck_sha,
        "eval_npz": npz_path,
        "eval_npz_sha256": file_sha256(npz_path),
        "git": git,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "note": note,
    })
    cal.save(cal_path)

    report = {
        "run": run, "checkpoint": args.checkpoint, "checkpoint_sha256": ck_sha, "fold": FIT_FOLD,
        "method_used": method, "method_rule_selected": auto_method, "selection_steps": steps,
        "cv": {"folds": args.cv_folds, "seed": args.seed, "split_unit": "record"},
        "comparison": comparison,
        "params": params,
        "thresholds": dict(zip(CLASS_NAMES, map(float, thresholds))),
        "thresholds_on_raw_probs_equivalent": dict(zip(CLASS_NAMES, map(float, raw_th))),
        "fold9_insample": {
            "f1_raw_0p5": dict(zip(CLASS_NAMES, map(float, prf_raw05["f1"]))),
            "precision_raw_0p5": dict(zip(CLASS_NAMES, map(float, prf_raw05["precision"]))),
            "recall_raw_0p5": dict(zip(CLASS_NAMES, map(float, prf_raw05["recall"]))),
            "f1_calibrated_tuned": dict(zip(CLASS_NAMES, map(float, prf_tuned["f1"]))),
            "precision_calibrated_tuned": dict(zip(CLASS_NAMES, map(float, prf_tuned["precision"]))),
            "recall_calibrated_tuned": dict(zip(CLASS_NAMES, map(float, prf_tuned["recall"]))),
            "macro_f1_raw_0p5": float(prf_raw05["f1"].mean()),
            "macro_f1_calibrated_tuned": float(prf_tuned["f1"].mean()),
            "_note": "tuned-threshold F1 here is in-sample (thresholds chosen on these records): optimistic. "
                     "See comparison[method].oof_macro_f1_tuned_thresholds for the held-out estimate.",
        },
        "calibration_metrics_ci95": cal_table,
        "downstream_changes_fold9": {**changes, "multilabel_decision_set_changed_raw0p5_vs_tuned": label_set_changed},
        "monotonicity_check": "per-class AUROC and best achievable F1 identical before/after (asserted)",
        "note": note,
        "calibration_json": cal_path,
        "provenance": {"git": git, "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
                       "args": vars(args), "config_1d": config_snapshot()},
    }
    with open(os.path.join(out_dir, "calibration_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    plot_reliability(labels, p_raw, oof[method], method, os.path.join(out_dir, "reliability_fold9.png"),
                     f"{run}, fold 9: raw vs {method}; calibrated curve is out-of-fold (5-fold CV inside fold 9)")
    write_markdown(report, os.path.join(out_dir, "calibration_report.md"))
    print(open(os.path.join(out_dir, "calibration_report.md")).read())
    print(f"[SAVED] {cal_path}\n[SAVED] {out_dir}/")


def write_markdown(r, path):
    L = [f"# Calibration on fold 9: {r['run']}", "",
         f"Rule selected **{r['method_rule_selected']}**; used **{r['method_used']}**.", "",
         "## Method comparison (5-fold CV inside fold 9, held-out scores)", "",
         "| Method | #params | NLL (macro) | per-fold NLL mean ± sd | Brier | ECE 15 equal-width | ECE 15 equal-mass | held-out macro-F1 @ tuned thr. |",
         "|---|---|---|---|---|---|---|---|"]
    for m, c in r["comparison"].items():
        o = c["oof_pooled"]
        L.append(f"| {m} | {c['n_params']} | {o['nll']:.4f} | {c['per_fold_mean']['nll']:.4f} ± {c['per_fold_std']['nll']:.4f} "
                 f"| {o['brier']:.4f} | {o['ece_uniform']:.4f} | {o['ece_adaptive']:.4f} | {c['oof_macro_f1_tuned_thresholds']:.4f} |")
    L += ["", "Selection steps (paired per-fold NLL improvement of candidate over current choice):", ""]
    for s in r["selection_steps"]:
        L.append(f"- {s['candidate']} vs {s['current']}: mean improvement {s['mean_nll_improvement']:+.4f} "
                 f"(SE {s['se']:.4f}), better in {s['folds_better']}/5 folds -> clearly better: {s['clearly_better']}")
    L += ["", "## Fitted parameters and thresholds (fit on all of fold 9)", "",
          "| Class | " + " | ".join(k for k in r["params"]) + " | threshold (calibrated) | same cut on raw prob |",
          "|---|" + "---|" * (len(r["params"]) + 2)]
    for i, c in enumerate(CLASS_NAMES):
        vals = [(v[i] if isinstance(v, list) else v) for v in r["params"].values()]
        L.append(f"| {c} | " + " | ".join(f"{v:.4f}" for v in vals)
                 + f" | {r['thresholds'][c]:.4f} | {r['thresholds_on_raw_probs_equivalent'][c]:.4f} |")
    L += ["", "## Per-class calibration, fold 9 (95% bootstrap CI over records)", "",
          "Raw = sigmoid of the logits. Calibrated = held-out (out-of-fold) predictions of the chosen method. "
          "Percentile bootstrap CIs. ECE is biased upward (bin noise only adds |error|), so for a "
          "well-calibrated model the CI can sit slightly above the point; the bootstrap mean is in the JSON.", "",
          "| Class | ECE-w raw | ECE-w cal | ECE-m raw | ECE-m cal | Brier raw | Brier cal |", "|---|---|---|---|---|---|---|"]
    t = r["calibration_metrics_ci95"]
    f = lambda d: f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"  # noqa: E731
    for c in ["macro"] + CLASS_NAMES:
        L.append(f"| {c} | {f(t['ece_uniform']['raw'][c])} | {f(t['ece_uniform']['calibrated_heldout'][c])} "
                 f"| {f(t['ece_adaptive']['raw'][c])} | {f(t['ece_adaptive']['calibrated_heldout'][c])} "
                 f"| {f(t['brier']['raw'][c])} | {f(t['brier']['calibrated_heldout'][c])} |")
    i = r["fold9_insample"]
    L += ["", "## F1 on fold 9", "", "| Class | P@0.5 raw | R@0.5 raw | F1@0.5 raw | P tuned | R tuned | F1 tuned (in-sample) |",
          "|---|---|---|---|---|---|---|"]
    for c in CLASS_NAMES:
        L.append(f"| {c} | {i['precision_raw_0p5'][c]:.3f} | {i['recall_raw_0p5'][c]:.3f} | {i['f1_raw_0p5'][c]:.3f} "
                 f"| {i['precision_calibrated_tuned'][c]:.3f} | {i['recall_calibrated_tuned'][c]:.3f} | {i['f1_calibrated_tuned'][c]:.3f} |")
    L.append(f"| macro | | | {i['macro_f1_raw_0p5']:.3f} | | | {i['macro_f1_calibrated_tuned']:.3f} |")
    ch = r["downstream_changes_fold9"]
    L += ["", f"Held-out (CV) macro-F1 with thresholds tuned on the other 4/5: "
              f"{r['comparison'][r['method_used']]['oof_macro_f1_tuned_thresholds']:.3f}.", "",
          "## Downstream effect on fold 9", "",
          f"- predicted (top-1) class changed: {ch['predicted_class_changed']} / {ch['n_records']}",
          f"- runner-up class changed: {ch['runner_up_changed']} / {ch['n_records']}",
          f"- predicted or runner-up changed (ΔIG target pair differs): {ch['predicted_or_runner_up_changed']} / {ch['n_records']}",
          f"- top-1 transitions: {ch['predicted_class_transitions']}",
          f"- multi-label decision set changed (raw@0.5 vs calibrated@tuned): {ch['multilabel_decision_set_changed_raw0p5_vs_tuned']} / {ch['n_records']}",
          "", f"_{r['note']}_", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    main()
