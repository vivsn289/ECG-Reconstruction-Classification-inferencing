# scripts/summarize_seed_runs.py
#
# Collect several training runs (one per seed) and their fold-9 evaluations
# into one table and one figure. No training, no inference: reads
#   results_term/train/<run>/{metrics.csv,summary.json}
#   results_term/eval/<run>_fold<k>_metrics.json
# and writes
#   results_term/train/<name>_fold<k>_table.md     per-seed + mean ± std (+ reference row)
#   results_term/train/<name>_fold<k>_summary.json same numbers, plus provenance
#   results_term/train/<name>_loss_curves.png      train/val loss and val macro-AUROC per epoch
#
# Usage:
#   python -m scripts.summarize_seed_runs --runs bce_full_seed42 bce_full_seed43 bce_full_seed44

import argparse
import datetime
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from configs.config_1d import CLASS_NAMES  # noqa: E402
from src_ecg_1d.utils.run_logging import git_info  # noqa: E402

TRAIN_DIR = os.path.join("results_term", "train")
EVAL_DIR = os.path.join("results_term", "eval")

# Strodthoff, Wagner, Schaeffter, Samek (2021), "Deep Learning for ECG Analysis:
# Benchmarks and Insights from PTB-XL", IEEE JBHI 25(5); arXiv:2004.13701.
# Table II, "super-diag." AUC column (term-centric macro AUC; value(xx) means
# ± max deviation to the 95% bootstrap CI on THEIR TEST set, 100 Hz input).
# Read from the paper (ar5iv HTML), not from memory.
STRODTHOFF_2021 = [
    ("Strodthoff et al. 2021: best single model (resnet1d_wang)", 0.930, 0.006),
    ("Strodthoff et al. 2021: xresnet1d101", 0.928, 0.006),
    ("Strodthoff et al. 2021: ensemble", 0.934, 0.005),
]

# reference palette, light mode: slot 1 blue, slot 2 orange
C_TRAIN, C_VAL = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load_run(run, fold):
    hist = pd.read_csv(os.path.join(TRAIN_DIR, run, "metrics.csv"))
    with open(os.path.join(TRAIN_DIR, run, "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(EVAL_DIR, f"{run}_fold{fold}_metrics.json")) as f:
        ev = json.load(f)
    return hist, summary, ev


def table_rows(runs, evals, summaries):
    rows = []
    for run, ev, sm in zip(runs, evals, summaries):
        m = ev["metrics"]
        row = {"run": run, "seed": sm["seed"], "best_epoch": sm["best_epoch"], "epochs_run": sm["epochs_run"],
               "macro_auroc": m["macro_auroc"], "macro_f1": m["macro_f1"]}
        for c in CLASS_NAMES:
            row[f"auroc_{c}"] = m["per_class"][c]["auroc"]
            row[f"f1_{c}"] = m["per_class"][c]["f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df, fold, threshold):
    metric_cols = ["macro_auroc"] + [f"auroc_{c}" for c in CLASS_NAMES] + ["macro_f1"] + [f"f1_{c}" for c in CLASS_NAMES]
    head = ["Run", "Best ep."] + ["Macro AUROC"] + [f"AUROC {c}" for c in CLASS_NAMES] \
        + [f"Macro F1@{threshold:g}"] + [f"F1 {c}" for c in CLASS_NAMES]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join([r["run"], str(r["best_epoch"])] + [f"{r[c]:.3f}" for c in metric_cols]) + " |")
    mean, std = df[metric_cols].mean(), df[metric_cols].std(ddof=1)
    lines.append("| **mean ± std (n=%d)** | – | " % len(df)
                 + " | ".join(f"**{mean[c]:.3f} ± {std[c]:.3f}**" for c in metric_cols) + " |")
    blank = " | ".join(["–"] * (len(metric_cols) - 1))
    for name, auc, dev in STRODTHOFF_2021:
        lines.append(f"| *{name}* (their test fold, not fold 9) | – | {auc:.3f} (±{dev:.3f}) | {blank} |")
    lines.append("")
    lines.append(f"Fold {fold} (validation), record level, n = {{n}} records. Sample std (ddof=1) across seeds. "
                 "F1 at a single 0.5 threshold for every class. Reference rows: Strodthoff et al. (2021), "
                 "IEEE JBHI, Table II, super-diag. macro AUC on their PTB-XL test split; not directly "
                 "comparable to fold-9 numbers, and they report no F1 at 0.5.")
    return "\n".join(lines), mean, std


def plot_curves(runs, hists, summaries, path):
    n = len(runs)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 6.4), sharex=True, sharey="row", squeeze=False)
    for j, (run, h, sm) in enumerate(zip(runs, hists, summaries)):
        best = sm["best_epoch"]
        ax = axes[0, j]
        ax.plot(h["epoch"], h["train_loss"], color=C_TRAIN, lw=2)
        ax.plot(h["epoch"], h["val_loss"], color=C_VAL, lw=2)
        if j == n - 1:   # direct labels at the line ends, last panel only
            for col, c, lab in (("train_loss", C_TRAIN, "train"), ("val_loss", C_VAL, "val (fold 9)")):
                ax.annotate(lab, (h["epoch"].iloc[-1], h[col].iloc[-1]), xytext=(4, 0),
                            textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.set_title(f"seed {sm['seed']}", color=INK, fontsize=11)
        ax2 = axes[1, j]
        ax2.plot(h["epoch"], h["val_macro_auroc"], color=C_TRAIN, lw=2)
        ax2.plot([best], [h.loc[h["epoch"] == best, "val_macro_auroc"].item()], "o", ms=8,
                 color=C_TRAIN, mec="white", mew=2)
        ax2.annotate(f"best epoch {best}", (best, h.loc[h["epoch"] == best, "val_macro_auroc"].item()),
                     xytext=(0, -16), textcoords="offset points", ha="center", color=INK, fontsize=9)
        for a in (ax, ax2):
            a.axvline(best, color=INK2, lw=1, ls=":")
            a.grid(axis="y", color=GRID, lw=0.8)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color(INK2)
            a.tick_params(colors=INK2, labelsize=9)
        ax2.set_xlabel("epoch", color=INK2)
    axes[0, 0].set_ylabel("BCE loss (pos_weight)", color=INK2)
    axes[1, 0].set_ylabel("val macro-AUROC", color=INK2)
    fig.legend(handles=[plt.Line2D([], [], color=C_TRAIN, lw=2, label="train loss (augmented, dropout on)"),
                        plt.Line2D([], [], color=C_VAL, lw=2, label="val loss (fold 9)")],
               loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--fold", type=int, default=9)
    p.add_argument("--name", default="bce_full")
    p.add_argument("--seed", type=int, default=0, help="provenance only; nothing random here")
    args = p.parse_args(argv)

    loaded = [load_run(r, args.fold) for r in args.runs]
    hists, summaries, evals = map(list, zip(*loaded))
    thresholds = {ev["metrics"]["per_class"][CLASS_NAMES[0]]["threshold"] for ev in evals}
    assert len(thresholds) == 1, "runs were evaluated at different thresholds"
    df = table_rows(args.runs, evals, summaries)
    md, mean, std = to_markdown(df, args.fold, thresholds.pop())
    md = md.replace("{n}", str(evals[0]["metrics"]["n_samples"]))

    stem = os.path.join(TRAIN_DIR, f"{args.name}_fold{args.fold}")
    with open(stem + "_table.md", "w") as f:
        f.write(md + "\n")
    plot_path = os.path.join(TRAIN_DIR, f"{args.name}_loss_curves.png")
    plot_curves(args.runs, hists, summaries, plot_path)

    best_val = df.loc[df["macro_auroc"].idxmax()]
    with open(stem + "_summary.json", "w") as f:
        json.dump({
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "git": git_info(), "args": vars(args), "fold": args.fold,
            "per_run": df.to_dict(orient="records"),
            "mean": mean.to_dict(), "std_ddof1": std.to_dict(),
            "best_run_by_fold_macro_auroc": best_val["run"],
            "reference_strodthoff_2021_superdiag_macro_auc": [
                {"model": m, "auc": a, "ci95_max_dev": d} for m, a, d in STRODTHOFF_2021],
        }, f, indent=2)
    print(md)
    print(f"\n[SAVED] {stem}_table.md\n[SAVED] {stem}_summary.json\n[SAVED] {plot_path}")


if __name__ == "__main__":
    main()
