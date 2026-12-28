"""Figures for the term report and slides, drawn only from committed results.

Run from the repo root:  python docs/report/figures/make_figures.py
Inputs (all in results_term/, committed):
  faithfulness/fold10/raw.npz, faithfulness/fold10/records.json   (deletion/insertion curves)
  faithfulness/exploratory/fold10_pairs.json                      (signed contrast-pair shares)
  halluc/RESULTS.md                                               (hallucination rates; typed in below)
  rag_dev_v2/2727_MI/{prompt,raw_output}.md, rag_indices/retrieval_compare/compare.md,
  features/validation.md                                          (record 2727 example; typed in below)
No model is run.
"""
from pathlib import Path
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
import os
PREVIEW = os.environ.get("FIG_PREVIEW")  # set to a folder to also write PNG previews
R = ROOT / "results_term"

# One colour per entity, used in every figure (reference categorical palette, fixed order).
C = {
    "dig": "#257de0",      # ΔIG (method under test)      slot 1 blue
    "ig_pred": "#f47230",  # IG(pred)                      slot 2 orange
    "gxi": "#00b894",      # Grad×Input                    slot 3 aqua
    "amp": "#4a4a4a",      # amplitude control (neutral, dark)
    "random": "#a8a8a8",   # random floor (neutral, light)
}
TEXT = "#222222"
MUTED = "#6b6b6b"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL = 3.45  # IEEE column width, inches


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=170)


# ---------------------------------------------------------------- pipeline
def pipeline():
    fig, ax = plt.subplots(figsize=(COL, 2.25))
    ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#eef4fc", ec=C["dig"]):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=6.8,
                fontweight="bold", color=TEXT)
        ax.text(x + w / 2, y + h - 8.6, sub, ha="center", va="top", fontsize=6.1,
                color=TEXT, linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=MUTED, mutation_scale=7))

    h = 22
    # row 1: signal -> classifier -> calibration -> ΔIG
    box(0, 37, 21, h, "12-lead ECG", "PTB-XL\n100 Hz, 10 s\n12 x 1000", fc="#f4f4f4", ec=MUTED)
    box(26, 37, 23, h, "Classifier", "CNN + ECA\n+ Transformer\nBCE, folds 1-8")
    box(54, 37, 20, h, "Calibration", "Platt per class\nthresholds\n(fold 9)")
    box(79, 37, 21, h, "ΔIG", "IG(pred) −\nIG(runner-up)\n256 steps")
    arrow(21.6, 48, 25.4, 48); arrow(49.6, 48, 53.4, 48); arrow(74.6, 48, 78.4, 48)
    # row 2: cells, features, retrieval -> prompt -> LLM -> verifier
    box(79, 6, 21, h, "Cells", "lead × segment\n(NeuroKit2\ndelineation)")
    box(54, 6, 20, h, "Evidence", "signed cells\n+ measured\nfeatures")
    box(26, 6, 23, h, "Grounded LLM", "evidence-only\ncase retrieval\n+ tagged prompt")
    box(0, 6, 21, h, "Verifier", "4 checks\n(tags, content,\nattribution)", fc="#fdf0e9", ec=C["ig_pred"])
    arrow(89.5, 36.4, 89.5, 28.6); arrow(78.4, 17, 74.6, 17); arrow(53.4, 17, 49.6, 17); arrow(25.4, 17, 21.6, 17)
    save(fig, "pipeline"); plt.close(fig)


# ---------------------------------------------------------------- deletion / insertion curves
def curves():
    raw = np.load(R / "faithfulness/fold10/raw.npz")
    meta = json.load(open(R / "faithfulness/fold10/records.json"))
    names = ["NORM", "MI", "STTC", "CD", "HYP"]
    ci = {c: i for i, c in enumerate(names)}
    recs = meta["records"]
    methods = meta["curve_methods"]
    cv, xf = raw["curves"], raw["xfrac"]
    grid = np.linspace(0, 1, 101)
    show = [("dig", "ΔIG"), ("ig_pred", "IG(pred)"), ("gxi", "Grad×Input"),
            ("amp", "Amplitude |x−b|"), ("random", "Random (mean of 5)")]
    ri = meta["replacements"].index("mean")
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    for di, (mode, ax) in enumerate(zip(meta["modes"], axes)):
        for key, label in show:
            mis = [methods.index(f"rand{j}") for j in range(5)] if key == "random" else [methods.index(key)]
            ys = []
            for b, r in enumerate(recs):
                K = r["n_cells"]; p, q = ci[r["pred"]], ci[r["runner_up"]]
                per = []
                for mi in mis:
                    z = cv[b, mi, ri, di, :K + 1].astype(np.float64)
                    per.append(np.interp(grid, xf[b, mi, :K + 1], z[:, p] - z[:, q]))
                ys.append(np.mean(per, axis=0))
            y = np.mean(ys, axis=0)
            ax.plot(grid, y, color=C[key], lw=1.6 if key == "dig" else 1.1, label=label,
                    zorder=3 if key == "dig" else 2)
        ax.axhline(0, color=MUTED, lw=0.5, ls=":")
        ax.set_title(f"{mode.capitalize()} ({'lower' if mode == 'deletion' else 'higher'} AUC is better)")
        ax.set_xlabel("fraction of samples replaced" if mode == "deletion" else "fraction of samples restored")
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    axes[0].set_ylabel("logit margin (pred − runner-up)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.30),
               handlelength=1.6, columnspacing=1.0)
    save(fig, "curves"); plt.close(fig)


# ---------------------------------------------------------------- contrast-pair signed evidence
def pairs():
    d = json.load(open(R / "faithfulness/exploratory/fold10_pairs.json"))["dig"]["pairs"]
    order = sorted(d, key=lambda k: -d[k]["n"])
    segs = ["QRS", "ST", "T"]
    fig, axes = plt.subplots(1, 3, figsize=(COL, 2.3), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, s in zip(axes, segs):
        m = np.array([d[k]["mean"][s] for k in order])
        lo = np.array([d[k]["lo"][s] for k in order]); hi = np.array([d[k]["hi"][s] for k in order])
        col = np.where(lo > 0, C["dig"], np.where(hi < 0, C["ig_pred"], C["random"]))
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.hlines(y, lo, hi, colors=col, lw=1.2)
        ax.scatter(m, y, c=col, s=10, zorder=3, edgecolors="white", linewidths=0.4)
        ax.set_title(f"{s} net share")
        ax.grid(axis="x", color="#e6e6e6", lw=0.5)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{k} ({d[k]['n']})" for k in order], fontsize=6.5)
    axes[1].set_xlabel("signed ΔIG share of the record's |ΔIG| (+ = towards predicted class)", fontsize=7)
    from matplotlib.lines import Line2D
    hl = [Line2D([], [], color=C["dig"], marker="o", ms=3, lw=1.2, label="CI > 0 (towards predicted)"),
          Line2D([], [], color=C["ig_pred"], marker="o", ms=3, lw=1.2, label="CI < 0 (towards contrast)"),
          Line2D([], [], color=C["random"], marker="o", ms=3, lw=1.2, label="CI includes 0")]
    fig.legend(handles=hl, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.45, -0.17), handlelength=1.2, columnspacing=0.8, fontsize=6.3)
    save(fig, "pairs"); plt.close(fig)


# ---------------------------------------------------------------- record 2727 example
def example_2727():
    fig = plt.figure(figsize=(COL, 2.9))
    ax = fig.add_axes([0.2, 0.62, 0.72, 0.31])
    labels = ["ours, v1\n(before fix)", "ours, v2\n(after fix)", "GE 12SL", "Uni-G"]
    vals = [3.31, 4.2, 4.18, 4.14]
    cols = [C["ig_pred"], C["dig"], C["amp"], C["amp"]]
    yy = np.arange(4)[::-1]
    ax.barh(yy, vals, color=cols, height=0.62)
    for yi, v in zip(yy, vals):
        ax.text(v - 0.06, yi, f"{v:.2f} mV" if v != 4.2 else "4.2 mV", va="center", ha="right", fontsize=6.3, color="white")
    ax.axvline(3.5, color=TEXT, lw=0.8, ls="--", zorder=0)
    ax.text(3.55, 3.45, "criterion ≥ 3.5 mV", fontsize=6.0, color=TEXT, va="center", ha="left")
    ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlim(0, 5.6); ax.set_ylim(-0.5, 3.9); ax.set_xlabel("Sokolow-Lyon S(V1) + max R(V5,V6)  (mV)", fontsize=7)
    ax.set_title("Record 2727 (fold 9, true MI; predicted MI vs HYP)", fontsize=7.5)
    tx = fig.add_axes([0.0, 0.0, 1.0, 0.46]); tx.axis("off")
    tx.text(0.01, 0.98, "Before (features v1 in the prompt; report by the RAG generator):", fontsize=6.5,
            fontweight="bold", va="top", color=C["ig_pred"])
    tx.text(0.01, 0.86, "prompt  [M8] Lead V1: ... R 0.04 mV, S 0.00 mV\n"
            "report  \u201cNeither Sokolow-Lyon voltage (3.31 mV)\n"
            "        nor Cornell voltage (2.03 mV) criteria for\n"
            "        hypertrophy are met [M1].\u201d  verifier: PASS",
            fontsize=6.0, va="top", family="monospace", color=TEXT, linespacing=1.2)
    tx.text(0.01, 0.34, "After (S = deepest negative QRS deflection; V1 is a QS complex):", fontsize=6.5,
            fontweight="bold", va="top", color=C["dig"])
    tx.text(0.01, 0.24, "features v2  Sokolow-Lyon 4.2 mV (met)\n12SL/Uni-G  QS in V1 0.605/0.599 mV",
            fontsize=6.0, va="top", family="monospace", color=TEXT)
    save(fig, "ex2727"); plt.close(fig)


if __name__ == "__main__":
    pipeline(); curves(); pairs(); example_2727()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
