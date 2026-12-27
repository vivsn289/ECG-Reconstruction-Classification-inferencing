# src_ecg_1d/evaluation/faithfulness_report.py
#
# Tables and figures from the raw outputs of scripts/run_faithfulness.py.
# Every statistic, rule and threshold here is fixed in
# results_term/faithfulness/PROTOCOL.md (developed on the fold-9 subset D).
#
# Usage: python -m src_ecg_1d.evaluation.faithfulness_report results_term/faithfulness/<run>

import json
import os
import sys

import numpy as np

from configs.config_1d import CLASS_NAMES, LEAD_NAMES
from src_ecg_1d.evaluation import faithfulness as F

N_BOOT = 2000
MIN_GROUP_N = 10            # subgroups smaller than this are listed but not interpreted
BOOT_SEED = 0
TABLE_METHODS = ["dig", "dig_pos", "ig_pred", "gxi", "amp", "random", "dig_conf"]
NAMES = {"dig": "ΔIG", "dig_pos": "ΔIG (positive-part ranking)", "ig_pred": "IG (pred)", "gxi": "Grad×Input",
         "amp": "Amplitude |x−b|", "random": "Random (mean of 5)", "dig_conf": "ΔIG vs confusable"}
COLORS = {"dig": "#257de0", "amp": "#f47230", "ig_pred": "#00b894", "gxi": "#f2a600", "random": "#ee7fac",
          "dig_conf": "#6a4ce2"}
STYLES = {"dig": "-", "amp": "--", "ig_pred": "-.", "gxi": ":", "random": (0, (1, 1)), "dig_conf": (0, (5, 2, 1, 2))}
HYPOTHESES = [  # (id, predicted class, description, cell selector (types, leads or None))
    ("H1a", "MI", "ST enriched", (["ST"], None)), ("H1b", "MI", "T enriched", (["T"], None)),
    ("H2a", "STTC", "ST enriched", (["ST"], None)), ("H2b", "STTC", "T enriched", (["T"], None)),
    ("H3", "CD", "QRS enriched", (["QRS"], None)),
    ("H4", "HYP", "QRS in precordial leads V1–V6 enriched", (["QRS"], ["V1", "V2", "V3", "V4", "V5", "V6"])),
]


def fmt_ci(d, nd=2):
    return f"{d['point']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


def _escape_row(line: str) -> str:
    """Markdown table rows: escape pipes that are part of cell text (|x − b|, |ΔIG|)."""
    if not line.startswith("|"):
        return line
    for t in ("|x−b|", "|x − b|", "|ΔIG|", "|attribution|", "|diff|"):
        line = line.replace(t, t.replace("|", "\\|"))
    return line


def load(run_dir):
    meta = json.load(open(os.path.join(run_dir, "records.json")))
    raw = dict(np.load(os.path.join(run_dir, "raw.npz")))
    return meta, raw


# ----------------------------------------------------------------------
# Curves -> AUC
# ----------------------------------------------------------------------

def curve_aucs(meta, raw):
    """{target: {repl: {mode: {method: (n,) AUC}}}} with x = fraction of samples (primary)
    and the same under x = fraction of cells ('_cells' suffix on the target)."""
    recs = meta["records"]
    ci = {c: i for i, c in enumerate(CLASS_NAMES)}
    pred = np.array([ci[r["pred"]] for r in recs])
    ru = np.array([ci[r["runner_up"]] for r in recs])
    conf = np.array([ci[r["confusable"]] for r in recs])
    curves, xfrac = raw["curves"], raw["xfrac"]
    n = len(recs)
    methods = meta["curve_methods"]
    out = {}
    targets = {"margin": lambda z, b: z[..., pred[b]] - z[..., ru[b]], "logit_pred": lambda z, b: z[..., pred[b]],
               "margin_conf": lambda z, b: z[..., pred[b]] - z[..., conf[b]]}
    for tname, tf in targets.items():
        for axis in ("samples", "cells"):
            key = tname if axis == "samples" else f"{tname}_cells"
            out[key] = {}
            for ri, rp in enumerate(meta["replacements"]):
                out[key][rp] = {}
                for di, mode in enumerate(meta["modes"]):
                    res = {m: np.empty(n) for m in methods}
                    for b in range(n):
                        K = recs[b]["n_cells"]
                        for mi, m in enumerate(methods):
                            y = tf(curves[b, mi, ri, di, :K + 1].astype(np.float64), b)
                            x = xfrac[b, mi, :K + 1].astype(np.float64) if axis == "samples" else np.arange(K + 1) / K
                            res[m][b] = F.curve_auc(x, y)
                    res["random"] = np.mean([res[f"rand{j}"] for j in range(F.N_RANDOM)], axis=0)
                    out[key][rp][mode] = res
    return out


def auc_table(aucs, strata, methods, ref="dig", sel=None):
    """Mean AUC and ΔIG advantage (positive = ref better) with stratified bootstrap CIs."""
    sel = np.ones(len(strata), bool) if sel is None else sel
    t = {}
    for rp, by_mode in aucs.items():
        for mode, res in by_mode.items():
            sign = -1.0 if mode == "deletion" else 1.0          # deletion: lower AUC is better
            row = {}
            for m in methods:
                row[m] = {"auc": F.stratified_bootstrap(res[m][sel], strata[sel], n_boot=N_BOOT, seed=BOOT_SEED)}
                if m != ref:
                    adv = sign * (res[ref][sel] - res[m][sel])
                    d = F.stratified_bootstrap(adv, strata[sel], n_boot=N_BOOT, seed=BOOT_SEED)
                    d["frac_records_ref_better"] = float(np.mean(adv > 0))
                    row[m]["advantage"] = d
            t[f"{rp}/{mode}"] = row
    return t


def auc_md(table, methods, ref="dig"):
    L = []
    for key, row in table.items():
        rp, mode = key.split("/")
        better = "lower is better" if mode == "deletion" else "higher is better"
        L += [f"**{mode}, replacement = {'channel mean' if rp == 'mean' else 'Gaussian blur'}** (AUC {better}; "
              f"advantage = {NAMES[ref]} better by, positive favours {NAMES[ref]})", "",
              "| method | mean AUC [95% CI] | advantage of " + NAMES[ref] + " [95% CI] | records where " + NAMES[ref] +
              " better |", "|---|---|---|---|"]
        for m in methods:
            a = row[m]
            adv = a.get("advantage")
            sig = ""
            if adv is not None:
                sig = " ✓" if adv["lo"] > 0 else (" ✗" if adv["hi"] < 0 else "")
            L.append(f"| {NAMES[m]} | {fmt_ci(a['auc'])} | "
                     + (f"{fmt_ci(adv)}{sig} | {100 * adv['frac_records_ref_better']:.0f}% |" if adv else "– | – |"))
        L.append("")
    L.append("✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.")
    return L


# ----------------------------------------------------------------------
# Sanity + robustness (rank correlations over valid cells)
# ----------------------------------------------------------------------

def _valid(raw, b):
    return np.broadcast_to(raw["type_sizes"][b] > 0, (12, F.N_TYPES))


def rank_corr(raw, ref_key, other_key, kind="abs"):
    A, B = raw[f"cells_{kind}/{ref_key}"], raw[f"cells_{kind}/{other_key}"]
    return np.array([F.spearman(A[b][_valid(raw, b)], B[b][_valid(raw, b)]) for b in range(len(A))])


def sanity(meta, raw, seed=0):
    n_st = len(meta["cascade"])
    res = {}
    for kind in ("abs", "signed"):
        res[kind] = {}
        for m in ("dig", "ig_pred", "gxi"):
            res[kind][m] = [np.ones(len(raw["ecg_ids"]))] + [rank_corr(raw, m, f"{m}_s{k}", kind)
                                                              for k in range(1, n_st + 1)]
        res[kind]["amp"] = [np.ones(len(raw["ecg_ids"]))] * (n_st + 1)
        rng = np.random.default_rng(seed)
        rnd = []
        for b in range(len(raw["ecg_ids"])):
            v = int(_valid(raw, b).sum())
            rnd.append(F.spearman(rng.random(v), rng.random(v)))
        res[kind]["random"] = [np.ones(len(rnd))] + [np.array(rnd)] * n_st
    return res


def robustness(meta, raw):
    settings = {"baseline zero": {"dig": "dig_zero", "ig_pred": "ig_pred_zero", "amp": "amp_zero"},
                "baseline blur": {"dig": "dig_blur", "ig_pred": "ig_pred_blur", "amp": "amp_blur"}}
    for s in meta["snr_db"]:
        settings[f"noise {s:g} dB"] = {m: f"{m}_snr{s:g}" for m in ("dig", "ig_pred", "gxi", "amp")}
    out = {}
    for kind in ("abs", "signed"):
        out[kind] = {st: {m: rank_corr(raw, m, k, kind) for m, k in d.items()} for st, d in settings.items()}
    recs = meta["records"]
    out["pred_flip"] = {f"{s:g}": float(np.mean([r["noisy_pred"][f"{s:g}"] != r["pred"] for r in recs]))
                        for s in meta["snr_db"]}
    return out


def qstats(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
            "mean": float(np.mean(v)), "n": int(v.size)}


# ----------------------------------------------------------------------
# Clinical signatures / enrichment
# ----------------------------------------------------------------------

def shares(raw, key):
    a = raw[f"cells_abs/{key}"].astype(np.float64)
    return F.cell_shares(a)                                  # (n, 12, 7)


def enrichment(raw, recs, method="dig", sel=None):
    """Per group: mean share per segment type / lead / cell for |attr| and |x − b|, enrichment = ratio of means."""
    att, amp = shares(raw, method), shares(raw, "amp")
    sel = np.ones(len(recs), bool) if sel is None else sel
    att, amp = att[sel], amp[sel]
    n = int(sel.sum())
    out = {"n": n}
    if n == 0:
        return out
    strata = np.zeros(n)
    def ratio_ci(a_vec, b_vec):
        vals = np.concatenate([a_vec, b_vec], axis=1)
        k = a_vec.shape[1]
        stat = lambda v: v[:, :k].mean(0) / np.maximum(v[:, k:].mean(0), 1e-12)
        return F.stratified_bootstrap(vals, strata, stat=stat, n_boot=N_BOOT, seed=BOOT_SEED)
    ta, tb = att.sum(1), amp.sum(1)                          # (n, 7) segment-type shares
    out["type_attr_share"] = ta.mean(0).tolist()
    out["type_amp_share"] = tb.mean(0).tolist()
    out["type_enrichment"] = ratio_ci(ta, tb)
    la, lb = att.sum(2), amp.sum(2)                          # (n, 12) lead shares
    out["lead_attr_share"] = la.mean(0).tolist()
    out["lead_amp_share"] = lb.mean(0).tolist()
    out["lead_enrichment"] = ratio_ci(la, lb)
    out["cell_attr_share"] = att.mean(0).tolist()
    out["cell_amp_share"] = amp.mean(0).tolist()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["cell_enrichment"] = np.where(amp.mean(0) > 1e-4, att.mean(0) / amp.mean(0), np.nan).tolist()
    hyp = {}
    for hid, cls, desc, (types, leads) in HYPOTHESES:
        ti = [F.CELL_TYPES.index(t) for t in types]
        li = list(range(12)) if leads is None else [LEAD_NAMES.index(l) for l in leads]
        a = att[:, li][:, :, ti].sum((1, 2))[:, None]
        b = amp[:, li][:, :, ti].sum((1, 2))[:, None]
        r = ratio_ci(a, b)
        r = {k: (v[0] if isinstance(v, list) else v) for k, v in r.items()}
        r["attr_share"], r["amp_share"] = float(a.mean()), float(b.mean())
        hyp[hid] = r
    out["hypothesis_cells"] = hyp
    return out


def verdict(r):
    if r["lo"] > 1:
        return "holds"
    if r["hi"] < 1:
        return "contradicted"
    return "inconclusive"


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    return plt


def fig_curves(meta, raw, path, title):
    plt = _plt()
    recs = meta["records"]
    ci = {c: i for i, c in enumerate(CLASS_NAMES)}
    pred = np.array([ci[r["pred"]] for r in recs]); ru = np.array([ci[r["runner_up"]] for r in recs])
    grid = np.linspace(0, 1, 101)
    methods = meta["curve_methods"]
    show = ["dig", "ig_pred", "gxi", "amp", "random", "dig_conf"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ri, rp in enumerate(meta["replacements"]):
        for di, mode in enumerate(meta["modes"]):
            ax = axes[ri, di]
            for m in show:
                mis = [methods.index(f"rand{j}") for j in range(F.N_RANDOM)] if m == "random" else [methods.index(m)]
                ys = []
                for b, r in enumerate(recs):
                    K = r["n_cells"]
                    for mi in mis:
                        z = raw["curves"][b, mi, ri, di, :K + 1].astype(np.float64)
                        ys.append(np.interp(grid, raw["xfrac"][b, mi, :K + 1], z[:, pred[b]] - z[:, ru[b]]))
                y = np.mean(ys, 0)
                ax.plot(grid, y, color=COLORS[m], ls=STYLES[m], lw=2, label=NAMES[m])
            ax.set_title(f"{mode} · replacement: {'channel mean' if rp == 'mean' else 'Gaussian blur'}", fontsize=9)
            ax.axhline(0, color="#999999", lw=0.8)
            if di == 0:
                ax.set_ylabel("mean logit margin (pred − runner-up)")
            if ri == 1:
                ax.set_xlabel("fraction of input samples replaced (deletion) / restored (insertion)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_sanity(meta, san, path, title):
    plt = _plt()
    stages = ["trained"] + [f"+{c}" for c in meta["cascade"]]
    x = np.arange(len(stages))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kind in zip(axes, ("abs", "signed")):
        for m in ("dig", "ig_pred", "gxi", "amp", "random"):
            q = np.array([[np.nanmedian(v), np.nanpercentile(v, 25), np.nanpercentile(v, 75)] for v in san[kind][m]])
            lab = {"random": "Random reference (ρ ≈ 0)", "amp": "Amplitude |x−b| (model-free, ρ = 1)"}.get(m, NAMES[m])
            ax.plot(x, q[:, 0], color=COLORS[m], ls=STYLES[m], lw=2, marker="o", ms=4, label=lab)
            if m not in ("amp",):
                ax.fill_between(x, q[:, 1], q[:, 2], color=COLORS[m], alpha=0.12, lw=0)
        ax.set_xticks(x, stages, rotation=35, ha="right", fontsize=8)
        ax.set_title(f"{'|attribution| per cell' if kind == 'abs' else 'signed attribution per cell'}", fontsize=9)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_ylim(-0.3, 1.05)
    axes[0].set_ylabel("Spearman ρ with trained-model attribution\n(median, IQR band)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(title + " — cascading re-initialisation, head → input", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _div_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f2a0a0", "#c62828"])


def fig_enrichment(enr, path, title):
    plt = _plt()
    fig, axes = plt.subplots(1, 5, figsize=(16, 5.2), sharey=True)
    cmap = _div_cmap()
    for ax, c in zip(axes, CLASS_NAMES):
        e = enr[c]
        if e["n"] == 0:
            ax.set_axis_off(); continue
        m = np.log2(np.array(e["cell_enrichment"], dtype=float))
        im = ax.imshow(m, cmap=cmap, vmin=-2, vmax=2, aspect="auto")
        ax.set_xticks(range(F.N_TYPES), [t.replace("TP/baseline", "TP") for t in F.CELL_TYPES], rotation=45, ha="right")
        ax.set_yticks(range(12), LEAD_NAMES)
        ax.set_title(f"pred {c} (n={e['n']})", fontsize=9)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(m):
            if np.isfinite(v) and abs(v) >= 1:
                ax.text(j, i, f"{2 ** v:.1f}", ha="center", va="center", fontsize=6, color="#191919")
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_ticks([-2, -1, 0, 1, 2], labels=["¼", "½", "1", "2", "4"])
    cb.set_label("enrichment = |ΔIG| share / |x − b| share (log scale)")
    fig.suptitle(title + " — lead × segment enrichment (cells ≥2× or ≤½ labelled)", fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_enrichment_types(enr, path, title):
    plt = _plt()
    cmap = _div_cmap()
    M = np.array([[enr[c]["type_enrichment"]["point"][t] if enr[c]["n"] else np.nan for t in range(F.N_TYPES)]
                  for c in CLASS_NAMES])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    im = ax.imshow(np.log2(M), cmap=cmap, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(F.N_TYPES), [t.replace("TP/baseline", "TP") for t in F.CELL_TYPES])
    ax.set_yticks(range(5), [f"pred {c} (n={enr[c]['n']})" for c in CLASS_NAMES])
    ax.grid(False)
    for (i, j), v in np.ndenumerate(M):
        if np.isfinite(v):
            lo, hi = enr[CLASS_NAMES[i]]["type_enrichment"]["lo"][j], enr[CLASS_NAMES[i]]["type_enrichment"]["hi"][j]
            mark = "↑" if lo > 1 else ("↓" if hi < 1 else "")
            ax.text(j, i, f"{v:.2f}{mark}", ha="center", va="center", fontsize=8, color="#191919")
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_ticks([-2, -1, 0, 1, 2], labels=["¼", "½", "1", "2", "4"])
    ax.set_title(title + " — segment-type enrichment of |ΔIG| over |x − b| (↑/↓: 95% CI excludes 1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def analyze(run_dir):
    meta, raw = load(run_dir)
    recs = meta["records"]
    n = len(recs)
    tag = f"fold {meta['fold']}"
    strata = np.array([r["pred"] for r in recs])
    quality = np.array([r["quality"] for r in recs])
    S = {"n_records": n, "fold": meta["fold"]}
    L = [f"# Faithfulness of ΔIG — {tag} ({'final evaluation, subset T' if meta['fold'] == 10 else 'development, subset D'})",
         "", f"{n} records; protocol: results_term/faithfulness/PROTOCOL.md. Model bce_full_seed42 with the frozen "
         f"Platt calibration; IG {meta['ig_steps']} steps (midpoint rule). Cells: 12 leads × 7 segment types "
         "(TP, P, PR, QRS, ST, T, unknown). CIs: 95% percentile bootstrap over records, stratified by predicted "
         f"class, {N_BOOT} resamples.", ""]

    # --- subset + runner-up
    sub = meta["subset"]
    pru = np.array([r["probs"][CLASS_NAMES.index(r["runner_up"])] for r in recs])
    fold_pru = np.array(meta["fold_runner_up_prob"]["all"])
    fold_pred = np.array(meta["fold_runner_up_prob"]["pred"])
    ru_stats = {"subset_frac_lt_0.1": float(np.mean(pru < 0.1)),
                "subset_by_pred": {c: float(np.mean(pru[strata == c] < 0.1)) for c in CLASS_NAMES if (strata == c).any()},
                "fold_frac_lt_0.1": float(np.mean(fold_pru < 0.1)),
                "fold_by_pred": {c: float(np.mean(fold_pru[fold_pred == c] < 0.1)) for c in CLASS_NAMES
                                 if (fold_pred == c).any()},
                "subset_quantiles": {q: float(np.percentile(pru, q)) for q in (10, 25, 50, 75, 90)},
                "confusable_equals_runner_up": float(np.mean([r["confusable"] == r["runner_up"] for r in recs]))}
    S["runner_up"] = ru_stats
    L += ["## Subset", "", f"Quota per predicted class: {sub['quota']}. Fold {meta['fold']}: {sub['fold_records']} "
          f"records, delineation {sub['fold_quality_counts']}; failed (excluded) by predicted class: {sub['failed_by_pred']}. "
          f"Subset quality: ok {int((quality == 'ok').sum())}, partial {int((quality == 'partial').sum())}.", ""]
    comp = {k: qstats([r["completeness"][k] for r in recs]) for k in ("pred_rel_gap", "ru_rel_gap", "dig_rel_gap")}
    S["completeness"] = comp
    L += ["IG completeness (relative gap |ΣIG − Δlogit| / |Δlogit|, default baseline): " + "; ".join(
        f"{k}: median {100 * v['median']:.1f}%, IQR {100 * v['q25']:.1f}–{100 * v['q75']:.1f}%" for k, v in comp.items()), ""]

    # --- AUC
    aucs = curve_aucs(meta, raw)
    tables = {}
    L += ["## Deletion / insertion AUC", "", "Cells ranked by each method's own cell scores (signed methods: net "
          "signed sum, highest first; amplitude: Σ|x − b|; random: random order). x-axis: fraction of the 12 000 input "
          "samples replaced/restored. AUC in logit units.", ""]
    for target, title, methods in (("margin", "Common target: logit margin (pred − runner-up)", TABLE_METHODS),
                                   ("logit_pred", "Target: logit of the predicted class", TABLE_METHODS),
                                   ("margin_conf", "Target: logit margin (pred − confusable class)",
                                    ["dig_conf", "dig", "ig_pred", "amp", "random"])):
        ref = "dig_conf" if target == "margin_conf" else "dig"
        t = auc_table(aucs[target], strata, methods, ref=ref)
        tables[target] = t
        L += [f"### {title}", ""] + auc_md(t, methods, ref) + [""]
    t = auc_table(aucs["margin_cells"], strata, TABLE_METHODS)
    tables["margin_cells"] = t
    L += ["### Secondary x-axis: fraction of CELLS (each cell one step), common target margin", ""] + \
         auc_md(t, TABLE_METHODS) + [""]
    S["auc"] = tables
    fig_curves(meta, raw, os.path.join(run_dir, "curves.png"), f"{tag}: deletion / insertion curves")
    L += ["![curves](curves.png)", ""]

    # --- sanity
    san = sanity(meta, raw)
    S["sanity"] = {kind: {m: [qstats(v) for v in vs] for m, vs in d.items()} for kind, d in san.items()}
    fig_sanity(meta, san, os.path.join(run_dir, "sanity.png"), f"{tag}: model-randomization check")
    stages = ["trained"] + [f"+{c}" for c in meta["cascade"]]
    L += ["## Model-randomization sanity check (cascade, head → input)", "",
          "Spearman ρ between trained-model and randomized-model cell attributions (median [IQR] over records). "
          "Same target classes as the trained model. Amplitude does not use the model (ρ = 1 by construction); "
          "random is ρ between two independent random cell scorings.", ""]
    for kind in ("abs", "signed"):
        L += [f"**{'|attribution| per cell' if kind == 'abs' else 'signed attribution per cell'}**", "",
              "| stage | " + " | ".join({"random": "Random reference", "amp": "Amplitude (model-free)"}.get(m, NAMES[m])
                                       for m in ("dig", "ig_pred", "gxi", "amp", "random")) + " |",
              "|---|" + "---|" * 5]
        for k, st in enumerate(stages):
            L.append(f"| {st} | " + " | ".join(
                "{median:.2f} [{q25:.2f}, {q75:.2f}]".format(**qstats(san[kind][m][k]))
                for m in ("dig", "ig_pred", "gxi", "amp", "random")) + " |")
        L.append("")
    amp_rho = {kind: {m: qstats(rank_corr(raw, m, "amp", "abs" if kind == "abs" else "signed"))
                      for m in ("dig", "ig_pred", "gxi")} for kind in ("abs",)}
    S["rho_with_amplitude"] = amp_rho
    L += ["How much of each trained-model ranking is amplitude: Spearman ρ between the method's |attribution| per "
          "cell and |x − b| per cell (trained model), median [IQR]: " + ", ".join(
              f"{NAMES[m]} {v['median']:.2f} [{v['q25']:.2f}, {v['q75']:.2f}]" for m, v in amp_rho["abs"].items()) + ".", "",
          "![sanity](sanity.png)", ""]

    # --- robustness
    rob = robustness(meta, raw)
    S["robustness"] = {kind: {st: {m: qstats(v) for m, v in d.items()} for st, d in rob[kind].items()}
                       for kind in ("abs", "signed")}
    S["robustness"]["pred_flip"] = rob["pred_flip"]
    L += ["## Robustness: rank correlation with the default setting", "",
          "Default: channel-mean baseline, clean input. Spearman ρ over cells, median [IQR]. Noise: white Gaussian, "
          "per-lead SNR; target classes kept fixed; cells from the clean-signal delineation.", ""]
    for kind in ("abs", "signed"):
        L += [f"**{'|attribution| per cell' if kind == 'abs' else 'signed attribution per cell'}**", "",
              "| setting | ΔIG | IG (pred) | Grad×Input | Amplitude |", "|---|---|---|---|---|"]
        for st, d in rob[kind].items():
            L.append(f"| {st} | " + " | ".join(
                "{median:.2f} [{q25:.2f}, {q75:.2f}]".format(**qstats(d[m])) if m in d else "–"
                for m in ("dig", "ig_pred", "gxi", "amp")) + " |")
        L.append("")
    L += ["Predicted class changed by the noise: " + ", ".join(f"{s} dB {100 * v:.1f}%" for s, v in rob["pred_flip"].items()), ""]

    # --- clinical signatures
    enr = {c: enrichment(raw, recs, "dig", strata == c) for c in CLASS_NAMES}
    enr_true = {c: enrichment(raw, recs, "dig", (strata == c) & np.array([c in r["labels"] for r in recs]))
                for c in CLASS_NAMES}
    S["enrichment"] = enr
    S["enrichment_pred_and_true"] = enr_true
    fig_enrichment(enr, os.path.join(run_dir, "enrichment_cells.png"), tag)
    fig_enrichment_types(enr, os.path.join(run_dir, "enrichment_types.png"), tag)
    L += ["## Clinical signatures: |ΔIG| share vs amplitude share", "",
          "Per predicted class: mean over records of each segment type's share of |ΔIG| and of |x − b|; "
          "enrichment = ratio of the two means [95% bootstrap CI]. > 1: the model's contrastive attribution puts "
          "more weight there than amplitude alone would.", ""]
    for c in CLASS_NAMES:
        e = enr[c]
        if e["n"] == 0:
            continue
        L += [f"**pred {c}** (n = {e['n']})", "", "| | " + " | ".join(F.CELL_TYPES) + " |", "|---|" + "---|" * F.N_TYPES,
              "| |ΔIG| share | " + " | ".join(f"{100 * v:.1f}%" for v in e["type_attr_share"]) + " |",
              "| |x − b| share | " + " | ".join(f"{100 * v:.1f}%" for v in e["type_amp_share"]) + " |",
              "| enrichment | " + " | ".join(f"{p:.2f} [{lo:.2f}, {hi:.2f}]" for p, lo, hi in zip(
                  e["type_enrichment"]["point"], e["type_enrichment"]["lo"], e["type_enrichment"]["hi"])) + " |", ""]
        L += ["Lead enrichment: " + ", ".join(f"{l} {p:.2f}" for l, p in zip(LEAD_NAMES, e["lead_enrichment"]["point"])), ""]
    L += ["![types](enrichment_types.png)", "", "![cells](enrichment_cells.png)", "",
          "### Pre-registered hypotheses", "",
          "Verdict: holds if the enrichment CI lies above 1, contradicted if below 1, otherwise inconclusive.", "",
          "| id | class | hypothesis | |ΔIG| share | |x − b| share | enrichment [95% CI] | verdict | pred ∧ true: enrichment [CI], verdict |",
          "|---|---|---|---|---|---|---|---|"]
    S["hypotheses"] = {}
    for hid, cls, desc, _ in HYPOTHESES:
        r, rt = enr[cls]["hypothesis_cells"][hid], enr_true[cls].get("hypothesis_cells", {}).get(hid)
        S["hypotheses"][hid] = {"class": cls, "desc": desc, "pred": dict(r, verdict=verdict(r)),
                                "pred_and_true": dict(rt, verdict=verdict(rt)) if rt else None}
        L.append(f"| {hid} | {cls} | {desc} | {100 * r['attr_share']:.1f}% | {100 * r['amp_share']:.1f}% | "
                 f"{fmt_ci(r)} | **{verdict(r)}** | " + (f"{fmt_ci(rt)} (n={enr_true[cls]['n']}), {verdict(rt)}" if rt else "–") + " |")
    L.append("")

    # --- runner-up
    L += ["## Runner-up check", "",
          f"Runner-up calibrated probability < 0.1: subset {100 * ru_stats['subset_frac_lt_0.1']:.1f}% "
          f"(by predicted class: " + ", ".join(f"{c} {100 * v:.0f}%" for c, v in ru_stats["subset_by_pred"].items()) + "); "
          f"whole fold {meta['fold']}: {100 * ru_stats['fold_frac_lt_0.1']:.1f}% (" +
          ", ".join(f"{c} {100 * v:.0f}%" for c, v in ru_stats["fold_by_pred"].items()) + "). "
          f"Subset runner-up probability quantiles (10/25/50/75/90%): " +
          ", ".join(f"{v:.2f}" for v in ru_stats["subset_quantiles"].values()) + ". "
          f"Confusable class equals the runner-up in {100 * ru_stats['confusable_equals_runner_up']:.0f}% of records "
          "(ΔIG-vs-confusable = ΔIG there).", ""]

    # --- quality + class breakdown
    L += ["## Delineation quality and predicted class", "",
          "ΔIG advantage on the common margin target (positive = ΔIG better) [95% CI], channel-mean replacement.", "",
          "| group | n | deletion vs amplitude | insertion vs amplitude | deletion vs random | insertion vs random | deletion vs IG (pred) | insertion vs IG (pred) |",
          "|---|---|---|---|---|---|---|---|"]
    groups = [("all", np.ones(n, bool)), ("quality ok", quality == "ok"), ("quality partial", quality == "partial")] + \
             [(f"pred {c}", strata == c) for c in CLASS_NAMES] + \
             [(f"pred {c}, {q}", (strata == c) & (quality == q)) for c in CLASS_NAMES for q in ("ok", "partial")]
    S["groups"] = {}
    for gname, sel in groups:
        if sel.sum() < 2:
            continue
        cells = {}
        for mode in ("deletion", "insertion"):
            res = aucs["margin"]["mean"][mode]
            sign = -1 if mode == "deletion" else 1
            for m in ("amp", "random", "ig_pred"):
                cells[f"{mode}_{m}"] = F.stratified_bootstrap(sign * (res["dig"][sel] - res[m][sel]), strata[sel],
                                                              n_boot=N_BOOT, seed=BOOT_SEED)
        S["groups"][gname] = {"n": int(sel.sum()), **cells}
        small = " (n < 10: not interpreted)" if sel.sum() < MIN_GROUP_N else ""
        S["groups"][gname]["interpreted"] = not small
        L.append(f"| {gname}{small} | {int(sel.sum())} | " + " | ".join(
            fmt_ci(cells[f"{mo}_{m}"]) for m in ("amp", "random", "ig_pred") for mo in ("deletion", "insertion")) + " |")
    L.append("")

    L = [_escape_row(l) for l in L]
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(S, f, indent=1, default=float)
    with open(os.path.join(run_dir, "REPORT.md"), "w") as f:
        f.write("\n".join(L))
    print(f"report -> {os.path.join(run_dir, 'REPORT.md')}")
    return S


if __name__ == "__main__":
    analyze(sys.argv[1])
