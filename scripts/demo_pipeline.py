"""Single-record walkthrough of the whole pipeline (demo, fold 9 only).

  python -m scripts.demo_pipeline --record 2727
  python -m scripts.demo_pipeline --record 2727 --copy-to /some/folder

Calls the existing pipeline functions one stage at a time and saves what goes in and out of each stage to
results_term/demo/<record>/ (figures, tables, JSON, WALKTHROUGH.md, timings.json, run_config.json).
Nothing is tuned or evaluated here: one record is an illustration, not a result.

The only new code is display (figures, markdown tables). Generation uses condition B of the hallucination
study (grounded prompt, no textbook passages, LocalHFClient defaults). Two checks guard against this script
drifting from the pipeline; either one failing stops the run:
  - rag_pipeline.analyse_record() on the same record must give the same evidence, features and case query;
  - scripts.run_halluc (condition B, this record, written to <out>/study_run/) must build the same prompt
    (same request hash) and return the same text. Its context file is what the judge reads, exactly as in
    scripts/score_halluc.py.
"""
import argparse
import dataclasses
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch, Rectangle

from configs.config_1d import (CLASS_NAMES, DATA_ROOT, IG_STEPS, INDEX_DIR, LEAD_NAMES, MODEL_CHECKPOINT, NUM_CLASSES,
                               SAMPLING_RATE, STRIDE, WINDOW_SIZE)

FOLD = 9
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SUPPORT, OPPOSE = "#257de0", "#ec4647"          # diverging pair, neutral midpoint #efefef
SEG_COLS = ["TP", "P", "PR", "QRS", "ST", "T", None]


class Timer:
    def __init__(self):
        self.rows = []

    @contextmanager
    def __call__(self, name, note=""):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        row = {"stage": name, "note": note}
        yield row
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        row["seconds"] = time.perf_counter() - t0
        self.rows.append(row)
        print(f"[{row['seconds']:7.2f} s] {name}" + (f"  ({row['note']})" if row["note"] else ""), flush=True)

    def of(self, name):
        return next(r for r in self.rows if r["stage"] == name)


def table(head, rows):
    esc = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows])


def close(a, b, tol=1e-6):
    """Equal up to GPU rounding: floats within tol, everything else identical."""
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tol
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(u, v, tol) for u, v in zip(a, b))
    return a == b


def num(v, spec="+.3f", none="n/a"):
    return none if v is None else format(v, spec)


# ------------------------------------------------------------------ figures (display only)
def _bare(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_input(x, title, path):
    fig, axes = plt.subplots(12, 1, figsize=(13, 14), sharex=True)
    t = np.arange(x.shape[1]) / SAMPLING_RATE
    for ax, lead, s in zip(axes, LEAD_NAMES, x):
        ax.plot(t, s, color=INK, lw=0.8)
        ax.set_ylabel(lead, rotation=0, ha="right", va="center", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.locator_params(axis="y", nbins=3)
        _bare(ax)
    axes[-1].set_xlabel("time (s); vertical axes in mV, scaled per lead", color=MUTED)
    axes[-1].set_xlim(0, t[-1])
    axes[-1].set_xticks(range(0, 11))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_delta_ig(x, dig, leads, pred, contrast, path):
    """ECG trace over bands coloured by the sign of ΔIG, opacity by |ΔIG| (one scale for all panels)."""
    idx = [LEAD_NAMES.index(l) for l in leads]
    top = np.percentile(np.abs(dig[idx]), 99)
    t = np.arange(x.shape[1]) / SAMPLING_RATE
    fig, axes = plt.subplots(len(leads), 1, figsize=(14, 2.7 * len(leads)), sharex=True)
    for ax, lead, i in zip(axes, leads, idx):
        lo, hi = x[i].min(), x[i].max()
        pad = 0.08 * (hi - lo)
        rgba = np.zeros((1, x.shape[1], 4))
        rgba[0, :, :3] = np.where((dig[i] > 0)[:, None], to_rgb(SUPPORT), to_rgb(OPPOSE))
        rgba[0, :, 3] = np.clip(np.abs(dig[i]) / top, 0, 1) * 0.85
        ax.imshow(rgba, extent=(0, len(t) / SAMPLING_RATE, lo - pad, hi + pad), aspect="auto", interpolation="nearest")
        ax.plot(t, x[i], color=INK, lw=0.9)
        ax.set_ylabel(f"{lead}  (mV)", color=INK)
        _bare(ax)
    axes[-1].set_xlabel("time (s)", color=MUTED)
    fig.legend(handles=[Patch(color=SUPPORT, label=f"supports {pred} (ΔIG > 0)"),
                        Patch(color=OPPOSE, label=f"opposes: towards {contrast} (ΔIG < 0)")],
               loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"ΔIG = IG({pred}) − IG({contrast}); stronger colour = larger |ΔIG|", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_delineation(x, d, path):
    from scripts.run_delineation import SEGMENT_COLORS
    from src_ecg_1d.segments.delineation import LEAD_II, SEGMENT_NAMES
    show = {k: c for k, c in SEGMENT_COLORS.items() if SEGMENT_NAMES[k] != "PR"}    # P/QRS/ST/T
    fig, axes = plt.subplots(2, 1, figsize=(14, 5.4))
    for ax, (a, b) in zip(axes, ((0, 5), (5, 10))):
        t = np.arange(x.shape[1]) / SAMPLING_RATE
        ax.plot(t, x[LEAD_II], color=INK, lw=1.0)
        cuts = np.flatnonzero(np.diff(d.mask)) + 1
        for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(d.mask)]):
            if d.mask[s] in show:
                ax.axvspan(s / SAMPLING_RATE, e / SAMPLING_RATE, color=show[d.mask[s]], alpha=0.35, lw=0)
        ax.set_xlim(a, b)
        ax.set_ylabel("II  (mV)", color=INK)
        _bare(ax)
    axes[-1].set_xlabel("time (s)", color=MUTED)
    fig.legend(handles=[Patch(color=c, alpha=0.5, label=SEGMENT_NAMES[k]) for k, c in show.items()],
               loc="upper right", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Lead II delineation, quality: {d.quality} (PR and TP/baseline left unshaded)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_cells(ev, cols, labels, path):
    grid = np.full((12, len(cols)), np.nan)
    for c in ev.cells:
        grid[c.lead_index, cols.index(c.segment)] = c.signed_share
    m = np.nanmax(np.abs(grid))
    cmap = LinearSegmentedColormap.from_list("d", [OPPOSE, "#efefef", SUPPORT])
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    im = ax.imshow(grid, cmap=cmap, vmin=-m, vmax=m, aspect="auto")
    for (r, c), v in np.ndenumerate(grid):
        if not np.isnan(v):
            ax.text(c, r, f"{100 * v:+.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > 0.75 * m else INK)
    for cells, style in ((ev.supporting, "-"), (ev.opposing, "--")):
        for c in cells:
            ax.add_patch(Rectangle((cols.index(c.segment) - 0.47, c.lead_index - 0.46), 0.94, 0.92, fill=False,
                                   ec=INK, lw=1.8, ls=style))
    ax.set_xticks(range(len(cols)), labels)
    ax.set_yticks(range(12), LEAD_NAMES)
    ax.tick_params(length=0, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.outline.set_visible(False)
    cb.ax.set_yticks([-m, 0, m], [f"towards\n{ev.contrast_class}", "0", f"towards\n{ev.pred_class}"], fontsize=8)
    ax.set_title(f"Signed ΔIG share per cell (% of the record's total |ΔIG|)\nsolid box: top supporting; "
                 f"dashed box: top opposing", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", type=int, required=True, help="PTB-XL ecg_id; must be in fold 9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    ap.add_argument("--copy-to", default=None, help="also copy the finished folder here")
    ap.add_argument("--allow-dirty", action="store_true", help="development only")
    args = ap.parse_args(argv)

    from scripts import run_halluc
    from scripts.run_rag_dev import dump, report_md
    from scripts.score_halluc import _judge_label, _summ
    from src_ecg_1d.contrastive.delta_ig import compute_record_contrastive_ig
    from src_ecg_1d.contrastive.evidence import choose_contrast, extract_cell_evidence, record_evidence_query
    from src_ecg_1d.data.loaders import PTBXLECGLoader
    from src_ecg_1d.data.windowing import sliding_window
    from src_ecg_1d.evaluation.faithfulness import cell_mask
    from src_ecg_1d.evaluation.hallucination import score_report
    from src_ecg_1d.explainability.integrated_gradients import completeness_gap, integrated_gradients
    from src_ecg_1d.generation.generator import ExplanationGenerator, GenerationResult
    from src_ecg_1d.generation.llm_client import LocalHFClient
    from src_ecg_1d.generation.parser import parse_llm_response
    from src_ecg_1d.models.ecg_model import ECGClassifier1D
    from src_ecg_1d.rag_pipeline import analyse_record, thresholds_dict
    from src_ecg_1d.retrieval.case_text import case_evidence_text
    from src_ecg_1d.retrieval.retriever import Retriever
    from src_ecg_1d.segments.delineation import hr_path, record_delineation
    from src_ecg_1d.segments.features import UNRELIABLE, measure_features
    from src_ecg_1d.training.calibration import (calibration_path_for, load_calibration_for_checkpoint,
                                                 record_prediction)
    from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint
    from src_ecg_1d.utils.run_logging import require_clean_tree, save_run_config
    from src_ecg_1d.verification.verifier import Verifier
    import wfdb

    git = require_clean_tree(args.allow_dirty, "demo_pipeline")
    T = Timer()
    eid = args.record

    # ---- fold check, before anything is read from the record itself
    with T("setup: PTB-XL metadata"):
        loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
        meta = loader.meta_df[loader.meta_df["ecg_id"] == eid]
        if meta.empty:
            sys.exit(f"record {eid} is not in PTB-XL")
        fold = int(meta.iloc[0]["strat_fold"])
        if fold != FOLD:
            sys.exit(f"REFUSED: record {eid} is in fold {fold}; this demo runs on fold {FOLD} records only")
        rec = next((r for r in loader.get_records() if int(r["ecg_id"]) == eid), None)
        if rec is None:
            sys.exit(f"record {eid} has no diagnostic class label")
        meta = meta.iloc[0]

    out = os.path.join("results_term", "demo", str(eid))
    os.makedirs(out, exist_ok=True)
    P = lambda f: os.path.join(out, f)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with T("setup: load classifier + calibration"):
        model = ECGClassifier1D(num_classes=NUM_CLASSES)
        load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
        model.to(device).eval()
        cal = load_calibration_for_checkpoint(args.checkpoint)
        thr = thresholds_dict(cal)

    # ---- 1 input
    with T("1 input"):
        x = loader.load_ecg(rec["record_path"])
        labels = sorted(rec["labels"])
        fig_input(x, f"PTB-XL record {eid} (fold {fold}); true labels: {', '.join(labels)}", P("01_input.png"))

    # ---- 2 classifier
    with T("2 classifier"):
        wins = sliding_window(x, WINDOW_SIZE, STRIDE)
        if len(wins) != 1:
            sys.exit(f"{len(wins)} windows; the completeness gap below assumes one window per record")
        xt = torch.tensor(wins[0], dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(xt)[0].float().cpu().numpy()
        rp0 = record_prediction(logits[None], cal)
        c_idx, source = choose_contrast(rp0["probs"], rp0["pred_class"], rp0["runner_up_class"])
    pred, contrast = rp0["pred_class_name"], CLASS_NAMES[c_idx]
    t2 = table(["class", "logit", "raw probability", "calibrated probability", "frozen threshold", "called positive",
                "true label", "role"],
               [[c, f"{logits[i]:+.2f}", f"{rp0['raw_probs'][i]:.3f}", f"{rp0['probs'][i]:.3f}", f"{thr[c]:.3f}",
                 "**yes**" if c in rp0["positive_labels"] else "no", "yes" if c in labels else "no",
                 "**predicted**" if c == pred else "**contrast**" if c == contrast else ""]
                for i, c in enumerate(CLASS_NAMES)])

    # ---- 3 ΔIG
    with T("3 delta IG") as row:
        dig, _, rp = compute_record_contrastive_ig(model, x, device, cal, include_attention=False, steps=IG_STEPS,
                                                   contrast_class=c_idx)
        t_ig = time.perf_counter()
        base = xt.mean(dim=-1, keepdim=True).expand_as(xt)
        gaps = {CLASS_NAMES[c]: completeness_gap(model, xt, base, c, integrated_gradients(model, xt, c, base, IG_STEPS))
                for c in (rp["pred_class"], c_idx)}
        # ΔIG gap: as in scripts/choose_ig_steps.py
        d_f = gaps[pred]["delta_f"] - gaps[contrast]["delta_f"]
        dgap = {"sum_attr": float(dig.sum()), "delta_f": d_f, "abs_error": abs(float(dig.sum()) - d_f)}
        dgap["rel_error"] = dgap["abs_error"] / max(abs(d_f), 1e-12)
        gaps[f"ΔIG ({pred} − {contrast})"] = dgap
        lead_abs = np.abs(dig).sum(axis=1) / np.abs(dig).sum()
        leads3 = [LEAD_NAMES[i] for i in sorted(np.argsort(-lead_abs)[:3])]
        fig_delta_ig(x, dig, leads3, pred, contrast, P("03_delta_ig.png"))
        row["note"] = f"of which {time.perf_counter() - t_ig:.2f} s is the gap check and the figure"
    np.save(P("delta_ig.npy"), dig)
    t3 = table(["pass", "sum of attributions", "logit(x) − logit(flat baseline)", "absolute gap", "relative gap"],
               [[k, f"{g['sum_attr']:+.4f}", f"{g['delta_f']:+.4f}", f"{g['abs_error']:.4f}", f"{100 * g['rel_error']:.2f}%"]
                for k, g in gaps.items()])

    # ---- 4 delineation
    with T("4 delineation", "NeuroKit2 recomputed, cache not used") as row:
        d = record_delineation(rec, use_cache=False)
        fig_delineation(x, d, P("04_delineation.png"))
    d_cached = record_delineation(rec)
    if not np.array_equal(d.mask, d_cached.mask):
        sys.exit("cached delineation differs from the recomputed one")

    # ---- 5 cells
    with T("5 cells"):
        cm = None if d.quality == "failed" else cell_mask(d.mask, d.boundaries)
        ev = extract_cell_evidence(dig, x, cm, d.quality, rp["probs"], rp["pred_class"], c_idx, source,
                                   rp["runner_up_class"], rp["positive_labels"], ecg_id=eid)
        cols = [s for s in SEG_COLS if any(c.segment == s for c in ev.cells)]
        clab = [s or ("whole lead" if ev.granularity == "lead" else "undelineated") for s in cols]
        fig_cells(ev, cols, clab, P("05_cells.png"))
    top_s, top_o = {(c.lead, c.segment) for c in ev.supporting}, {(c.lead, c.segment) for c in ev.opposing}

    def cell(l, s):
        c = ev.cell(l, s)
        if c is None:
            return ""
        v = f"{100 * c.signed_share:+.1f}"
        return f"**▲ {v}**" if (l, s) in top_s else f"**▼ {v}**" if (l, s) in top_o else v
    t5 = table(["lead"] + clab + ["lead total"],
               [[l] + [cell(l, s) for s in cols] + [f"{100 * sum(c.signed_share for c in ev.cells if c.lead == l):+.1f}"]
                for l in LEAD_NAMES])

    # ---- 6 measurements
    with T("6 measurements"):
        x_hr = wfdb.rdsamp(hr_path(rec["record_path"]))[0].T.astype(np.float32)
        f = measure_features(x, d, rec.get("sex"), rec.get("age"), x_hr=x_hr)
    with T("6b PTB-XL+ reference tables", "two CSVs for all of PTB-XL, only for the comparison"):
        s12, ug = run_halluc.reference_tables([eid])
        ref = run_halluc.ref_context(eid, s12, ug, rec.get("sex"))
    yn = lambda v: "n/a" if v is None else "met" if v else "not met"
    t6a = table(["measurement", "ours (features.py)", "PTB-XL+ reference", "flagged uncertain by us"],
                [["QRS duration", f"{num(f.qrs_duration_ms, '.0f')} ms, {f.qrs_status}",
                  f"{num(ref.get('qrs_ms'), '.0f')} ms (12SL)", "yes" if f.qrs_uncertain else "no"],
                 ["Sokolow-Lyon (≥ 3.5 mV)", f"{num(f.sokolow_lyon_mv, '.2f')} mV, {yn(f.sokolow_lyon_met)}",
                  f"{num(ref.get('sokolow_mv'), '.2f')} mV, {yn(ref.get('sokolow_met'))} (12SL)",
                  "yes" if f.voltage_uncertain else "no"],
                 [f"Cornell (≥ {f.cornell_threshold_mv} mV)", f"{num(f.cornell_mv, '.2f')} mV, {yn(f.cornell_met)}",
                  f"{num(ref.get('cornell_mv'), '.2f')} mV, {yn(ref.get('cornell_met'))} (12SL)",
                  "yes" if f.voltage_uncertain else "no"]])
    rows6 = []
    for lf in f.leads:
        r = ref["leads"].get(lf.lead, {})
        st_r, both = r.get("st_j60"), None not in (lf.st_j60_mv, r.get("st_j60"))
        if st_r is None or lf.st_j60_mv is None:
            diff = "n/a"
        else:
            diff = f"{lf.st_j60_mv - st_r:+.3f}"
        t_same = "n/a" if None in (lf.t_polarity, r.get("t_cat")) else "yes" if lf.t_polarity == r["t_cat"] else "**no**"
        rows6.append([lf.lead, num(lf.st_j60_mv) + (" (?)" if lf.st_uncertain else ""), lf.st_status or "n/a", num(st_r),
                      diff, (lf.t_polarity or "n/a") + (" (?)" if lf.t_uncertain else ""), r.get("t_cat") or "n/a", t_same])
    t6b = table(["lead", "ST J+60 ours (mV)", "our ST status", "ST J+60 Uni-G (mV)", "difference", "T ours", "T Uni-G",
                 "T agrees"], rows6)

    # ---- 7 retrieval
    with T("setup: load embedder + indices"):
        retriever = Retriever(INDEX_DIR)
    with T("7 retrieval"):
        query, case_query = record_evidence_query(ev), case_evidence_text(ev, f)
        rr_full = retriever.retrieve(query, case_query_text=case_query)
        rr = dataclasses.replace(rr_full, textbook_results=[])     # as in run_halluc: textbook excluded
    folds = loader.meta_df.set_index("ecg_id")["strat_fold"]
    cases = [{"rank": i, "ecg_id": int(r.entry.record_id), "fold": int(folds[r.entry.record_id]),
              "similarity": float(r.similarity_score), "true_labels": r.entry.true_labels,
              "model_pred": r.entry.pred_class, "contrast": r.entry.contrast_class,
              "text": r.entry.embedded_text} for i, r in enumerate(rr.case_results, 1)]
    if any(c["fold"] > 8 for c in cases):
        sys.exit("a retrieved case is outside folds 1-8")
    t7 = table(["rank", "training record", "fold", "similarity", "true labels", "model predicted", "contrast",
                "shares a true label with this record"],
               [[c["rank"], c["ecg_id"], c["fold"], f"{c['similarity']:.3f}", ", ".join(c["true_labels"]),
                 c["model_pred"], c["contrast"], "yes" if set(c["true_labels"]) & set(labels) else "no"] for c in cases])

    # ---- 8 prompt
    llm = LocalHFClient()
    gen = ExplanationGenerator(llm)
    with T("8 prompt"):
        sp = gen.build_prompt(ev, rr, thr, f, use_features=True)
    open(P("08_prompt.md"), "w").write(f"# SYSTEM\n\n{sp.system_prompt}\n\n# USER\n\n{sp.user_prompt}\n")

    # ---- 9 generation
    with T("9 generation") as row:
        r = llm.generate(sp.system_prompt, sp.user_prompt)
        row["note"] = (f"from the response cache; the original generation took {r.seconds:.1f} s" if r.cached
                       else f"new: {r.seconds:.1f} s generating, the rest is loading the model")
    open(P("09_report.md"), "w").write(r.text + "\n")

    # ---- 10 verifier
    verifier = Verifier(embedder=retriever.embedder)
    with T("10 verifier"):
        g = GenerationResult(sp, r.text, parse_llm_response(r.text, sp.tag_registry), r)
        rep = verifier.verify(g, ev)
    ver_md = report_md(rep, ev)
    open(P("10_verification.md"), "w").write(ver_md)

    # ---- consistency with the pipeline and with the study's own code path
    with T("check: analyse_record gives the same analysis"):
        a = analyse_record(model, cal, loader, rec, device)
        same = {"evidence": close(a.evidence.to_dict(), ev.to_dict()),
                "features": json.dumps(a.features.to_dict(), default=str) == json.dumps(f.to_dict(), default=str),
                "queries": (a.query, a.case_query) == (query, case_query),
                "delta_ig_max_abs_diff": float(np.abs(a.delta_ig - dig).max())}
    if not (same["evidence"] and same["features"] and same["queries"]):
        sys.exit(f"stage-by-stage analysis differs from analyse_record: {same}")
    with T("check: run_halluc condition B, builds the judge's context"):
        study = os.path.join(out, "study_run")
        shutil.rmtree(study, ignore_errors=True)                  # our own output of an earlier demo run
        run_halluc.main(["run", "--fold", str(FOLD), "--ecg-ids", str(eid), "--name", f"demo/{eid}/study_run",
                         "--conditions", "B", "--checkpoint", args.checkpoint, "--seed", str(args.seed)]
                        + (["--allow-dirty"] if args.allow_dirty else []))
        B = json.load(open(os.path.join(study, "B", f"{eid}.json")))
        ctx = json.load(open(os.path.join(study, "contexts", f"{eid}.json")))
    if (B["request_hash"], B["text"]) != (r.request_hash, r.text):
        sys.exit("run_halluc built a different prompt or got a different text")

    # ---- 11 judge
    with T("11 judge"):
        sc = score_report(r.text, dict(ctx, valid_tags=B["valid_tags"]), tagged=True)
    spec = [c for c in sc["claims"] if c["record_specific"]]
    t11 = table(["#", "claim", "vs PTB-XL+", "vs our evidence", "vs true labels", "overall", "why"],
                [[i, c["text"], c["verdict"]["reference"], c["verdict"]["our_evidence"], c["verdict"]["truth"],
                  {"no": "**unsupported**", "yes": "supported"}.get(_judge_label(c), "unverifiable"),
                  "<br>".join(_summ(z) for z in c["assertions"])] for i, c in enumerate(spec, 1)])
    general = "\n".join(f"- {c['text']}" for c in sc["claims"] if not c["record_specific"]) or "- (none)"
    open(P("11_judge.md"), "w").write(f"# Independent judge, record {eid}\n\n{t11}\n\nGeneral claims (not scored):\n\n{general}\n")

    # ---- save machine-readable outputs
    dump({"probs": rp["probs"], "raw_probs": rp["raw_probs"], "thresholds": thr, "positive": rp["positive_labels"],
          "pred": pred, "contrast": contrast, "contrast_source": source, "true_labels": labels,
          "completeness": gaps, "leads_plotted": leads3, "delineation_quality": d.quality,
          "delineation_reasons": d.quality_reasons, "evidence": ev.to_dict(), "features": f.to_dict(), "reference": ref,
          "query_textbook": query, "query_case": case_query, "cases": cases, "consistency": same}, P("stages.json"))
    dump(dataclasses.asdict(r), P("llm.json"))
    dump({"claims": [{"claim": dataclasses.asdict(cv.claim), "overall": cv.overall_status.value,
                      "checks": [dataclasses.asdict(z) for z in cv.check_results]} for cv in rep.claim_verifications],
          "untagged_sentences": rep.untagged_sentences, "aggregate": rep.aggregate_metrics}, P("10_verification.json"))
    dump(sc, P("11_judge.json"))
    dump(T.rows, P("timings.json"))
    save_run_config(out, vars(args), {"git_at_start": git, "llm": llm.settings(), "torch": torch.__version__,
                                      "device": str(device), "checkpoint_sha256": file_sha256(args.checkpoint),
                                      "calibration_sha256": file_sha256(calibration_path_for(args.checkpoint)),
                                      "script_sha256": file_sha256(__file__), "case_index_dir": retriever.case_dir})

    # ---- WALKTHROUGH.md
    def took(*names):
        return "*Time: " + "; ".join(f"{T.of(n)['seconds']:.2f} s" + (f" ({T.of(n)['note']})" if T.of(n)["note"] else "")
                                     for n in names) + ".*"
    m = rep.aggregate_metrics
    fails = {k: v for k, v in m["check_failure_counts"].items() if v}
    vcount = lambda s, v: sum(c["verdict"][s] == v for c in spec)
    t_pairs = [(lf.t_polarity, ref["leads"].get(lf.lead, {}).get("t_cat")) for lf in f.leads]
    t_known = [p for p in t_pairs if None not in p]
    st_d = [abs(lf.st_j60_mv - ref["leads"][lf.lead]["st_j60"]) for lf in f.leads
            if lf.st_j60_mv is not None and ref["leads"].get(lf.lead, {}).get("st_j60") is not None]
    missed = [c for c in labels if c not in rp["positive_labels"]]
    extra = [c for c in rp["positive_labels"] if c not in labels]
    call = ("The positive calls match the true labels exactly." if not missed and not extra else
            " ".join(([f"Missed true label(s): {', '.join(missed)}."] if missed else [])
                     + ([f"Called positive but not a true label: {', '.join(extra)}."] if extra else [])))
    names = lambda cs: ", ".join(f"{c.name()} ({100 * c.signed_share:+.1f}%)" for c in cs) or "none"
    tot = float(np.abs(dig).sum())
    ig_note = (f"The ΔIG gap is {100 * dgap['rel_error']:.0f}% of the logit change"
               + (f", which is large: the two classes' changes nearly cancel ({d_f:+.2f}), so a small numerical error looks big"
                  if dgap["rel_error"] > 0.10 else "")
               + f". Relative to the total |ΔIG| ({tot:.0f}), the scale used for the shares in stage 5, it is "
                 f"{100 * dgap['abs_error'] / tot:.2f}%; a cell needs at least 1% to count as evidence.")
    if logits[rp["pred_class"]] < logits[c_idx]:
        ig_note += (f" Also, the raw logits rank {contrast} above {pred} ({logits[c_idx]:+.2f} against "
                    f"{logits[rp['pred_class']]:+.2f}); only calibration puts {pred} first. ΔIG explains raw logits, so here it "
                    "explains a comparison the prediction reverses.")
    # claims the judge finds unsupported against the text of claims whose verifier CONTENT checks passed
    content = ("semantic_consistency", "attribution_crosscheck")
    slipped = [c["text"] for c in spec if _judge_label(c) == "no" and any(
        c["text"][:40] in cv.claim.claim_text and all(z.status.value == "pass" for z in cv.check_results
                                                      if z.check_name in content) for cv in rep.claim_verifications)]
    slip_note = ("" if not slipped else " **Unsupported according to the judge, yet passed by both verifier content checks:** "
                 + "; ".join(f'"{q}"' for q in slipped) + ". Without a cited tag, the consistency check has nothing to "
                 "compare the claim with; only a tag check can stop it.")
    sims = [c["similarity"] for c in cases]
    n_share = sum(bool(set(c["true_labels"]) & set(labels)) for c in cases)
    W = f"""# Walkthrough: PTB-XL record {eid}

One fold-{fold} record followed through every stage. It is an illustration, not a result: nothing here estimates how well
the system works in general. All numbers come from the pipeline's own functions, run by `scripts/demo_pipeline.py`.

**In one line:** true labels {', '.join(labels)}; the model calls {', '.join(rp['positive_labels']) or 'nothing'} positive, top class
{pred}; the explanation contrasts {pred} with {contrast}; the report has {m['total_claims']} counted claims, of which the verifier fails
{m['failed']}; the independent judge checks {len(spec)} record-specific claims.

## 1. Input

**In:** the 100 Hz recording (12 leads × {x.shape[1]} samples, 10 s). **Out:** the same array, in mV; no filtering.

True labels: **{', '.join(labels)}**. PTB-XL codes: `{meta['scp_codes']}`. Sex {rec.get('sex')}, age {num(rec.get('age'), '.0f')}.
Original PTB-XL report text: "{meta['report']}"

![12 leads](01_input.png)

**Notice:** the classifier sees only this signal. Labels, sex and age are not model inputs; sex and age are used later for the
Cornell and ST thresholds.

{took('1 input')}

## 2. Classifier

**In:** the 12-lead signal. **Out:** five independent probabilities (a record can have several labels).

{t2}

Predicted (highest calibrated probability): **{pred}**. Contrast: **{contrast}** ({'the runner-up' if source == 'runner_up' else 'the pre-registered confusable class, because the runner-up is below 0.1'}).

**Notice:** {call} Raw sigmoid values are inflated by the class weights used in training, so only the calibrated column is used;
each class has its own threshold, chosen on fold 9. Because this record is itself in fold 9, it helped to fit the calibration and thresholds.

{took('2 classifier')}

## 3. Contrastive Integrated Gradients (ΔIG)

**In:** the signal, the model and the pair {pred}/{contrast}. **Out:** one signed number per lead and sample: did it push the model
towards {pred} (positive) or {contrast} (negative), compared with a flat line at each lead's mean?

{t3}

![ΔIG on three leads](03_delta_ig.png)

**Notice:** completeness means the attributions must add up to the change in the logit; the gap is the numerical error with
{IG_STEPS} steps. The three leads shown are those with the largest share of |ΔIG| ({', '.join(f'{l} {100 * lead_abs[LEAD_NAMES.index(l)]:.0f}%' for l in leads3)}).
{ig_note}
The sign flips quickly from sample to sample, which is why the next stages sum it over whole waves.

{took('3 delta IG')}

## 4. Delineation

**In:** lead II. **Out:** where each P wave, QRS, ST segment and T wave starts and ends, used for all 12 leads.

Quality flag: **{d.quality}**{' (' + '; '.join(d.quality_reasons) + ')' if d.quality_reasons else ''}. Beats found: {d.stats['n_beats']}.

![Lead II segments](04_delineation.png)

**Notice:** the flag describes how many beats needed fallback rules; it does not prove that every boundary is right, so check the shading
against the trace, especially on irregular beats.

{took('4 delineation')}

## 5. Lead × segment cells

**In:** the ΔIG map and the segments. **Out:** one signed share per cell: ΔIG summed over the cell, as a percentage of the record's total |ΔIG|.
▲ marks the top supporting cells (towards {pred}), ▼ the top opposing cells (towards {contrast}).

{t5}

![Cells](05_cells.png)

- Top supporting: {names(ev.supporting)}
- Top opposing: {names(ev.opposing)}
- Total net share: {100 * ev.total_net_share:+.1f}%; cells of at least 1%: {ev.n_supporting} supporting, {ev.n_opposing} opposing
- Flags: {'; '.join(ev.flag_texts()) or 'none'}

**Notice:** shares are small because positive and negative samples cancel inside a cell. They describe what moved the model, not
what is clinically abnormal. "Undelineated" samples lie at the edges of the record or in long gaps and are never given a wave name.

{took('5 cells')}

## 6. Measurements

**In:** the 500 Hz version of the record and the segments. **Out:** classical ECG measurements, independent of the model.

{t6a}

{t6b}

"(?)" marks a value our code itself flags as uncertain. {'Notes: ' + ' '.join(n.rstrip('.') + '.' for n in f.notes) if f.notes else ''}

**Notice:** T polarity agrees in {sum(p[0] == p[1] for p in t_known)} of {len(t_known)} leads; the ST level differs from Uni-G by {np.median(st_d) if st_d else float('nan'):.3f} mV (median) and
{max(st_d) if st_d else float('nan'):.3f} mV (largest). {', '.join(sorted(UNRELIABLE))} are always shown as uncertain because they agreed too poorly with
PTB-XL+ in validation. PTB-XL+ is also computed by algorithms, not measured by a cardiologist.

{took('6 measurements', '6b PTB-XL+ reference tables')}

## 7. Retrieval

**In:** a text description of the cells and measurements, with no class names. **Out:** the five most similar of {len(retriever.case_index.entries):,} training records (folds 1–8).

> {case_query}

{t7}

**Notice:** {n_share} of 5 cases share a true label with this record. Similarity compares text descriptions, not signals. All five
similarities lie between {min(sims):.3f} and {max(sims):.3f} whatever the label, so a value close to 1 is not strong evidence of the same diagnosis. Textbook passages are also retrieved by the code but
removed before the prompt, as in the hallucination study.

{took('7 retrieval')}

## 8. Prompt

**In:** stages 2, 5, 6 and 7. **Out:** the exact text sent to the language model ({len(sp.system_prompt) + len(sp.user_prompt):,} characters{f", {r.usage['input_tokens']:,} tokens" if r.usage.get('input_tokens') else ''}). Also in [08_prompt.md](08_prompt.md).

<details><summary>System prompt</summary>

~~~text
{sp.system_prompt}
~~~

</details>

<details open><summary>User prompt</summary>

~~~text
{sp.user_prompt}
~~~

</details>

**Notice:** each fact has a tag ([P], [E], [M], [C]) that the report must cite. The true labels of this record are not in the prompt; those of the retrieved cases are.

{took('8 prompt')}

## 9. Generation

**In:** the prompt. **Out:** the report, from `{llm.model}` (4-bit, greedy, at most {llm.max_new_tokens} new tokens: the settings of the
hallucination study). Output: {r.usage.get('output_tokens')} tokens; stopped because: {'it finished' if r.stop_reason == 'eos' else 'it reached the token limit, so the text is cut off'}.

~~~text
{r.text}
~~~

**Notice:** the next two stages check this text claim by claim. {len(set(t for c in g.parsed_response.claims for t in c.tag_ids))} different tags are cited out of {len(sp.tag_registry)} available.

{took('9 generation')}

## 10. Verifier (part of the pipeline)

**In:** the report, the tags and the full cell table. **Out:** four checks per claim: has a tag, the tag exists, the claim matches the cited
item, its direction matches ΔIG.

{ver_md.split(chr(10), 2)[2]}
**Notice:** {('failures come from: ' + ', '.join(f'{k} ({v})' for k, v in fails.items()) + '.') if fails else 'no claim failed.'} A failed tag check says the claim is not traceable, not that it is false. The
verifier checks the report against our own evidence, so it cannot see an error in that evidence.

{took('10 verifier')}

## 11. Independent judge (evaluation only)

**In:** the report text, PTB-XL+ measurements, our evidence and the true labels. **Out:** a verdict per record-specific claim. It shares no code with the verifier and splits the text itself, so claim numbers differ from stage 10.

{t11}

General claims (counted, not scored):

{general}

**Notice:** against PTB-XL+, {vcount('reference', 'supported')} claims are supported and {vcount('reference', 'unsupported')} unsupported ("n/a": no waveform finding to check); against our own
evidence {vcount('our_evidence', 'supported')} and {vcount('our_evidence', 'unsupported')}; against the true labels {vcount('truth', 'supported')} and {vcount('truth', 'unsupported')}. The judge is rule-based and can miss or misread a sentence.{slip_note}

{took('11 judge')}

## Timings

{table(['stage', 'seconds', 'note'], [[q['stage'], f"{q['seconds']:.2f}", q['note']] for q in T.rows])}

Total {sum(q['seconds'] for q in T.rows):.1f} s, excluding Python imports and writing this file. "setup" is loading, needed once per session; the two "check" rows
confirm that this demo matches `analyse_record` and the hallucination study's code (same prompt hash, same text) and are not pipeline stages.
"""
    open(P("WALKTHROUGH.md"), "w").write(W)
    if args.copy_to:
        shutil.copytree(out, args.copy_to, dirs_exist_ok=True)
        print(f"copied to {args.copy_to}")
    print(f"DONE {out}")


if __name__ == "__main__":
    main()
