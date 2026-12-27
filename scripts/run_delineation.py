# scripts/run_delineation.py
#
# Delineate every PTB-XL record of folds 1-9 (cached under
# data/cache/segments/), then report delineation quality (ok / partial /
# failed) overall, by diagnostic superclass and by the PTB-XL signal-quality
# columns, and plot 6 fold-9 examples with segment overlays.
#
# Fold 10 is never touched (folds are an argument; 10 is refused).
#
# Usage: python -m scripts.run_delineation --seed 0 --workers 4

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from configs.config_1d import CLASS_NAMES, DATA_ROOT, LEAD_NAMES, SAMPLING_RATE
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.segments.delineation import (DEFAULT_SOURCE_FS, FIDUCIALS, METHOD, SEGMENT_NAMES, VERSION,
                                             record_delineation)
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

OUT_DIR = os.path.join("results_term", "segments")
QUALITY_COLUMNS = ("static_noise", "baseline_drift", "burst_noise", "electrodes_problems")
QUALITIES = ("ok", "partial", "failed")
# categorical slots 1-5 of the reference palette, fixed order; TP/baseline unfilled
SEGMENT_COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600", 5: "#ee7fac"}


def _one(args):
    rec, source_fs = args
    d = record_delineation(rec, source_fs=source_fs)
    return {"ecg_id": int(rec["ecg_id"]), "quality": d.quality, "reasons": "; ".join(d.quality_reasons),
            "n_beats": d.stats["n_beats"],
            **{k: round(v, 4) for k, v in d.stats.items() if k.startswith("frac_")},
            **{f"share_{k}": round(v, 4) for k, v in d.stats["label_fractions"].items()}}


def rates(rows):
    n = len(rows)
    out = {"n": n}
    for q in QUALITIES:
        out[q] = sum(r["quality"] == q for r in rows) / n if n else float("nan")
    return out


def plot_examples(examples, loader, source_fs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    leads = (1, 7)                                   # II (delineated) and V2
    fig, axes = plt.subplots(len(examples), 1, figsize=(15, 2.6 * len(examples)), squeeze=False)
    for ax, (why, rec) in zip(axes[:, 0], examples):
        d = record_delineation(rec, source_fs=source_fs)
        ecg = loader.load_ecg(rec["record_path"])
        t = np.arange(ecg.shape[1]) / SAMPLING_RATE
        offs = 0.0
        for li in leads:
            x = ecg[li] - np.median(ecg[li])
            span = max(np.ptp(x), 1e-6)
            ax.plot(t, x + offs, color="#333333", lw=0.8)
            ax.text(-0.15, offs, LEAD_NAMES[li], ha="right", va="center", fontsize=9, color="#555555")
            offs -= span * 1.1
        m = d.mask
        start = 0
        for i in range(1, len(m) + 1):
            if i == len(m) or m[i] != m[start]:
                if m[start] in SEGMENT_COLORS:
                    ax.axvspan(start / SAMPLING_RATE, i / SAMPLING_RATE, color=SEGMENT_COLORS[m[start]],
                               alpha=0.28, lw=0)
                start = i
        labels = "/".join(sorted(rec["labels"]))
        reason = f" ({'; '.join(d.quality_reasons)})" if d.quality_reasons else ""
        ax.set_title(f"ecg_id {rec['ecg_id']}  [{labels}]  quality: {d.quality}{reason}  - {why}",
                     fontsize=10, loc="left")
        ax.set_yticks([])
        ax.set_xlim(0, ecg.shape[1] / SAMPLING_RATE)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[-1, 0].set_xlabel("time (s)")
    handles = [Patch(color=c, alpha=0.5, label=SEGMENT_NAMES[k]) for k, c in SEGMENT_COLORS.items()]
    handles.append(Patch(facecolor="white", edgecolor="#999999", label="TP/baseline (unfilled)"))
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"NeuroKit2 dwt delineation of lead II ({source_fs} Hz source), same boundaries on every lead",
                 y=1.02, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", default="1-9")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--source-fs", type=int, default=DEFAULT_SOURCE_FS, choices=(100, 500))
    p.add_argument("--max-records", type=int, default=None, help="for timing / development")
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)
    lo, hi = (int(v) for v in args.folds.split("-")) if "-" in args.folds else (int(args.folds),) * 2
    folds = set(range(lo, hi + 1))
    if 10 in folds:
        raise SystemExit("fold 10 is closed for delineation statistics")
    git = require_clean_tree(args.allow_dirty, "delineation run")

    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    records = [r for r in loader.get_records() if r["strat_fold"] in folds]
    if args.max_records:
        records = records[: args.max_records]
    meta = pd.read_csv(os.path.join(DATA_ROOT, "ptbxl_database.csv"), index_col="ecg_id")

    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        rows = []
        for i, row in enumerate(pool.imap(_one, [(r, args.source_fs) for r in records], chunksize=16)):
            rows.append(row)
            if (i + 1) % 2000 == 0:
                el = time.perf_counter() - t0
                print(f"  {i + 1}/{len(records)}  {el:.0f} s  ({el / (i + 1) * 1000:.0f} ms/record)", flush=True)
    secs = time.perf_counter() - t0
    by_id = {r["ecg_id"]: r for r in rows}
    for rec in records:
        row = by_id[int(rec["ecg_id"])]
        row["fold"] = int(rec["strat_fold"])
        row["labels"] = "/".join(sorted(rec["labels"]))
        for c in QUALITY_COLUMNS:
            v = meta.at[int(rec["ecg_id"]), c]
            row[c] = int(isinstance(v, str) and v.strip() != "")

    summary = {"overall": rates(rows),
               "by_superclass": {c: rates([r for r in rows if c in r["labels"].split("/")]) for c in CLASS_NAMES},
               "by_signal_quality": {c: {"present": rates([r for r in rows if r[c]]),
                                         "absent": rates([r for r in rows if not r[c]])} for c in QUALITY_COLUMNS},
               "any_noise_flag": {"present": rates([r for r in rows if any(r[c] for c in QUALITY_COLUMNS)]),
                                  "absent": rates([r for r in rows if not any(r[c] for c in QUALITY_COLUMNS)])},
               "by_fold": {f: rates([r for r in rows if r["fold"] == f]) for f in sorted(folds)},
               "partial_reasons": {}, "failed_reasons": {},
               "mean_label_share_ok": {s: float(np.mean([r[f"share_{s}"] for r in rows if r["quality"] == "ok"]))
                                       for s in SEGMENT_NAMES},
               "median_beats": float(np.median([r["n_beats"] for r in rows])),
               "fallback_rates_all_beats_mean": {k: float(np.mean([r[k] for r in rows if r["quality"] != "failed"]))
                                                for k in rows[0] if k.startswith("frac_")},
               "seconds": secs, "ms_per_record": 1000 * secs / len(rows)}
    for q in ("partial", "failed"):
        cnt = {}
        for r in rows:
            if r["quality"] == q:
                for reason in r["reasons"].split("; "):
                    key = reason.split(" in ")[0] if q == "partial" else reason.split(":")[0].split(" outside")[0]
                    key = "".join(ch for ch in key if not ch.isdigit()).strip()
                    cnt[key] = cnt.get(key, 0) + 1
        summary[f"{q}_reasons"] = dict(sorted(cnt.items(), key=lambda kv: -kv[1]))

    # 6 fold-9 examples: 2 ok, 2 partial, 2 MI or CD
    rng = np.random.default_rng(args.seed)
    f9 = [r for r in records if r["strat_fold"] == 9]
    examples, used = [], set()
    def take(pred, k, why):
        cand = [r for r in f9 if pred(r) and int(r["ecg_id"]) not in used]
        for j in rng.permutation(len(cand))[:k]:
            examples.append((why, cand[j])); used.add(int(cand[j]["ecg_id"]))
    q9 = {r["ecg_id"]: r["quality"] for r in rows}
    take(lambda r: q9[int(r["ecg_id"])] == "ok" and r["labels"] == {"NORM"}, 2, "ok, NORM")
    take(lambda r: q9[int(r["ecg_id"])] == "partial", 2, "partial")
    take(lambda r: "MI" in r["labels"] and q9[int(r["ecg_id"])] != "failed", 1, "MI")
    take(lambda r: "CD" in r["labels"] and q9[int(r["ecg_id"])] != "failed", 1, "CD")
    os.makedirs(OUT_DIR, exist_ok=True)
    if examples:
        plot_examples(examples, loader, args.source_fs, os.path.join(OUT_DIR, "examples_fold9.png"))

    with open(os.path.join(OUT_DIR, "delineation_records.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out = {"summary": summary, "method": METHOD, "version": VERSION, "source_fs": args.source_fs,
           "fiducials": list(FIDUCIALS), "examples": [[why, int(r["ecg_id"])] for why, r in examples],
           "git": git, "args": vars(args), "command": " ".join(sys.argv), "config_1d": config_snapshot()}
    with open(os.path.join(OUT_DIR, "delineation_quality.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)

    def line(name, r):
        return f"| {name} | {r['n']} | {100 * r['ok']:.1f}% | {100 * r['partial']:.1f}% | {100 * r['failed']:.1f}% |"
    hdr = ["| group | n | ok | partial | failed |", "|---|---|---|---|---|"]
    L = ["# Delineation quality, folds " + args.folds, "",
         f"NeuroKit2 dwt on lead II, {args.source_fs} Hz source, rules VERSION {VERSION} "
         f"(src_ecg_1d/segments/delineation.py). {len(rows)} records, {secs:.0f} s "
         f"({summary['ms_per_record']:.0f} ms/record, {args.workers} workers).", "",
         "## Overall and by superclass (multi-label records count in each of their classes)", "", *hdr,
         line("all", summary["overall"]), *[line(c, summary["by_superclass"][c]) for c in CLASS_NAMES], "",
         "## By PTB-XL signal-quality annotation (column non-empty = present)", "", *hdr]
    for c in QUALITY_COLUMNS:
        L += [line(f"{c} present", summary["by_signal_quality"][c]["present"]),
              line(f"{c} absent", summary["by_signal_quality"][c]["absent"])]
    L += [line("any of the four present", summary["any_noise_flag"]["present"]),
          line("none present", summary["any_noise_flag"]["absent"]), "",
          "## Reasons", "", f"partial: {summary['partial_reasons']}", "", f"failed: {summary['failed_reasons']}", "",
          "## Mean fallback rate per beat (records not failed)", "",
          *[f"- {k[5:]}: {100 * v:.1f}%" for k, v in summary["fallback_rates_all_beats_mean"].items()], "",
          "## Mean share of the record per label (ok records)", "",
          *[f"- {k}: {100 * v:.1f}%" for k, v in summary["mean_label_share_ok"].items()], "",
          f"Examples: {out['examples']} -> examples_fold9.png", ""]
    with open(os.path.join(OUT_DIR, "delineation_quality.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
