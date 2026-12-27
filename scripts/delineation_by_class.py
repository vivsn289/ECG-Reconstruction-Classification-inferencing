# scripts/delineation_by_class.py
#
# Per-superclass agreement between NeuroKit2 delineation (100 Hz source, the
# mask actually used: delineation.DEFAULT_SOURCE_FS) and PTB-XL+ ECGDeli
# GLOBAL fiducial points, on the 300 "fresh" fold-9 records of
# results_term/segments/reference_check_fresh.json (disjoint from the records
# used to choose rule Q1). Fold 9 only.
#
# Same comparison as scripts/delineation_reference_check.py: points after
# rule V1 (validation), before fallbacks; beats matched by R peak (±50 ms);
# |NK − ECGDeli| in ms. Superclass = PTB-XL ground-truth label set (a
# multi-label record counts in each of its classes).
#
# QRS duration check: per record, median over matched beats (both QRS onset
# and offset present in both delineators) of QRS offset − QRS onset. Among
# records whose ECGDeli QRS duration is > 120 ms (wide QRS: the CD/LBBB/RBBB
# range), how often does the NeuroKit duration differ by more than 20 ms?
# ECGDeli measures wide: its GLOBAL QRS (earliest onset, latest offset over
# all leads) has a median of ~120 ms on these records, so "ECGDeli > 120 ms"
# also catches many normal-width QRS. "Wide" is therefore reported under
# three definitions: ECGDeli global > 120 ms (as asked), GE Marquette 12SL
# QRS_Dur_Global > 120 ms (PTB-XL+ features/12sl_features.csv, an
# independent clinical algorithm), and a complete bundle-branch-block SCP
# code (CLBBB / CRBBB, which require QRS >= 120 ms by definition).
#
# Usage: python -m scripts.delineation_by_class --seed 0

import argparse
import json
import os
import sys

import numpy as np

from configs.config_1d import CLASS_NAMES, DATA_ROOT, SAMPLING_RATE
from scripts.delineation_reference_check import (PLUS_ROOT, POINT_NAMES, POINTS, deli_relpath, download, match,
                                                  nk_points_ms, read_deli)
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.segments.delineation import DEFAULT_SOURCE_FS
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

OUT_DIR = os.path.join("results_term", "segments")
FRESH = os.path.join(OUT_DIR, "reference_check_fresh.json")
WIDE_QRS_MS, QRS_DIFF_MS = 120.0, 20.0
SL12_CSV = os.path.join(PLUS_ROOT, "features", "12sl_features.csv")
SL12_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/features/12sl_features.csv"
BBB_CODES = ("CLBBB", "CRBBB")


def load_12sl_qrs() -> dict:
    import pandas as pd
    import urllib.request
    if not os.path.exists(SL12_CSV):
        os.makedirs(os.path.dirname(SL12_CSV), exist_ok=True)
        urllib.request.urlretrieve(SL12_URL, SL12_CSV + ".part")
        os.replace(SL12_CSV + ".part", SL12_CSV)
    d = pd.read_csv(SL12_CSV, usecols=["ecg_id", "QRS_Dur_Global"])
    return {int(e): float(v) for e, v in zip(d["ecg_id"], d["QRS_Dur_Global"]) if v == v}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="unused (fixed record list); kept for the script convention")
    p.add_argument("--records-from", default=FRESH)
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)
    git = require_clean_tree(args.allow_dirty, "delineation-by-class check")

    ids = json.load(open(args.records_from))["records"]
    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    by_id = {int(r["ecg_id"]): r for r in loader.get_records()}
    recs = [by_id[i] for i in ids]
    scp = {int(e): c for e, c in zip(loader.meta_df["ecg_id"], loader.meta_df["scp_codes"])}
    sl12 = load_12sl_qrs()
    assert all(r["strat_fold"] == 9 for r in recs), "fold 9 only"

    groups = ["all"] + CLASS_NAMES
    errs = {g: {k: [] for k in POINTS} for g in groups}
    found = {g: {k: [0, 0] for k in POINTS} for g in groups}
    qrs_rows = []
    for rec in recs:
        eid = int(rec["ecg_id"])
        ref = read_deli(download(eid, "global"))
        nk = nk_points_ms(rec["record_path"], DEFAULT_SOURCE_FS, 1000)
        pairs = match(nk, ref)
        gs = ["all"] + sorted(rec["labels"], key=CLASS_NAMES.index)
        for i, j in pairs:
            for k in POINTS:
                if np.isnan(ref[k][j]):
                    continue
                for g in gs:
                    found[g][k][1] += 1
                    if not np.isnan(nk[k][i]):
                        found[g][k][0] += 1
                        errs[g][k].append(abs(nk[k][i] - ref[k][j]))
        d_nk, d_ref = [], []
        for i, j in pairs:
            a = nk["qrs_off"][i] - nk["qrs_on"][i]
            b = ref["qrs_off"][j] - ref["qrs_on"][j]
            if not (np.isnan(a) or np.isnan(b)):
                d_nk.append(a)
                d_ref.append(b)
        if d_ref:
            qrs_rows.append({"ecg_id": eid, "labels": sorted(rec["labels"]), "n_beats": len(d_ref),
                             "qrs_nk_ms": float(np.median(d_nk)), "qrs_deli_ms": float(np.median(d_ref)),
                             "qrs_12sl_ms": sl12.get(eid), "bbb": [c for c in BBB_CODES if c in scp[eid]]})

    table = {}
    for g in groups:
        t = {}
        for k in POINTS:
            e = np.array(errs[g][k])
            c = found[g][k]
            t[k] = {"n": int(e.size), "median_ms": float(np.median(e)) if e.size else None,
                    "p90_ms": float(np.percentile(e, 90)) if e.size else None,
                    "within_20ms": float(np.mean(e <= 20)) if e.size else None,
                    "nk_detected_given_ref": c[0] / c[1] if c[1] else None}
        t["n_records"] = sum(1 for r in recs if g == "all" or g in r["labels"])
        table[g] = t

    def qrs_stats(rows, ref="qrs_deli_ms"):
        rows = [r for r in rows if r.get(ref) is not None]
        if not rows:
            return {"n_records": 0}
        diff = np.array([r["qrs_nk_ms"] - r[ref] for r in rows])
        return {"n_records": len(rows), "frac_absdiff_gt_20ms": float(np.mean(np.abs(diff) > QRS_DIFF_MS)),
                "n_absdiff_gt_20ms": int(np.sum(np.abs(diff) > QRS_DIFF_MS)),
                "median_signed_diff_ms": float(np.median(diff)), "median_abs_diff_ms": float(np.median(np.abs(diff))),
                "frac_nk_shorter_by_gt_20ms": float(np.mean(diff < -QRS_DIFF_MS)),
                "frac_nk_longer_by_gt_20ms": float(np.mean(diff > QRS_DIFF_MS))}
    wide = [r for r in qrs_rows if r["qrs_deli_ms"] > WIDE_QRS_MS]
    narrow = [r for r in qrs_rows if r["qrs_deli_ms"] <= WIDE_QRS_MS]
    wide12 = [r for r in qrs_rows if r["qrs_12sl_ms"] is not None and r["qrs_12sl_ms"] > WIDE_QRS_MS]
    bbb = [r for r in qrs_rows if r["bbb"]]
    qrs = {"wide_gt_120ms": qrs_stats(wide), "narrow_le_120ms": qrs_stats(narrow), "all": qrs_stats(qrs_rows),
           "wide12sl_vs_deli": qrs_stats(wide12), "wide12sl_vs_12sl": qrs_stats(wide12, "qrs_12sl_ms"),
           "bbb_vs_deli": qrs_stats(bbb), "bbb_vs_12sl": qrs_stats(bbb, "qrs_12sl_ms"),
           "all_vs_12sl": qrs_stats(qrs_rows, "qrs_12sl_ms"),
           "median_qrs_ms": {"nk": float(np.median([r["qrs_nk_ms"] for r in qrs_rows])),
                             "ecgdeli_global": float(np.median([r["qrs_deli_ms"] for r in qrs_rows])),
                             "12sl": float(np.median([r["qrs_12sl_ms"] for r in qrs_rows if r["qrs_12sl_ms"]]))},
           "rows": qrs_rows}
    for c in CLASS_NAMES:
        qrs[f"wide_{c}"] = qrs_stats([r for r in wide if c in r["labels"]])

    out = {"records_from": args.records_from, "n_records": len(recs), "source_fs": DEFAULT_SOURCE_FS,
           "reference": "PTB-XL+ v1.0.1 ECGDeli global fiducial points", "by_class": table, "qrs_duration": qrs,
           "git": git, "args": vars(args), "command": " ".join(sys.argv), "config_1d": config_snapshot()}
    with open(os.path.join(OUT_DIR, "delineation_by_class.json"), "w") as f:
        json.dump(out, f, indent=2)

    L = ["# Delineation agreement by superclass (NeuroKit2 100 Hz vs PTB-XL+ ECGDeli global)", "",
         f"{len(recs)} fresh fold-9 records ({args.records_from}; disjoint from the records used to fix rule Q1). "
         "Points after validation, before fallbacks; beats matched by R peak (±50 ms). Superclass = ground-truth "
         "labels (multi-label records count in each class). Cells: median / p90 |error| in ms (n matched points). "
         "NK points are on the 100 Hz grid (10 ms quantisation).", "",
         "| group | records | " + " | ".join(POINT_NAMES[k] for k in POINTS) + " |",
         "|---|---|" + "---|" * len(POINTS)]
    for g in groups:
        t = table[g]
        cells = [f"{t[k]['median_ms']:.0f} / {t[k]['p90_ms']:.0f} ({t[k]['n']})" if t[k]["n"] else "–" for k in POINTS]
        L.append(f"| {g} | {t['n_records']} | " + " | ".join(cells) + " |")
    L += ["", "NeuroKit detection rate (point found, given ECGDeli has it on a matched beat):", "",
          "| group | " + " | ".join(POINT_NAMES[k] for k in POINTS) + " |", "|---|" + "---|" * len(POINTS)]
    for g in groups:
        t = table[g]
        L.append(f"| {g} | " + " | ".join(f"{100 * t[k]['nk_detected_given_ref']:.0f}%"
                                          if t[k]["nk_detected_given_ref"] is not None else "–" for k in POINTS) + " |")
    L += ["", "Focus: J point (QRS offset) and T onset, which bound the ST segment, for MI / STTC / CD:", "",
          "| group | J point median / p90 | T onset median / p90 | T onset found |", "|---|---|---|---|"]
    for g in ("all", "MI", "STTC", "CD"):
        t = table[g]
        L.append(f"| {g} | {t['qrs_off']['median_ms']:.0f} / {t['qrs_off']['p90_ms']:.0f} ms | "
                 f"{t['t_on']['median_ms']:.0f} / {t['t_on']['p90_ms']:.0f} ms | "
                 f"{100 * t['t_on']['nk_detected_given_ref']:.0f}% |")
    L += ["", f"## QRS duration: NeuroKit vs ECGDeli (record median over matched beats)", "",
          "| records | n | |diff| > 20 ms | NK shorter by > 20 ms | NK longer by > 20 ms | median signed diff (NK − ECGDeli) | median |diff| |",
          "|---|---|---|---|---|---|---|"]
    for key, name in (("wide_gt_120ms", "ECGDeli QRS > 120 ms (vs ECGDeli)"),
                      ("wide12sl_vs_deli", "12SL QRS > 120 ms (vs ECGDeli)"),
                      ("bbb_vs_deli", "CLBBB/CRBBB code (vs ECGDeli)"),
                      ("narrow_le_120ms", "ECGDeli QRS ≤ 120 ms (vs ECGDeli)"), ("all", "all (vs ECGDeli)"),
                      ("wide12sl_vs_12sl", "12SL QRS > 120 ms (vs 12SL)"), ("bbb_vs_12sl", "CLBBB/CRBBB code (vs 12SL)"),
                      ("all_vs_12sl", "all (vs 12SL)")):
        s = qrs[key]
        if s["n_records"]:
            L.append(f"| {name} | {s['n_records']} | {100 * s['frac_absdiff_gt_20ms']:.0f}% ({s['n_absdiff_gt_20ms']}) | "
                     f"{100 * s['frac_nk_shorter_by_gt_20ms']:.0f}% | {100 * s['frac_nk_longer_by_gt_20ms']:.0f}% | "
                     f"{s['median_signed_diff_ms']:+.0f} ms | {s['median_abs_diff_ms']:.0f} ms |")
    m = qrs["median_qrs_ms"]
    L += ["", f"Median record QRS duration: NeuroKit {m['nk']:.0f} ms, ECGDeli global {m['ecgdeli_global']:.0f} ms, "
          f"12SL {m['12sl']:.0f} ms. ECGDeli global points take the earliest onset and latest offset over all "
          "leads, so its QRS is the widest of the three and its > 120 ms set includes many normal-width QRS.", ""]
    L += ["", "Wide-QRS records (ECGDeli definition) by superclass: " + ", ".join(
        f"{c} {qrs[f'wide_{c}']['n_records']}" + (f" ({100 * qrs[f'wide_{c}']['frac_absdiff_gt_20ms']:.0f}% > 20 ms)"
                                                  if qrs[f'wide_{c}']['n_records'] else "") for c in CLASS_NAMES), "",
          "Rule Q1 caps the QRS at R ± 120 ms, so a NeuroKit QRS can be at most 240 ms long; wide complexes with a "
          "late S wave or terminal R' beyond R + 120 ms are cut short (and fall back to R + 60 ms when no offset "
          "lies in the window).", ""]
    with open(os.path.join(OUT_DIR, "delineation_by_class.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
