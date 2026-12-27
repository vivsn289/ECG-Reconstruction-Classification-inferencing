# scripts/delineation_reference_check.py
#
# Agreement between NeuroKit2 delineation (src_ecg_1d/segments/delineation.py)
# and the ECGDeli fiducial points distributed with PTB-XL+ v1.0.1
# (https://physionet.org/content/ptb-xl-plus/1.0.1/, folder
# fiducial_points/ecgdeli/, WFDB annotation files at 500 Hz, one per lead
# plus "<id>_points_global.atr"). ECGDeli is itself an algorithm, not a
# human annotation, so this is agreement with a published reference
# delineator, not accuracy against ground truth.
#
# For N random fold-9 records (fixed seed), both NeuroKit variants are run:
#   source_fs=100: delineate the 100 Hz signal the classifier sees
#   source_fs=500: delineate the 500 Hz signal, indices mapped to 100 Hz
# Points are compared AFTER rule V1 (validation) and BEFORE fallbacks, so a
# fallback guess is never scored as a detection. Beats are matched by R peak
# (nearest ECGDeli R peak within 50 ms). Errors are |NK - ECGDeli| in ms.
#
# Decision rule (fixed before running): use the source rate with the lower
# mean of the five per-point median errors against the GLOBAL ECGDeli points
# (the mask is applied to all leads, and the global points fuse all leads);
# if the two are within 2 ms, keep 100 Hz (same signal as the model input,
# 5x less data to read).
#
# Usage: python -m scripts.delineation_reference_check --seed 0 --n-records 300

import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from configs.config_1d import DATA_ROOT, SAMPLING_RATE
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.segments.delineation import FIDUCIALS, LEAD_II, MASK_FS, _validate, fiducials_100, hr_path
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

PLUS_ROOT = os.path.join("data", "raw", "ptb-xl-plus")
PLUS_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/"
OUT_DIR = os.path.join("results_term", "segments")
POINTS = ("p_on", "qrs_on", "qrs_off", "t_on", "t_off")
POINT_NAMES = {"p_on": "P onset", "qrs_on": "QRS onset", "qrs_off": "QRS offset (J)",
               "t_on": "T onset", "t_off": "T offset"}
_DELI = {"p-wave onset": "p_on", "p-wave offset": "p_off", "QRS onset": "qrs_on", "R peak": "r",
         "QRS offset": "qrs_off", "t-wave onset": "t_on", "t-wave peak": "t_peak", "t-wave offset": "t_off"}
MATCH_MS = 50


def deli_relpath(ecg_id: int, which: str) -> str:
    return f"fiducial_points/ecgdeli/{(ecg_id // 1000) * 1000:05d}/{ecg_id:05d}_points_{which}.atr"


def download(ecg_id: int, which: str) -> str:
    rel = deli_relpath(ecg_id, which)
    path = os.path.join(PLUS_ROOT, rel)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(PLUS_URL + rel, timeout=60) as r:   # follows the S3 redirect
            data = r.read()
        if not data:
            raise RuntimeError(f"empty download {rel}")
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    return path


def read_deli(path: str) -> dict:
    """ECGDeli beats as {point: (n,) ms}; one beat per 'R peak', other points
    attached to the beat whose QRS onset..next QRS onset window holds them."""
    import wfdb
    a = wfdb.rdann(path[:-4], "atr")
    fs = a.fs or 500
    ms = np.asarray(a.sample, dtype=float) * 1000.0 / fs
    beats, cur = [], {}
    for t, note in zip(ms, a.aux_note):
        key = _DELI.get(note.strip())
        if key is None:
            continue
        # a new beat starts at a P onset, at a QRS onset after this beat's QRS,
        # or whenever a point repeats
        if key in cur or (key == "p_on" and cur) or (key == "qrs_on" and "r" in cur):
            beats.append(cur)
            cur = {}
        cur[key] = t
    beats.append(cur)
    beats = [b for b in beats if "r" in b]
    return {k: np.array([b.get(k, np.nan) for b in beats]) for k in FIDUCIALS}


def nk_points_ms(ecg_id_path: str, source_fs: int, T: int) -> dict:
    import wfdb
    src = ecg_id_path if source_fs == 100 else hr_path(ecg_id_path)
    sig, _ = wfdb.rdsamp(src, channels=[LEAD_II])
    try:
        fid = fiducials_100(sig[:, 0], source_fs)
    except Exception:          # NeuroKit failure = no points (the record is "failed" in delineate())
        return {k: np.zeros(0) for k in FIDUCIALS}
    n = len(fid["r"])
    if n == 0:
        return {k: np.zeros(0) for k in FIDUCIALS}
    raw = np.stack([fid[k] for k in FIDUCIALS], 1)
    val = np.stack([_validate(b, T) for b in raw]) if n else raw
    return {k: val[:, j] * 1000.0 / MASK_FS for j, k in enumerate(FIDUCIALS)}


def match(nk: dict, ref: dict) -> list:
    pairs = []
    if len(nk["r"]) == 0 or len(ref["r"]) == 0:
        return pairs
    for i, r in enumerate(nk["r"]):
        if np.isnan(r):
            continue
        j = int(np.nanargmin(np.abs(ref["r"] - r)))
        if abs(ref["r"][j] - r) <= MATCH_MS:
            pairs.append((i, j))
    return pairs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-records", type=int, default=300)
    p.add_argument("--exclude-from", default=None,
                   help="reference_check JSON whose records are excluded (fresh, disjoint sample)")
    p.add_argument("--tag", default="", help="suffix for the output files")
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)
    git = require_clean_tree(args.allow_dirty, "delineation reference check")

    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    fold9 = [r for r in loader.get_records() if r["strat_fold"] == 9]
    if args.exclude_from:
        excl = set(json.load(open(args.exclude_from))["records"])
        fold9 = [r for r in fold9 if int(r["ecg_id"]) not in excl]
    rng = np.random.default_rng(args.seed)
    chosen = [fold9[i] for i in sorted(rng.choice(len(fold9), args.n_records, replace=False))]

    jobs = [(int(r["ecg_id"]), w) for r in chosen for w in ("global", "lead_II")]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: download(*j), jobs))
    print(f"ECGDeli files present for {len(chosen)} records")

    errors = {(fs, ref): {k: [] for k in POINTS} for fs in (100, 500) for ref in ("global", "lead_II")}
    counts = {(fs, ref): {k: [0, 0] for k in POINTS} for fs in (100, 500) for ref in ("global", "lead_II")}
    beats = {(fs, ref): [0, 0] for fs in (100, 500) for ref in ("global", "lead_II")}
    for rec in chosen:
        eid = int(rec["ecg_id"])
        refs = {w: read_deli(os.path.join(PLUS_ROOT, deli_relpath(eid, w))) for w in ("global", "lead_II")}
        for fs in (100, 500):
            nk = nk_points_ms(rec["record_path"], fs, 1000)
            for w, ref in refs.items():
                pairs = match(nk, ref)
                beats[(fs, w)][0] += len(pairs)
                beats[(fs, w)][1] += int(np.sum(~np.isnan(ref["r"])))
                for i, j in pairs:
                    for k in POINTS:
                        if np.isnan(ref[k][j]):
                            continue
                        counts[(fs, w)][k][1] += 1                 # reference has the point
                        if not np.isnan(nk[k][i]):
                            counts[(fs, w)][k][0] += 1             # NK also has it
                            errors[(fs, w)][k].append(abs(nk[k][i] - ref[k][j]))

    table = {}
    for (fs, w), errs in errors.items():
        t = {}
        for k in POINTS:
            e = np.array(errs[k])
            c = counts[(fs, w)][k]
            t[k] = {"n": int(e.size), "median_ms": float(np.median(e)) if e.size else None,
                    "p90_ms": float(np.percentile(e, 90)) if e.size else None,
                    "within_20ms": float(np.mean(e <= 20)) if e.size else None,
                    "nk_detected_given_ref": c[0] / c[1] if c[1] else None}
        t["mean_of_medians_ms"] = float(np.mean([t[k]["median_ms"] for k in POINTS]))
        t["beats_matched"], t["ref_beats"] = beats[(fs, w)]
        table[f"{fs}hz_vs_{w}"] = t

    m100, m500 = table["100hz_vs_global"]["mean_of_medians_ms"], table["500hz_vs_global"]["mean_of_medians_ms"]
    chosen_fs = 500 if m500 < m100 - 2.0 else 100
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"chosen_source_fs": chosen_fs, "rule": "lower mean of per-point median errors vs global ECGDeli; "
           "keep 100 Hz unless 500 Hz is > 2 ms better", "table": table,
           "records": [int(r["ecg_id"]) for r in chosen], "reference": "PTB-XL+ v1.0.1 ECGDeli fiducial points, "
           "https://physionet.org/content/ptb-xl-plus/1.0.1/", "git": git, "args": vars(args),
           "command": " ".join(sys.argv), "config_1d": config_snapshot()}
    with open(os.path.join(OUT_DIR, f"reference_check{args.tag}.json"), "w") as f:
        json.dump(out, f, indent=2)

    L = ["# NeuroKit2 (dwt, lead II) vs PTB-XL+ ECGDeli fiducial points", "",
         f"{args.n_records} random fold-9 records (seed {args.seed}"
         + (f", excluding the records of {args.exclude_from}" if args.exclude_from else "") + "). "
         f"QRS onset/offset by rule Q1 (delineation.py). Beats matched by R peak (±{MATCH_MS} ms). "
         "Points after validation, before fallbacks. |error| in ms; NK points are on the 100 Hz grid "
         "(10 ms quantisation, ±5 ms rounding).", ""]
    for key, t in table.items():
        L += [f"## NeuroKit {key.replace('_vs_', ' Hz source vs ECGDeli ').replace('hz', '')}", "",
              f"Matched beats: {t['beats_matched']} of {t['ref_beats']} ECGDeli beats.", "",
              "| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |", "|---|---|---|---|---|---|"]
        for k in POINTS:
            s = t[k]
            L.append(f"| {POINT_NAMES[k]} | {s['n']} | {s['median_ms']:.0f} | {s['p90_ms']:.0f} | "
                     f"{100 * s['within_20ms']:.0f}% | {100 * s['nk_detected_given_ref']:.0f}% |")
        L += ["", f"Mean of medians: {t['mean_of_medians_ms']:.1f} ms", ""]
    L += [f"**Chosen source rate: {chosen_fs} Hz** ({out['rule']}; 100 Hz {m100:.1f} ms, 500 Hz {m500:.1f} ms)", ""]
    with open(os.path.join(OUT_DIR, f"reference_check{args.tag}.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
