# scripts/validate_features.py
#
# Validate the measured waveform features (src_ecg_1d/segments/features.py)
# against the PTB-XL+ reference measurements of two commercial algorithms:
#   GE 12SL  (data/raw/ptb-xl-plus/features/12sl_features.csv)
#   Uni-G    (data/raw/ptb-xl-plus/features/unig_features.csv)
# on N fold-9 records (default 300, numpy default_rng(seed) sample of the
# fold-9 records present in both reference files). FOLD 9 ONLY.
#
# Per feature: coverage (measured / records or leads), median |ours − ref|,
# Pearson r, and for every threshold decision used in the prompt: %
# agreement, Cohen's kappa, prevalence in the reference, and positive
# agreement (of reference-positive, % we also call positive). The two
# references are compared with each other as a ceiling.
#
# Reference definitions (PTB-XL+ feature_description.csv):
#   R      12SL Max_R_Amp (µV, max of R, R');      Uni-G max(R, R', R'')
#   S      12SL Max_S_Amp (µV, max of Q, S, S');   Uni-G max(|Q|, |S|, |S'|, |S''|)
#          i.e. the deepest negative QRS deflection, as used by Sokolow-Lyon / Cornell
#   ST     ST_Amp = J point (both); Uni-G ST_Amp80ms = J + 80 ms. Reference
#          J + 60 ms = linear interpolation (Uni-G only).
#   T      T+ / T− amplitudes (12SL from T_Amp, Tp_Amp; Uni-G T+_Amp, T−_Amp),
#          categorised with the same ±0.10 mV rule as ours.
#   QRS    QRS_Dur_Global.
#
#   python -m scripts.validate_features --seed 0 --tag before
#   python -m scripts.validate_features --seed 0 --tag after
# Output: results_term/features/<tag>/{metrics.json, per_record.csv, run_config.json}
# (scripts.features_validation_report then writes results_term/features/validation.md)

import argparse
import inspect
import json
import os
import sys

import numpy as np
import pandas as pd

from configs.config_1d import DATA_ROOT, LEAD_NAMES
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.segments import features as F
from src_ecg_1d.segments.delineation import hr_path, record_delineation
from src_ecg_1d.utils.run_logging import require_clean_tree, save_run_config

PLUS = os.path.join("data", "raw", "ptb-xl-plus", "features")


def _mv12(v):
    return None if v is None or v != v else float(v)


def load_refs(ids):
    s = pd.read_csv(os.path.join(PLUS, "12sl_features.csv")).set_index("ecg_id")
    u = pd.read_csv(os.path.join(PLUS, "unig_features.csv")).set_index("ecg_id")
    s, u = s.loc[s.index.intersection(ids)], u.loc[u.index.intersection(ids)]
    out = {}
    for eid in ids:
        if eid not in s.index or eid not in u.index:
            continue
        a, b = s.loc[eid], u.loc[eid]
        r = {"12sl": {"qrs": _mv12(a["QRS_Dur_Global"])}, "unig": {"qrs": _mv12(b["QRS_Dur_Global"])}}
        for L in LEAD_NAMES:
            ta, tp = a[f"T_Amp_{L}"], a[f"Tp_Amp_{L}"]
            r["12sl"][L] = {
                "r": _mv12(a[f"Max_R_Amp_{L}"] / 1000.0), "s": _mv12(a[f"Max_S_Amp_{L}"] / 1000.0),
                "st_j": _mv12(a[f"ST_Amp_{L}"]), "st_j60": None,
                "t_pos": _mv12(ta if ta > 0 else tp), "t_neg": _mv12(ta if ta < 0 else tp)}
            stj, st80 = b[f"ST_Amp_{L}"], b[f"ST_Amp80ms_{L}"]
            r["unig"][L] = {
                "r": _mv12(_nanmax([b.get(f"{w}_Amp_{L}") for w in ("R", "Rp", "Rpp")])),
                "s": _mv12(_nanmax([-b.get(f"{w}_Amp_{L}", np.nan) for w in ("Q", "S", "Sp", "Spp")])),
                "st_j": _mv12(stj), "st_j60": _mv12(stj + 0.75 * (st80 - stj)),
                "t_pos": _mv12(b[f"T+_Amp_{L}"]), "t_neg": _mv12(b[f"T-_Amp_{L}"])}
        out[eid] = r
    return out


def _nanmax(vals):
    v = [float(x) for x in vals if x is not None and x == x]
    return max(v) if v else None


def t_cat(pos, neg):
    if pos is None or neg is None:
        return None
    return F._t_category(max(pos, 0.0), min(neg, 0.0))


def voltage(leads, sex):
    def g(L, k):
        return leads[L][k]
    sok = cor = None
    if None not in (g("V1", "s"), g("V5", "r"), g("V6", "r")):
        sok = g("V1", "s") + max(g("V5", "r"), g("V6", "r"))
    if None not in (g("aVL", "r"), g("V3", "s")):
        cor = g("aVL", "r") + g("V3", "s")
    return sok, cor


def ours(rec, loader, loader_hr):
    x = loader.load_ecg(rec["record_path"])
    d = record_delineation(rec)
    kw = {}
    if "x_hr" in inspect.signature(F.measure_features).parameters:
        kw["x_hr"] = loader_hr.load_ecg(hr_path(rec["record_path"]))
    f = F.measure_features(x, d, rec.get("sex"), rec.get("age"), **kw)
    if f is None:
        return None
    o = {"qrs": f.qrs_duration_ms, "qrs_unc": f.qrs_uncertain, "sok": f.sokolow_lyon_mv, "cor": f.cornell_mv,
         "volt_unc": f.voltage_uncertain, "quality": f.delineation_quality}
    for lf in f.leads:
        o[lf.lead] = {"r": lf.r_amp_mv, "s": lf.s_amp_mv, "st_j60": lf.st_j60_mv,
                      "st_j": getattr(lf, "st_j_mv", None), "t": lf.t_polarity,
                      "amp_unc": lf.amp_uncertain, "st_unc": lf.st_uncertain, "t_unc": lf.t_uncertain}
    return o


def agree(a, b):
    """% agreement, kappa, reference prevalence, positive agreement (b = reference)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = len(a)
    if n == 0:
        return {"n": 0}
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {"n": n, "agreement": po, "kappa": kappa, "ref_prevalence": float(b.mean()),
            "ours_prevalence": float(a.mean()),
            "positive_agreement": float(a[b].mean()) if b.any() else float("nan"),
            "n_ref_positive": int(b.sum())}


def cont(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return {"n": len(a)}
    return {"n": len(a), "median_abs_diff": float(np.median(np.abs(a - b))),
            "median_diff_ours_minus_ref": float(np.median(a - b)), "pearson_r": float(np.corrcoef(a, b)[0, 1])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--fold", type=int, default=9)
    ap.add_argument("--tag", required=True, help="results_term/features/<tag>/")
    ap.add_argument("--exclude-from", default=None,
                    help="run_config.json of another validation run: exclude its records (tune set)")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    if args.fold != 9:
        sys.exit("feature validation is development work: fold 9 only")
    git = require_clean_tree(args.allow_dirty, "validate_features")
    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=100)
    loader_hr = PTBXLECGLoader(DATA_ROOT, sampling_rate=500)
    recs = [r for r in loader.get_records() if r["strat_fold"] == 9]
    refs_all = load_refs([int(r["ecg_id"]) for r in recs])
    recs = [r for r in recs if int(r["ecg_id"]) in refs_all]
    if args.exclude_from:
        excl = set(json.load(open(args.exclude_from))["ecg_ids"])
        recs = [r for r in recs if int(r["ecg_id"]) not in excl]
    rng = np.random.default_rng(args.seed)
    sample = [recs[i] for i in sorted(rng.choice(len(recs), size=args.n, replace=False))]

    rows = []                         # one row per (record, lead), plus record-level fields
    n_failed = 0
    for rec in sample:
        eid = int(rec["ecg_id"])
        o = ours(rec, loader, loader_hr)
        if o is None:
            n_failed += 1
        R = refs_all[eid]
        sex, age = rec.get("sex"), rec.get("age")
        vs = {k: voltage(R[k], sex) for k in ("12sl", "unig")}
        for L in LEAD_NAMES:
            row = {"ecg_id": eid, "lead": L, "sex": sex, "age": age,
                   "quality": None if o is None else o["quality"],
                   "st_thr": F.st_elevation_threshold(L, sex, age)}
            for k in ("12sl", "unig"):
                rl = R[k][L]
                row.update({f"{k}_r": rl["r"], f"{k}_s": rl["s"], f"{k}_st_j": rl["st_j"],
                            f"{k}_st_j60": rl["st_j60"], f"{k}_t": t_cat(rl["t_pos"], rl["t_neg"]),
                            f"{k}_qrs": R[k]["qrs"], f"{k}_sok": vs[k][0], f"{k}_cor": vs[k][1]})
            if o is not None:
                ol = o[L]
                row.update({"ours_r": ol["r"], "ours_s": ol["s"], "ours_st_j60": ol["st_j60"],
                            "ours_st_j": ol["st_j"], "ours_t": ol["t"], "amp_unc": ol["amp_unc"],
                            "st_unc": ol["st_unc"], "t_unc": ol["t_unc"], "ours_qrs": o["qrs"],
                            "qrs_unc": o["qrs_unc"], "ours_sok": o["sok"], "ours_cor": o["cor"],
                            "volt_unc": o["volt_unc"]})
            rows.append(row)
    df = pd.DataFrame(rows)
    out = os.path.join("results_term", "features", args.tag)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "per_record.csv"), index=False)
    metrics = compute_metrics(df)
    metrics["n_records"] = len(sample)
    metrics["n_delineation_failed"] = n_failed
    metrics["features_module_doc_first_line"] = (F.__doc__ or "").splitlines()[0]
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2, default=float)
    save_run_config(out, vars(args), {"git_at_start": git, "ecg_ids": [int(r["ecg_id"]) for r in sample]})
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_lead"}, indent=1, default=float)[:6000])


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def compute_metrics(df: pd.DataFrame, certain_only: bool = False) -> dict:
    m = {"continuous": {}, "decisions": {}}
    rec = df.drop_duplicates("ecg_id")
    has = df["ours_r"].notna() if "ours_r" in df else pd.Series(False, index=df.index)

    def both(frame, a, b):
        x, y = _num(frame[a]), _num(frame[b])
        k = x.notna() & y.notna()
        return x[k], y[k], frame[k]

    for ref in ("12sl", "unig"):
        # QRS duration (record level)
        x, y, fr = both(rec, "ours_qrs", f"{ref}_qrs")
        m["continuous"][f"qrs_ms_vs_{ref}"] = {**cont(x, y), "coverage": float(rec["ours_qrs"].notna().mean())}
        for thr in (120, 110):
            m["decisions"][f"qrs>={thr}_vs_{ref}"] = agree(x >= thr, y >= thr)
        # amplitudes (lead level)
        for k in ("r", "s"):
            x, y, fr = both(df, f"ours_{k}", f"{ref}_{k}")
            m["continuous"][f"{k}_amp_mv_vs_{ref}"] = {**cont(x, y), "coverage": float(df[f"ours_{k}"].notna().mean())}
        # voltage criteria (record level)
        x, y, fr = both(rec, "ours_sok", f"{ref}_sok")
        m["continuous"][f"sokolow_mv_vs_{ref}"] = {**cont(x, y), "coverage": float(rec["ours_sok"].notna().mean())}
        m["decisions"][f"sokolow>=3.5_vs_{ref}"] = agree(x >= F.SOKOLOW_MV, y >= F.SOKOLOW_MV)
        x, y, fr = both(rec, "ours_cor", f"{ref}_cor")
        thr = fr["sex"].map(F.CORNELL_MV).astype(float)
        k = thr.notna()
        m["continuous"][f"cornell_mv_vs_{ref}"] = {**cont(x, y), "coverage": float(rec["ours_cor"].notna().mean())}
        m["decisions"][f"cornell_met_vs_{ref}"] = agree((x > thr)[k], (y > thr)[k])
        # ST
        for ours_col, ref_col in (("ours_st_j60", f"{ref}_st_j"), ("ours_st_j60", f"{ref}_st_j60"),
                                  ("ours_st_j", f"{ref}_st_j")):
            if ours_col not in df or df[ours_col].isna().all() or df[ref_col].isna().all():
                continue
            x, y, fr = both(df, ours_col, ref_col)
            name = f"{ours_col[5:]}_vs_{ref}_{ref_col.split('_', 1)[1]}"
            m["continuous"][f"st_mv:{name}"] = {**cont(x, y), "coverage": float(df[ours_col].notna().mean())}
            m["decisions"][f"st_elevation:{name}"] = agree(x >= fr["st_thr"], y >= fr["st_thr"])
            m["decisions"][f"st_depression:{name}"] = agree(x <= F.ST_DEPR_MV, y <= F.ST_DEPR_MV)
        # T
        k = df["ours_t"].notna() & df[f"{ref}_t"].notna() if "ours_t" in df else pd.Series(False, index=df.index)
        if k.any():
            a, b = df.loc[k, "ours_t"], df.loc[k, f"{ref}_t"]
            m["decisions"][f"t_inverted_vs_{ref}"] = agree(a == "inverted", b == "inverted")
            m["decisions"][f"t_inverted_excl_aVR_vs_{ref}"] = agree(
                (a == "inverted")[df.loc[k, "lead"] != "aVR"], (b == "inverted")[df.loc[k, "lead"] != "aVR"])
            m["decisions"][f"t_flat_vs_{ref}"] = agree(a == "flat", b == "flat")
            m["decisions"][f"t_category_4class_vs_{ref}"] = {"n": int(k.sum()), "agreement": float((a == b).mean())}
            m["continuous"][f"t_coverage_{ref}"] = {"coverage": float(df["ours_t"].notna().mean())}
    # ceiling: 12SL vs Uni-G
    x, y, _ = both(rec, "12sl_qrs", "unig_qrs")
    m["decisions"]["CEILING qrs>=120 12sl_vs_unig"] = agree(x >= 120, y >= 120)
    m["continuous"]["CEILING qrs_ms 12sl_vs_unig"] = cont(x, y)
    for k in ("r", "s"):
        x, y, _ = both(df, f"12sl_{k}", f"unig_{k}")
        m["continuous"][f"CEILING {k}_amp 12sl_vs_unig"] = cont(x, y)
    x, y, _ = both(rec, "12sl_sok", "unig_sok")
    m["decisions"]["CEILING sokolow 12sl_vs_unig"] = agree(x >= 3.5, y >= 3.5)
    x, y, fr = both(df, "12sl_st_j", "unig_st_j")
    m["continuous"]["CEILING st_j 12sl_vs_unig"] = cont(x, y)
    m["decisions"]["CEILING st_elevation_j 12sl_vs_unig"] = agree(x >= fr["st_thr"], y >= fr["st_thr"])
    m["decisions"]["CEILING st_depression_j 12sl_vs_unig"] = agree(x <= -0.05, y <= -0.05)
    k = df["12sl_t"].notna() & df["unig_t"].notna()
    m["decisions"]["CEILING t_inverted 12sl_vs_unig"] = agree(df.loc[k, "12sl_t"] == "inverted",
                                                             df.loc[k, "unig_t"] == "inverted")
    return m


if __name__ == "__main__":
    main()
