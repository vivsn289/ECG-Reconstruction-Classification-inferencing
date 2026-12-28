# scripts/features_validation_report.py
#
# Write results_term/features/validation.md from the validate_features runs
# results_term/features/{before,after,tune_v2}/ (fold 9). No computation on
# signals here: it recomputes the agreement tables from per_record.csv.
#
#   python -m scripts.features_validation_report

import json
import os

import numpy as np
import pandas as pd

from scripts.validate_features import agree, compute_metrics
from src_ecg_1d.segments import features as F

ROOT = os.path.join("results_term", "features")


def t_decisions(df):
    out = {}
    for ref in ("12sl", "unig"):
        k = df["ours_t"].notna() & df[f"{ref}_t"].notna()
        for c in ("upright", "inverted", "biphasic", "flat"):
            out[f"t_{c}_vs_{ref}"] = agree(df.loc[k, "ours_t"] == c, df.loc[k, f"{ref}_t"] == c)
    k = df["12sl_t"].notna() & df["unig_t"].notna()
    for c in ("upright", "inverted", "biphasic", "flat"):
        out[f"CEILING t_{c} 12sl_vs_unig"] = agree(df.loc[k, "12sl_t"] == c, df.loc[k, "unig_t"] == c)
    return out


def load(tag):
    df = pd.read_csv(os.path.join(ROOT, tag, "per_record.csv"))
    m = compute_metrics(df)
    m["decisions"].update(t_decisions(df))
    cfg = json.load(open(os.path.join(ROOT, tag, "run_config.json")))
    return df, m, cfg


def pct(x):
    return "–" if x is None or x != x else f"{100 * x:.1f}%"


def f3(x):
    return "–" if x is None or x != x else f"{x:.3f}"


CONT = [("QRS duration (ms)", "qrs_ms_vs_{}"), ("R amplitude (mV, per lead)", "r_amp_mv_vs_{}"),
        ("S amplitude = deepest negative deflection (mV, per lead)", "s_amp_mv_vs_{}"),
        ("Sokolow-Lyon S(V1)+max R(V5,V6) (mV)", "sokolow_mv_vs_{}"), ("Cornell R(aVL)+S(V3) (mV)", "cornell_mv_vs_{}"),
        ("ST at J+60 vs reference J point (mV)", "st_mv:st_j60_vs_{}_st_j"),
        ("ST at J+60 vs reference J+60 (mV; Uni-G interpolated)", "st_mv:st_j60_vs_{}_st_j60")]
DEC = [("QRS >= 120 ms (prolonged)", "qrs>=120_vs_{}", "qrs_duration"),
       ("QRS >= 110 ms (borderline or prolonged)", "qrs>=110_vs_{}", "qrs_duration"),
       ("Sokolow-Lyon >= 3.5 mV", "sokolow>=3.5_vs_{}", "voltage"),
       ("Cornell > 2.8 (men) / 2.0 (women) mV", "cornell_met_vs_{}", "voltage"),
       ("ST elevation, J+60 vs reference J+60 (Uni-G)", "st_elevation:st_j60_vs_{}_st_j60", "st"),
       ("ST depression <= -0.05 mV, J+60 vs reference J+60 (Uni-G)", "st_depression:st_j60_vs_{}_st_j60", "st"),
       ("ST elevation, J+60 vs reference J point (information)", "st_elevation:st_j60_vs_{}_st_j", None),
       ("ST depression, J+60 vs reference J point (information)", "st_depression:st_j60_vs_{}_st_j", None),
       ("T upright", "t_upright_vs_{}", "t_polarity"), ("T inverted", "t_inverted_vs_{}", "t_polarity"),
       ("T inverted, excluding aVR", "t_inverted_excl_aVR_vs_{}", "t_polarity"),
       ("T flat", "t_flat_vs_{}", "t_flat"), ("T biphasic", "t_biphasic_vs_{}", "t_biphasic")]


def cont_table(m_before, m_after):
    L = ["| feature | ref | n | coverage before → after | median abs diff before → after | "
         "median (ours − ref) after | Pearson r before → after |", "|---|---|---|---|---|---|---|"]
    for name, key in CONT:
        for ref in ("12sl", "unig"):
            b, a = m_before["continuous"].get(key.format(ref)), m_after["continuous"].get(key.format(ref))
            if not a or "median_abs_diff" not in a:
                continue
            b = b or {}
            L.append(f"| {name} | {ref.upper()} | {a['n']} | {pct(b.get('coverage'))} → {pct(a.get('coverage'))} | "
                     f"{f3(b.get('median_abs_diff'))} → {f3(a['median_abs_diff'])} | "
                     f"{a['median_diff_ours_minus_ref']:+.3f} | {f3(b.get('pearson_r'))} → {f3(a['pearson_r'])} |")
    return L


def dec_table(m_before, m_after):
    L = ["| decision | ref | n | ref prevalence | % agreement before → after | kappa after | "
         "positive agreement after (n ref-positive) | < 90%? |", "|---|---|---|---|---|---|---|---|"]
    for name, key, cat in DEC:
        for ref in ("12sl", "unig"):
            b, a = m_before["decisions"].get(key.format(ref)), m_after["decisions"].get(key.format(ref))
            if not a or not a.get("n"):
                continue
            b = b or {}
            flag = ("**yes**" if cat else "(info only)") if a["agreement"] < 0.90 else ""
            L.append(f"| {name} | {ref.upper()} | {a['n']} | {pct(a['ref_prevalence'])} | "
                     f"{pct(b.get('agreement'))} → {pct(a['agreement'])} | {f3(a['kappa'])} | "
                     f"{pct(a['positive_agreement'])} ({a['n_ref_positive']}) | {flag} |")
    return L


def ceiling_table(m):
    L = ["| quantity | n | % agreement | kappa | median abs diff | r |", "|---|---|---|---|---|---|"]
    for k, v in sorted({**m["continuous"], **m["decisions"]}.items()):
        if not k.startswith("CEILING"):
            continue
        L.append(f"| {k[8:]} | {v.get('n')} | {pct(v.get('agreement'))} | {f3(v.get('kappa'))} | "
                 f"{f3(v.get('median_abs_diff'))} | {f3(v.get('pearson_r'))} |")
    return L


def main():
    _, mb, cb = load("before")
    dfa, ma, ca = load("after")
    _, mt, ct = load("tune_v2")
    L = ["# Measured-feature validation against PTB-XL+ (fold 9)", "",
         f"Records: {len(cb['ecg_ids'])} fold-9 records (numpy `default_rng(0)` sample of the fold-9 records present in "
         "both reference files; list in `after/run_config.json`). Fold 9 only.",
         f"- **before** = features v1, commit `{cb['git']['commit'][:7]}` (`before/`).",
         f"- **after** = features v{F.FEATURES_VERSION}, commit `{ca['git']['commit'][:7]}` (`after/`).",
         f"- **tune** = the 200 fold-9 records the new QRS-duration parameters were chosen on, disjoint from the "
         f"300 (`tune_v2/`, seed 1, commit `{ct['git']['commit'][:7]}`).", "",
         "References (PTB-XL+ v1.0.1, `feature_description.csv`): GE **12SL** and the University of Glasgow "
         "program **Uni-G**, both measuring median beats at 500 Hz. R = max(R, R'); S = deepest of Q, S, S' "
         "(12SL `Max_S_Amp`), the convention of the Sokolow-Lyon and Cornell criteria. ST_Amp = J point (both); "
         "Uni-G also gives J+80 ms, so its J+60 is interpolated linearly. T categories use our ±0.10 mV rule on the "
         "references' T+/T− amplitudes. Ours: per-beat medians from the lead-II delineation (see "
         "`src_ecg_1d/segments/features.py`).", "",
         "Agreement is reported with Cohen's kappa and positive agreement (of reference-positive leads/records, "
         "the share we also call positive) because most decisions are rare: a method that never calls ST elevation "
         "would still agree ~92%.", "",
         "## Bugs found and fixed", "",
         "1. **QS complex read as S = 0 (record 2727).** S was the minimum *after* the R maximum. In a QS complex "
         "the 'R maximum' is a small notch at the end of the complex, so nothing came after it and S = 0. 2727 V1: "
         "ours S = 0.00 mV, 12SL/Uni-G QS 0.605/0.599 mV; Sokolow-Lyon 3.31 mV 'not met' vs 4.18/4.14 mV met. "
         "Fix: S = deepest negative QRS deflection (Q, S or QS), as 12SL `Max_S_Amp` and the voltage criteria. "
         "It was a definition bug (the deflection was ignored), not a missing value stored as 0.",
         "2. **Missing waves could be 0.** A wave cut off at the QRS window edge was measured at the edge (or 0). "
         "Now a per-beat extremum on the window edge with the signal still moving beyond it is not measurable; the "
         "lead value is None if that happens in more than half of the beats (or < 2 beats), and Sokolow-Lyon / "
         "Cornell are None if a component is None. 0 now only means 'no deflection of that polarity'.",
         "3. **QRS duration was close to noise.** The lead-II NeuroKit QRS boundaries gave r = 0.25 with 12SL, "
         "median +12 ms, and 35% of records ≥ 120 ms against 8%. (The old docstring claimed the opposite bias, "
         "an underestimate of wide QRS.) The delineation itself is NOT changed (it defines the frozen ΔIG cells); "
         "QRS duration is now measured separately from all 12 leads at 500 Hz (spatial velocity, onset/offset at "
         "10% of its peak, 20 ms smoothing, 20 ms quiet gap), with parameters chosen on the tune set.",
         "4. **Amplitudes at 100 Hz lose peak height** (R V5 of 2727: 3.31 vs 3.58 mV). All amplitudes, ST and T "
         "are now measured on the 500 Hz record.",
         "5. **Formulas checked:** Sokolow-Lyon = S(V1) + max(R(V5), R(V6)) ≥ 3.5 mV and Cornell = R(aVL) + S(V3) "
         "> 2.8 mV (men) / 2.0 mV (women) were already correct; their inputs were wrong (bug 1).", ""]
    L += ["## Continuous agreement", ""] + cont_table(mb, ma)
    L += ["", "## Threshold decisions", "",
          "Rule, fixed before the 'after' run: a decision whose % agreement with either reference is below 90% is "
          "marked unreliable, comparing like with like (ST at J+60 against Uni-G's J+60; the J-point rows are for "
          "information).", ""] + dec_table(mb, ma)
    L += ["", "## Ceiling: 12SL vs Uni-G (same 300 records)", ""] + ceiling_table(ma)
    qt = mt["decisions"]
    L += ["", "## Tune set (200 disjoint fold-9 records; QRS parameters chosen here)", "",
          f"QRS ≥ 120 ms: agreement {pct(qt['qrs>=120_vs_12sl']['agreement'])} (12SL) / "
          f"{pct(qt['qrs>=120_vs_unig']['agreement'])} (Uni-G), kappa {f3(qt['qrs>=120_vs_12sl']['kappa'])} / "
          f"{f3(qt['qrs>=120_vs_unig']['kappa'])}; Pearson r {f3(mt['continuous']['qrs_ms_vs_12sl']['pearson_r'])} / "
          f"{f3(mt['continuous']['qrs_ms_vs_unig']['pearson_r'])}. On the 300 validation records r drops to "
          f"{f3(ma['continuous']['qrs_ms_vs_12sl']['pearson_r'])} and sensitivity to "
          f"{pct(ma['decisions']['qrs>=120_vs_12sl']['positive_agreement'])}: some optimism from tuning.", ""]
    L += ["## Decisions", "",
          f"`features.UNRELIABLE = {sorted(F.UNRELIABLE)}`: these are always shown as UNCERTAIN in the prompt, and a "
          "claim resting on them gets a verifier WARN.",
          "- **QRS duration** (both statuses): ≥ 110 ms agrees 88.7% with Uni-G (< 90%); ≥ 120 ms passes on % "
          "agreement (92.8% / 91.4%) but finds only 57–65% of the reference-prolonged QRS (kappa 0.46–0.55).",
          "- **Flat T**: 89.3% with 12SL (< 90%).",
          "- **Biphasic T**: beyond the rule. 98% agreement only because it is rare; kappa 0.18 / 0.40 and the two "
          "references agree with each other at kappa 0.30, so the category is not reproducible.",
          "- Passing: R/S amplitudes (r = 0.99), Sokolow-Lyon (99.3–99.7%), Cornell (100%), ST elevation / depression "
          "at J+60 (95.9% / 96.0% vs Uni-G J+60), T upright (91.8% / 93.8%) and T inverted (94.9% / 96.7%).",
          "- Not measured at all (so never in the prompt): Q waves as such, axis, intervals other than QRS, rhythm.",
          "",
          "The 'after' run measured values before `UNRELIABLE` was filled in; that list only sets UNCERTAIN flags, "
          "never values, so the tables above are unaffected.", ""]
    os.makedirs(ROOT, exist_ok=True)
    open(os.path.join(ROOT, "validation.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
