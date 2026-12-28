# Measured-feature validation against PTB-XL+ (fold 9)

Records: 300 fold-9 records (numpy `default_rng(0)` sample of the fold-9 records present in both reference files; list in `after/run_config.json`). Fold 9 only.
- **before** = features v1, commit `e861582` (`before/`).
- **after** = features v2, commit `c86c99d` (`after/`).
- **tune** = the 200 fold-9 records the new QRS-duration parameters were chosen on, disjoint from the 300 (`tune_v2/`, seed 1, commit `c86c99d`).

References (PTB-XL+ v1.0.1, `feature_description.csv`): GE **12SL** and the University of Glasgow program **Uni-G**, both measuring median beats at 500 Hz. R = max(R, R'); S = deepest of Q, S, S' (12SL `Max_S_Amp`), the convention of the Sokolow-Lyon and Cornell criteria. ST_Amp = J point (both); Uni-G also gives J+80 ms, so its J+60 is interpolated linearly. T categories use our ±0.10 mV rule on the references' T+/T− amplitudes. Ours: per-beat medians from the lead-II delineation (see `src_ecg_1d/segments/features.py`).

Agreement is reported with Cohen's kappa and positive agreement (of reference-positive leads/records, the share we also call positive) because most decisions are rare: a method that never calls ST elevation would still agree ~92%.

## Bugs found and fixed

1. **QS complex read as S = 0 (record 2727).** S was the minimum *after* the R maximum. In a QS complex the 'R maximum' is a small notch at the end of the complex, so nothing came after it and S = 0. 2727 V1: ours S = 0.00 mV, 12SL/Uni-G QS 0.605/0.599 mV; Sokolow-Lyon 3.31 mV 'not met' vs 4.18/4.14 mV met. Fix: S = deepest negative QRS deflection (Q, S or QS), as 12SL `Max_S_Amp` and the voltage criteria. It was a definition bug (the deflection was ignored), not a missing value stored as 0.
2. **Missing waves could be 0.** A wave cut off at the QRS window edge was measured at the edge (or 0). Now a per-beat extremum on the window edge with the signal still moving beyond it is not measurable; the lead value is None if that happens in more than half of the beats (or < 2 beats), and Sokolow-Lyon / Cornell are None if a component is None. 0 now only means 'no deflection of that polarity'.
3. **QRS duration was close to noise.** The lead-II NeuroKit QRS boundaries gave r = 0.25 with 12SL, median +12 ms, and 35% of records ≥ 120 ms against 8%. (The old docstring claimed the opposite bias, an underestimate of wide QRS.) The delineation itself is NOT changed (it defines the frozen ΔIG cells); QRS duration is now measured separately from all 12 leads at 500 Hz (spatial velocity, onset/offset at 10% of its peak, 20 ms smoothing, 20 ms quiet gap), with parameters chosen on the tune set.
4. **Amplitudes at 100 Hz lose peak height** (R V5 of 2727: 3.31 vs 3.58 mV). All amplitudes, ST and T are now measured on the 500 Hz record.
5. **Formulas checked:** Sokolow-Lyon = S(V1) + max(R(V5), R(V6)) ≥ 3.5 mV and Cornell = R(aVL) + S(V3) > 2.8 mV (men) / 2.0 mV (women) were already correct; their inputs were wrong (bug 1).

## Continuous agreement

| feature | ref | n | coverage before → after | median abs diff before → after | median (ours − ref) after | Pearson r before → after |
|---|---|---|---|---|---|---|
| QRS duration (ms) | 12SL | 291 | 99.3% → 97.0% | 16.000 → 6.000 | -4.000 | 0.247 → 0.683 |
| QRS duration (ms) | UNIG | 291 | 99.3% → 97.0% | 16.000 → 8.000 | -6.000 | 0.234 → 0.685 |
| R amplitude (mV, per lead) | 12SL | 3538 | 99.3% → 98.3% | 0.038 → 0.019 | +0.016 | 0.987 → 0.992 |
| R amplitude (mV, per lead) | UNIG | 3538 | 99.3% → 98.3% | 0.040 → 0.014 | +0.011 | 0.987 → 0.992 |
| S amplitude = deepest negative deflection (mV, per lead) | 12SL | 3551 | 99.3% → 98.6% | 0.041 → 0.015 | +0.010 | 0.820 → 0.995 |
| S amplitude = deepest negative deflection (mV, per lead) | UNIG | 3551 | 99.3% → 98.6% | 0.038 → 0.013 | +0.009 | 0.817 → 0.995 |
| Sokolow-Lyon S(V1)+max R(V5,V6) (mV) | 12SL | 296 | 99.3% → 98.7% | 0.151 → 0.020 | +0.005 | 0.895 → 0.981 |
| Sokolow-Lyon S(V1)+max R(V5,V6) (mV) | UNIG | 296 | 99.3% → 98.7% | 0.150 → 0.016 | +0.006 | 0.895 → 0.982 |
| Cornell R(aVL)+S(V3) (mV) | 12SL | 298 | 99.3% → 99.3% | 0.108 → 0.019 | +0.004 | 0.681 → 0.985 |
| Cornell R(aVL)+S(V3) (mV) | UNIG | 298 | 99.3% → 99.3% | 0.102 → 0.020 | +0.010 | 0.673 → 0.985 |
| ST at J+60 vs reference J point (mV) | 12SL | 3576 | 99.3% → 99.3% | 0.036 → 0.036 | +0.025 | 0.413 → 0.403 |
| ST at J+60 vs reference J point (mV) | UNIG | 3576 | 99.3% → 99.3% | 0.019 → 0.019 | +0.012 | 0.463 → 0.450 |
| ST at J+60 vs reference J+60 (mV; Uni-G interpolated) | UNIG | 3576 | 99.3% → 99.3% | 0.012 → 0.011 | +0.000 | 0.518 → 0.504 |

## Threshold decisions

Rule, fixed before the 'after' run: a decision whose % agreement with either reference is below 90% is marked unreliable, comparing like with like (ST at J+60 against Uni-G's J+60; the J-point rows are for information).

| decision | ref | n | ref prevalence | % agreement before → after | kappa after | positive agreement after (n ref-positive) | < 90%? |
|---|---|---|---|---|---|---|---|
| QRS >= 120 ms (prolonged) | 12SL | 291 | 7.9% | 66.1% → 92.8% | 0.549 | 65.2% (23) |  |
| QRS >= 120 ms (prolonged) | UNIG | 291 | 7.9% | 66.1% → 91.4% | 0.463 | 56.5% (23) |  |
| QRS >= 110 ms (borderline or prolonged) | 12SL | 291 | 14.4% | 54.7% → 90.0% | 0.608 | 69.0% (42) |  |
| QRS >= 110 ms (borderline or prolonged) | UNIG | 291 | 16.5% | 55.4% → 88.7% | 0.578 | 62.5% (48) | **yes** |
| Sokolow-Lyon >= 3.5 mV | 12SL | 296 | 7.8% | 97.0% → 99.7% | 0.977 | 100.0% (23) |  |
| Sokolow-Lyon >= 3.5 mV | UNIG | 296 | 7.4% | 97.3% → 99.3% | 0.953 | 100.0% (22) |  |
| Cornell > 2.8 (men) / 2.0 (women) mV | 12SL | 298 | 13.8% | 96.0% → 100.0% | 1.000 | 100.0% (41) |  |
| Cornell > 2.8 (men) / 2.0 (women) mV | UNIG | 298 | 13.8% | 96.0% → 100.0% | 1.000 | 100.0% (41) |  |
| ST elevation, J+60 vs reference J+60 (Uni-G) | UNIG | 3576 | 7.6% | 95.6% → 95.9% | 0.725 | 79.5% (273) |  |
| ST depression <= -0.05 mV, J+60 vs reference J+60 (Uni-G) | UNIG | 3576 | 6.8% | 95.8% → 96.0% | 0.717 | 83.2% (244) |  |
| ST elevation, J+60 vs reference J point (information) | 12SL | 3576 | 2.0% | 92.6% → 92.5% | 0.272 | 78.9% (71) |  |
| ST elevation, J+60 vs reference J point (information) | UNIG | 3576 | 3.2% | 93.7% → 93.8% | 0.455 | 87.9% (116) |  |
| ST depression, J+60 vs reference J point (information) | 12SL | 3576 | 11.1% | 89.5% → 89.5% | 0.407 | 41.2% (396) | (info only) |
| ST depression, J+60 vs reference J point (information) | UNIG | 3576 | 7.2% | 94.9% → 95.0% | 0.658 | 74.8% (258) |  |
| T upright | 12SL | 3576 | 61.4% | 91.7% → 91.8% | 0.828 | 93.0% (2195) |  |
| T upright | UNIG | 3576 | 60.5% | 94.0% → 93.8% | 0.870 | 95.3% (2162) |  |
| T inverted | 12SL | 3576 | 13.2% | 94.6% → 94.9% | 0.773 | 79.4% (471) |  |
| T inverted | UNIG | 3576 | 12.3% | 96.5% → 96.7% | 0.850 | 88.9% (441) |  |
| T inverted, excluding aVR | 12SL | 3278 | 7.2% | 94.8% → 95.1% | 0.629 | 64.6% (237) |  |
| T inverted, excluding aVR | UNIG | 3278 | 6.4% | 96.7% → 96.9% | 0.756 | 81.0% (210) |  |
| T flat | 12SL | 3576 | 24.2% | 88.6% → 89.3% | 0.710 | 79.1% (865) | **yes** |
| T flat | UNIG | 3576 | 26.6% | 92.1% → 91.8% | 0.786 | 81.3% (951) |  |
| T biphasic | 12SL | 3576 | 1.3% | 98.4% → 97.9% | 0.183 | 20.0% (45) |  |
| T biphasic | UNIG | 3576 | 0.6% | 99.2% → 98.8% | 0.395 | 63.6% (22) |  |

## Ceiling: 12SL vs Uni-G (same 300 records)

| quantity | n | % agreement | kappa | median abs diff | r |
|---|---|---|---|---|---|
| qrs>=120 12sl_vs_unig | 300 | 96.7% | 0.789 | – | – |
| qrs_ms 12sl_vs_unig | 300 | – | – | 4.000 | 0.911 |
| r_amp 12sl_vs_unig | 3600 | – | – | 0.010 | 0.999 |
| s_amp 12sl_vs_unig | 3600 | – | – | 0.008 | 1.000 |
| sokolow 12sl_vs_unig | 300 | 99.7% | 0.976 | – | – |
| st_depression_j 12sl_vs_unig | 3600 | 92.7% | 0.569 | – | – |
| st_elevation_j 12sl_vs_unig | 3600 | 98.1% | 0.658 | – | – |
| st_j 12sl_vs_unig | 3600 | – | – | 0.020 | 0.865 |
| t_biphasic 12sl_vs_unig | 3600 | 98.6% | 0.300 | – | – |
| t_flat 12sl_vs_unig | 3600 | 92.9% | 0.812 | – | – |
| t_inverted 12sl_vs_unig | 3600 | 96.7% | 0.851 | – | – |
| t_upright 12sl_vs_unig | 3600 | 94.8% | 0.890 | – | – |

## Tune set (200 disjoint fold-9 records; QRS parameters chosen here)

QRS ≥ 120 ms: agreement 96.9% (12SL) / 96.4% (Uni-G), kappa 0.753 / 0.739; Pearson r 0.758 / 0.785. On the 300 validation records r drops to 0.683 and sensitivity to 65.2%: some optimism from tuning.

## Decisions

`features.UNRELIABLE = ['qrs_duration', 't_biphasic', 't_flat']`: these are always shown as UNCERTAIN in the prompt, and a claim resting on them gets a verifier WARN.
- **QRS duration** (both statuses): ≥ 110 ms agrees 88.7% with Uni-G (< 90%); ≥ 120 ms passes on % agreement (92.8% / 91.4%) but finds only 57–65% of the reference-prolonged QRS (kappa 0.46–0.55).
- **Flat T**: 89.3% with 12SL (< 90%).
- **Biphasic T**: beyond the rule. 98% agreement only because it is rare; kappa 0.18 / 0.40 and the two references agree with each other at kappa 0.30, so the category is not reproducible.
- Passing: R/S amplitudes (r = 0.99), Sokolow-Lyon (99.3–99.7%), Cornell (100%), ST elevation / depression at J+60 (95.9% / 96.0% vs Uni-G J+60), T upright (91.8% / 93.8%) and T inverted (94.9% / 96.7%).
- Not measured at all (so never in the prompt): Q waves as such, axis, intervals other than QRS, rhythm.

The 'after' run measured values before `UNRELIABLE` was filled in; that list only sets UNCERTAIN flags, never values, so the tables above are unaffected.

