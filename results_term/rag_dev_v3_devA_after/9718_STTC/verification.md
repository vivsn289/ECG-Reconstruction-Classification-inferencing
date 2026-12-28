# Verification report (ecg_id 9718: STTC over NORM)

Substantive claims: 20 (pass 18, warn 1, fail 1); meta claims (about the references or the report; not counted): 0; untagged clinical sentences: 1
Summary framing (record-level): ok (called positive: STTC)

Failures per check: tag_completeness 1, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 1, attribution_crosscheck 0

| # | kind | status | claim | tags | check results |
|---|---|---|---|---|---|
| 1 | substantive | fail | Called positive at the validation-tuned thresholds: STTC (0.81). |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | substantive | pass | [P1] The attribution evidence (ΔIG) explains why STTC scored above NORM. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | substantive | pass | [P1] The model assigned a high probability to STTC (0.81) relative to NORM (0.18), though total net attribution evidence relative to a flat baseline is negative (-0.032) with 3 cells supporting STTC over NORM. [P1, E0] | P1, E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | substantive | pass | Relative to a flat baseline, the total net ΔIG share is -0.032, with 3 cells supporting STTC over NORM and 2 cells opposing it. [E0] | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | substantive | pass | Lead aVF, QRS complex pushed the model towards STTC over NORM. [E1] | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | substantive | pass | Lead V2, QRS complex pushed the model towards STTC over NORM. [E2] | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | substantive | pass | Lead V3, T wave pushed the model towards STTC over NORM. [E3] | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | substantive | pass | Lead V4, QRS complex pushed the model towards NORM over STTC. [E4] | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | substantive | pass | Lead V1, QRS complex pushed the model towards NORM over STTC. [E5] | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | substantive | pass | Lead V5 shows ST depression with an ST(J+60) measurement of -0.053 mV. [M12] | M12 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | substantive | pass | ST(J+60) measurements are within standard thresholds in leads I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, and V6. [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M13] | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | substantive | pass | T waves are upright in leads I, II, aVL, aVF, V2, V3, V4, V5, and V6. [M2, M3, M6, M7, M9, M10, M11, M12, M13] | M2, M3, M6, M7, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | substantive | pass | T waves are inverted in leads III and aVR. [M4, M5] | M4, M5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | substantive | warn | Lead V1 shows a flat T wave, marked UNCERTAIN. [M8] | M8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **warn** (t_flat in ['V1'] rests on UNCERTAIN measurements)<br>attribution_crosscheck: **pass** |
| 15 | substantive | pass | Record QRS duration is 75 ms (normal), marked UNCERTAIN. [M1] | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 16 | substantive | pass | Neither Sokolow-Lyon nor Cornell voltage criteria for hypertrophy are met. [M1] | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 17 | substantive | pass | Training case C5 similarly shows STTC predicted over NORM despite a overall negative net attribution share. [C5, E0] | C5, E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 18 | substantive | pass | Attribution evidence is weak and conflicting, with a negative total net ΔIG share (-0.032) and only 3 supporting cells against 2 opposing cells. [E0] | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 19 | substantive | pass | The contrast class NORM has a low calibrated probability of 0.18. [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 20 | substantive | pass | QRS duration and Lead V1 T-wave polarity measurements are UNCERTAIN. [M1, M8] | M1, M8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
