# Verification report (ecg_id 9658: NORM over MI)

Substantive claims: 21 (pass 21, warn 0, fail 0); meta claims (about the references or the report; not counted): 0; untagged clinical sentences: 0
Summary framing (record-level): ok (called positive: NORM)

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | kind | status | claim | tags | check results |
|---|---|---|---|---|---|
| 1 | substantive | pass | Called positive at the validation-tuned thresholds: NORM (0.74). [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | substantive | pass | The attribution evidence (ΔIG) explains why NORM scored above MI. [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | substantive | pass | The model predicted NORM with a calibrated probability of 0.74, while the runner-up class MI received a probability of 0.20. [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | substantive | pass | Lead aVR, QRS complex pushed the model towards NORM over MI. [E1] | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | substantive | pass | Lead II, QRS complex pushed the model towards NORM over MI. [E2] | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | substantive | pass | Lead V3, undelineated samples pushed the model towards NORM over MI. [E3] | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | substantive | pass | Lead aVR, T wave pushed the model towards NORM over MI. [E4] | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | substantive | pass | Lead V6, QRS complex pushed the model towards NORM over MI. [E5] | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | substantive | pass | Lead V2, T wave pushed the model towards MI over NORM. [E6] | E6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | substantive | pass | Lead V4, QRS complex pushed the model towards MI over NORM. [E7] | E7 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | substantive | pass | Lead V3, T wave pushed the model towards MI over NORM. [E8] | E8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | substantive | pass | Lead aVL, QRS complex pushed the model towards MI over NORM. [E9] | E9 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | substantive | pass | Lead V4 demonstrates ST elevation of +0.106 mV at J+60 ms. [M11] | M11 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | substantive | pass | Lead V2 (+0.199 mV) and Lead V3 (+0.145 mV) show ST levels within their respective elevation thresholds. [M9, M10] | M9, M10 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | substantive | pass | T-wave polarity is upright in leads I, II, aVL, V2, V3, V4, V5, and V6, inverted in leads III and aVR, and flat UNCERTAIN in leads aVF and V1. [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13] | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 16 | substantive | pass | The record QRS duration is 79 ms, classified as normal UNCERTAIN. [M1] | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 17 | substantive | pass | Neither Sokolow-Lyon nor Cornell voltage criteria for hypertrophy are met. [M1] | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 18 | substantive | pass | A similar training record (C1) exhibits a comparable attribution pattern where Lead aVR, QRS complex, Lead II, QRS complex, and Lead aVR, T wave pushed the model towards NORM over MI. [C1, E1, E2, E4] | C1, E1, E2, E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 19 | substantive | pass | The contrast class MI scored a low probability of 0.20. [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 20 | substantive | pass | The overall net attribution evidence favoring NORM over MI is weak, with a total net ΔIG share of +0.051. [E0] | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 21 | substantive | pass | QRS duration and the T-wave polarities in leads aVF and V1 are marked UNCERTAIN. [M1, M7, M8] | M1, M7, M8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
