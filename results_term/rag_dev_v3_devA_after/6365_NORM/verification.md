# Verification report (ecg_id 6365: NORM over MI)

Substantive claims: 20 (pass 20, warn 0, fail 0); meta claims (about the references or the report; not counted): 0; untagged clinical sentences: 0
Summary framing (record-level): ok (called positive: NORM)

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | kind | status | claim | tags | check results |
|---|---|---|---|---|---|
| 1 | substantive | pass | Called positive at the validation-tuned thresholds: NORM (0.99). [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | substantive | pass | The attribution evidence (ΔIG) explains why NORM scored above MI. [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | substantive | pass | The model assigned Normal ECG (NORM) a calibrated probability of 0.99 while Myocardial Infarction (MI) received a calibrated probability of 0.00 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | substantive | pass | Lead V2, QRS complex pushed the model towards NORM over MI [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | substantive | pass | Lead II, QRS complex pushed the model towards NORM over MI [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | substantive | pass | Lead V5, QRS complex pushed the model towards NORM over MI [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | substantive | pass | Lead I, QRS complex pushed the model towards NORM over MI [E4]. | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | substantive | pass | Lead V6, QRS complex pushed the model towards MI over NORM [E5]. | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | substantive | pass | Lead V1, QRS complex pushed the model towards MI over NORM [E6]. | E6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | substantive | pass | Lead aVF, QRS complex pushed the model towards MI over NORM [E7]. | E7 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | substantive | pass | Lead aVR, QRS complex pushed the model towards MI over NORM [E8]. | E8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | substantive | pass | The QRS duration is 84 ms, which is within the normal range (< 110 ms), though this measurement is UNCERTAIN [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | substantive | pass | Neither the Sokolow-Lyon nor the Cornell voltage criteria for hypertrophy were met [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | substantive | pass | ST levels at J+60 ms remained within normal thresholds across all measured leads, including Lead V2 at +0.142 mV [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | substantive | pass | T waves were upright in Lead I, Lead II, Lead aVL, Lead aVF, Lead V2, Lead V3, Lead V4, Lead V5, and Lead V6 [M2, M3, M6, M7, M9, M10, M11, M12, M13]. | M2, M3, M6, M7, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 16 | substantive | pass | T waves were inverted in Lead aVR [M5], and flat (UNCERTAIN) in Lead III and Lead V1 [M4, M8]. | M5, M4, M8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 17 | substantive | pass | Retrieved training cases C1 through C5 demonstrate similar attribution patterns where QRS complex segments in leads V2, II, V5, or I pushed the model towards NORM over MI [E1, E2, E3, E4, C1, C2, C3, C4, C5]. | E1, E2, E3, E4, C1, C2, C3, C4, C5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 18 | substantive | pass | The contrast class MI has a low calibrated probability of 0.00, meaning the model did not seriously consider it [P1, E0]. | P1, E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 19 | substantive | pass | The total net attribution share supporting NORM over MI is modest (+0.124) [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 20 | substantive | pass | QRS duration and T-wave polarity in Lead III and Lead V1 are marked as UNCERTAIN [M1, M4, M8]. | M1, M4, M8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
