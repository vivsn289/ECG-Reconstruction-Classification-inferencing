# Verification report (ecg_id 12168: CD over MI)

Substantive claims: 14 (pass 12, warn 1, fail 1); meta claims (about the references or the report; not counted): 0; untagged clinical sentences: 0
Summary framing (record-level): ok (called positive: CD, MI)

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 1, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 1, attribution_crosscheck 0

| # | kind | status | claim | tags | check results |
|---|---|---|---|---|---|
| 1 | substantive | pass | Called positive at the validation-tuned thresholds: CD (0.77), MI (0.34). [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | substantive | pass | The attribution evidence (ΔIG) explains why CD scored above MI. [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | substantive | pass | Both CD and MI are called positive; the evidence describes what made CD score higher than MI, not why MI was rejected. [P1] | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | substantive | pass | The net attribution evidence slightly favored CD over MI, driven by QRS complex segments in chest leads V2, V5, and V1 [E0, E1, E2, E3]. | E0, E1, E2, E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | substantive | pass | Lead V2, QRS complex [E1], Lead V5, QRS complex [E2], and Lead V1, QRS complex [E3] pushed the model towards CD over MI. | E1, E2, E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | substantive | pass | Conversely, Lead V4, QRS complex [E4], Lead aVR, QRS complex [E5], and Lead V3, QRS complex [E6] pushed the model towards MI over CD. | E4, E5, E6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | substantive | pass | The record-level QRS duration was measured at 76 ms, which is normal (< 110 ms) but marked UNCERTAIN [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | substantive | fail | Sokolow-Lyon voltage (2.24 mV) and Cornell voltage (1.40 mV) criteria for hypertrophy were not met [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **fail** (measured value does not show lvh_voltage)<br>attribution_crosscheck: **pass** |
| 9 | substantive | pass | ST-segment values at J+60 ms remained within normal threshold limits across all 12 leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | substantive | pass | T waves were measured as upright in leads I, II, aVF, V2, V3, V4, V5, and V6 [M2, M3, M7, M9, M10, M11, M12, M13], inverted in lead aVR [M5], and flat UNCERTAIN in leads III, aVL, and V1 [M4, M6, M8]. | M2, M3, M7, M9, M10, M11, M12, M13, M5, M4, M6, M8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | substantive | pass | The overall net ΔIG share favoring CD over MI is weak at +0.037 [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | substantive | warn | The attribution evidence is closely balanced and mixed: three supporting cells contributed a total share of +0.054 [E1, E2, E3], while three opposing cells contributed a total share of -0.051 [E4, E5, E6]. | E1, E2, E3, E4, E5, E6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **warn** (attribution claim without the explicit 'towards X over Y' contrast)<br>attribution_crosscheck: **pass** |
| 13 | substantive | pass | The measured QRS duration of 76 ms is tagged as UNCERTAIN [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | substantive | pass | Both CD (0.77) and MI (0.34) met their respective decision thresholds and were called positive by the model [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
