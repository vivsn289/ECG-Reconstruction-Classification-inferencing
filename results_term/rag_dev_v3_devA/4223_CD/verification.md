# Verification report (ecg_id 4223: CD over NORM)

Substantive claims: 22 (pass 21, warn 0, fail 1); meta claims (about the references or the report; not counted): 0; untagged clinical sentences: 0
Summary framing (record-level): ok (called positive: CD)

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 1, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | kind | status | claim | tags | check results |
|---|---|---|---|---|---|
| 1 | substantive | pass | Called positive at the validation-tuned thresholds: CD (0.69) [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | substantive | pass | The attribution evidence (ΔIG) explains why CD scored above NORM [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | substantive | pass | The model's score for CD over NORM was supported primarily by QRS complexes in the inferior and high lateral leads and the ST segment in lead V6 [E1, E2, E3, E4]. | E1, E2, E3, E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | substantive | pass | Lead aVF, QRS complex pushed the model towards CD over NORM [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | substantive | pass | Lead III, QRS complex pushed the model towards CD over NORM [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | substantive | pass | Lead aVL, QRS complex pushed the model towards CD over NORM [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | substantive | pass | Lead V6, ST segment pushed the model towards CD over NORM [E4]. | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | substantive | pass | Lead aVL, undelineated samples pushed the model towards CD over NORM [E5]. | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | substantive | pass | Lead aVR, QRS complex pushed the model towards NORM over CD [E6]. | E6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | substantive | pass | Lead V3, QRS complex pushed the model towards NORM over CD [E7]. | E7 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | substantive | pass | Lead V1, QRS complex pushed the model towards NORM over CD [E8]. | E8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | substantive | pass | Lead I, QRS complex pushed the model towards NORM over CD [E9]. | E9 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | substantive | pass | The measured QRS duration is 86 ms, categorized as normal (< 110 ms), though marked UNCERTAIN [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | substantive | pass | The Cornell voltage criterion is MET at 2.95 mV [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | substantive | fail | The Sokolow-Lyon voltage criterion is not met [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **fail** (measured value does not show absence of lvh_voltage)<br>attribution_crosscheck: **pass** |
| 16 | substantive | pass | ST-segment levels across all measured leads are within standard thresholds [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 17 | substantive | pass | T-wave polarity is inverted in lead aVR [M5], flat UNCERTAIN in lead III [M4] and lead V1 [M8], and upright in leads I, II, aVL, aVF, and V2 through V6 [M2, M3, M6, M7, M9, M10, M11, M12, M13]. | M5, M4, M8, M2, M3, M6, M7, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 18 | substantive | pass | Textbook reference material defines a normal QRS duration as under 120 ms, which relates to the record's measured QRS duration of 86 ms [M1, T1]. | M1, T1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 19 | substantive | pass | A similar training record also featured attribution where the QRS complex in lead aVF, lead III, and lead aVL pushed the model towards CD over NORM [E1, E2, E3, C2]. | E1, E2, E3, C2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 20 | substantive | pass | The overall net attribution evidence is weak, with a net ΔIG share of +0.016 and low individual cell shares [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 21 | substantive | pass | The contrast class NORM had a low calibrated probability of 0.30 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 22 | substantive | pass | The measured QRS duration carries an UNCERTAIN designation [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
