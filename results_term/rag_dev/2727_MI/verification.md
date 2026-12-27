# Verification report (ecg_id 2727: MI over HYP)

Claims: 14 (pass 14, warn 0, fail 0); untagged clinical sentences: 0

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | status | claim | tags | check results |
|---|---|---|---|---|
| 1 | pass | The model predicted Myocardial Infarction (MI) with a calibrated probability of 0.67 over the runner-up contrast class Hypertrophy (HYP) at 0.64 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | pass | Relative to a flat baseline, the record's total net ΔIG is negative (-0.012) with only 2 cells supporting MI, meaning the net attribution evidence predominantly pushed towards HYP rather than MI [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | pass | The QRS complex in Lead III pushed the model towards MI over HYP [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | pass | The QRS complex in Lead aVF pushed the model towards MI over HYP [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | pass | The QRS complex in Lead V5 pushed the model towards HYP over MI [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | pass | The QRS duration is 90 ms, which is within the normal range [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | pass | Neither Sokolow-Lyon voltage (3.31 mV) nor Cornell voltage (2.03 mV) met the criteria for hypertrophy [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | pass | All ST-segment levels measured at J+60 ms are within standard physiological thresholds [M2-M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | pass | T-wave inversion is measured in lead aVR [M5] and lead aVL [M6]. | M5, M6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | pass | T waves are flat in lead I [M2] and lead V1 [M8], while remaining upright in leads II, III, aVF, V2, V3, V4, V5, and V6 [M3, M4, M7, M9-M13]. | M2, M8, M3, M4, M7, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | pass | Textbook references describe standard criteria for coronary territory localization [T1], confounding secondary ST-T changes in LBBB [T2], right ventricular MI evaluation [T3], pathological Q-wave definition [T4], and temporal evolution of MI patterns [T5]. | T1, T2, T3, T4, T5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | pass | Retrieved training cases illustrate attribution behavior across records evaluated for MI, normal ECGs, and ST/T changes [C1-C5]. | C1, C2, C3, C4, C5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | pass | The decision margin is narrow, with MI at 0.67 and HYP close behind at 0.64 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | pass | The evidence supporting the predicted class is weak and mixed, as reflected by a negative net ΔIG (-0.012) and only two supporting attribution cells [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
