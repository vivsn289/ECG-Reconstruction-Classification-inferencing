# Verification report (ecg_id 7856: HYP over STTC)

Claims: 19 (pass 17, warn 2, fail 0); untagged clinical sentences: 0

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 2, attribution_crosscheck 0

| # | status | claim | tags | check results |
|---|---|---|---|---|
| 1 | pass | The model predicted Hypertrophy (HYP) with a probability of 0.86, while the contrast class ST/T Change (STTC) had a probability of 0.79 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | pass | The contrastive attribution evidence favoring HYP over STTC was located primarily in QRS complex segments across multiple leads [E0, E1, E2, E3, E4, E5]. | E0, E1, E2, E3, E4, E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | pass | The total net attribution share was +0.198, with 9 cells supporting HYP over STTC and no cells meeting the threshold to support STTC over HYP [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | pass | The QRS complex in Lead I pushed the model towards HYP over STTC [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | pass | The QRS complex in Lead III pushed the model towards HYP over STTC [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | pass | The QRS complex in Lead V2 pushed the model towards HYP over STTC [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | pass | The QRS complex in Lead aVR pushed the model towards HYP over STTC [E4]. | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | pass | The QRS complex in Lead aVF pushed the model towards HYP over STTC [E5]. | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | pass | The record displays a prolonged QRS duration of 120 ms [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | pass | The Cornell voltage criterion for female hypertrophy is met at 2.87 mV, whereas the Sokolow-Lyon voltage criterion is not met at 3.01 mV [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | pass | ST depression is present in Lead I (-0.09 mV), Lead II (-0.06 mV), Lead aVL (-0.06 mV), and Lead V5 (-0.06 mV) [M2, M3, M6, M12]. | M2, M3, M6, M12 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | warn | T-wave inversion in Lead I is marked UNCERTAIN [M2]. | M2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **warn** (t_inversion in ['I'] rests on UNCERTAIN measurements)<br>attribution_crosscheck: **pass** |
| 13 | pass | T-wave polarities across all other leads are also marked UNCERTAIN [M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | pass | Textbook references describe how left ventricular hypertrophy repolarization strain patterns can resemble ST-T changes seen in ischemia [T5]. | T5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | warn | Reference text also outlines how conduction delays widen the QRS complex beyond 120 ms and alter ST-T waves [T1, T4]. | T1, T4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **warn** (similarity to cited passages/cases is borderline (0.48))<br>attribution_crosscheck: **pass** |
| 16 | pass | Retrieved training cases illustrate model behavior when evaluating QRS and ST/T segment attributions among HYP, STTC, CD, and NORM outputs [C1, C2, C3, C4, C5]. | C1, C2, C3, C4, C5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 17 | pass | The contrast class STTC has a high probability of 0.79, close to the predicted HYP class probability of 0.86, indicating narrow separation between the top two outputs [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 18 | pass | The overall net attribution share supporting HYP over STTC is modest (+0.198) [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 19 | pass | T-wave measurements carry delineation uncertainty across all leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
