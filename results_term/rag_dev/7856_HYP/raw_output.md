<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
The model predicted Hypertrophy (HYP) with a probability of 0.86, while the contrast class ST/T Change (STTC) had a probability of 0.79 [P1]. The contrastive attribution evidence favoring HYP over STTC was located primarily in QRS complex segments across multiple leads [E0, E1, E2, E3, E4, E5].

Attribution evidence
The total net attribution share was +0.198, with 9 cells supporting HYP over STTC and no cells meeting the threshold to support STTC over HYP [E0].
The QRS complex in Lead I pushed the model towards HYP over STTC [E1].
The QRS complex in Lead III pushed the model towards HYP over STTC [E2].
The QRS complex in Lead V2 pushed the model towards HYP over STTC [E3].
The QRS complex in Lead aVR pushed the model towards HYP over STTC [E4].
The QRS complex in Lead aVF pushed the model towards HYP over STTC [E5].

Measured findings
The record displays a prolonged QRS duration of 120 ms [M1].
The Cornell voltage criterion for female hypertrophy is met at 2.87 mV, whereas the Sokolow-Lyon voltage criterion is not met at 3.01 mV [M1].
ST depression is present in Lead I (-0.09 mV), Lead II (-0.06 mV), Lead aVL (-0.06 mV), and Lead V5 (-0.06 mV) [M2, M3, M6, M12].
T-wave inversion in Lead I is marked UNCERTAIN [M2].
T-wave polarities across all other leads are also marked UNCERTAIN [M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13].

Reference context
Textbook references describe how left ventricular hypertrophy repolarization strain patterns can resemble ST-T changes seen in ischemia [T5].
Reference text also outlines how conduction delays widen the QRS complex beyond 120 ms and alter ST-T waves [T1, T4].
Retrieved training cases illustrate model behavior when evaluating QRS and ST/T segment attributions among HYP, STTC, CD, and NORM outputs [C1, C2, C3, C4, C5].

Limitations and confidence
The contrast class STTC has a high probability of 0.79, close to the predicted HYP class probability of 0.86, indicating narrow separation between the top two outputs [P1].
The overall net attribution share supporting HYP over STTC is modest (+0.198) [E0].
T-wave measurements carry delineation uncertainty across all leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13].
