<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
Called positive at the validation-tuned thresholds: MI (0.86), STTC (0.58). [P1]
The attribution evidence (ΔIG) explains why MI scored above STTC. [P1]
Both MI and STTC are called positive; the evidence describes what made MI score higher than STTC, not why STTC was rejected. [P1]
The model assigned its highest calibrated probability to MI (0.86), while STTC was also positive at 0.58 [P1].
The net contrastive attribution evidence favoring MI over STTC is weak, with a total net ΔIG share of +0.083 [E0].

Attribution evidence
The QRS complex in lead V3 (+0.029 signed share) pushed the model towards MI over STTC [E1].
The QRS complex in lead V1 (+0.024 signed share) pushed the model towards MI over STTC [E2].
The QRS complex in lead V2 (+0.017 signed share) pushed the model towards MI over STTC [E3].
The QRS complex in lead aVL (+0.015 signed share) pushed the model towards MI over STTC [E4].
The QRS complex in lead III (+0.013 signed share) pushed the model towards MI over STTC [E5].
Undelineated samples in lead V2 (-0.020 signed share) pushed the model towards STTC over MI [E6].
The QRS complex in lead aVR (-0.012 signed share) pushed the model towards STTC over MI [E7].

Measured findings
All measured waveform features in this record are marked UNCERTAIN due to partial delineation quality [M1-M13].
The overall QRS duration is normal at 86 ms (UNCERTAIN) [M1].
The Cornell voltage criterion for female hypertrophy is met at 2.42 mV (UNCERTAIN) [M1].
ST-segment depression is present in lead I (-0.050 mV, UNCERTAIN) [M2] and lead aVL (-0.056 mV, UNCERTAIN) [M6].
ST-segment measurements in all other leads are within standard threshold limits (UNCERTAIN) [M3-M5, M7-M13].
T waves are upright in lead I [M2] and lead V2 [M9] (UNCERTAIN), and flat in leads II, III, aVR, aVL, aVF, V1, V3, V4, V5, and V6 (UNCERTAIN) [M3-M8, M10-M13].

Reference context
Textbook passage [T3] notes how lead groups map onto coronary territories, which corresponds to the model's supporting attribution cells located in the QRS complexes of anterior leads V1 [E2], V2 [E3], and V3 [E1], lateral lead aVL [E4], and inferior lead III [E5].

Limitations and confidence
The contrastive evidence favoring MI over STTC is weak, with a total net ΔIG share of +0.083 and individual supporting cell shares not exceeding +0.029 [E0, E1-E5].
STTC remains called positive with a high calibrated probability of 0.58 [P1].
Delineation quality is partial, introducing uncertainty into all measured waveform parameters [E0, M1-M13].
