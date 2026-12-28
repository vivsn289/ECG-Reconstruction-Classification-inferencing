<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

### Summary

Called positive at the validation-tuned thresholds: CD (0.77), MI (0.34). [P1]
The attribution evidence (ΔIG) explains why CD scored above MI. [P1]
Both CD and MI are called positive; the evidence describes what made CD score higher than MI, not why MI was rejected. [P1]
The net attribution evidence slightly favored CD over MI, driven by QRS complex segments in chest leads V2, V5, and V1 [E0, E1, E2, E3].

### Attribution evidence

Lead V2, QRS complex [E1], Lead V5, QRS complex [E2], and Lead V1, QRS complex [E3] pushed the model towards CD over MI. 

Conversely, Lead V4, QRS complex [E4], Lead aVR, QRS complex [E5], and Lead V3, QRS complex [E6] pushed the model towards MI over CD.

### Measured findings

The record-level QRS duration was measured at 76 ms, which is normal (< 110 ms) but marked UNCERTAIN [M1]. 
Sokolow-Lyon voltage (2.24 mV) and Cornell voltage (1.40 mV) criteria for hypertrophy were not met [M1]. 
ST-segment values at J+60 ms remained within normal threshold limits across all 12 leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. 
T waves were measured as upright in leads I, II, aVF, V2, V3, V4, V5, and V6 [M2, M3, M7, M9, M10, M11, M12, M13], inverted in lead aVR [M5], and flat UNCERTAIN in leads III, aVL, and V1 [M4, M6, M8].

### Limitations and confidence

The overall net ΔIG share favoring CD over MI is weak at +0.037 [E0]. 
The attribution evidence is closely balanced and mixed: three supporting cells contributed a total share of +0.054 [E1, E2, E3], while three opposing cells contributed a total share of -0.051 [E4, E5, E6]. 
The measured QRS duration of 76 ms is tagged as UNCERTAIN [M1]. 
Both CD (0.77) and MI (0.34) met their respective decision thresholds and were called positive by the model [P1].
