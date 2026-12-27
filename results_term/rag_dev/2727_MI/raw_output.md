<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

### Summary
The model predicted Myocardial Infarction (MI) with a calibrated probability of 0.67 over the runner-up contrast class Hypertrophy (HYP) at 0.64 [P1]. Relative to a flat baseline, the record's total net ΔIG is negative (-0.012) with only 2 cells supporting MI, meaning the net attribution evidence predominantly pushed towards HYP rather than MI [E0].

### Attribution evidence
The QRS complex in Lead III pushed the model towards MI over HYP [E1].  
The QRS complex in Lead aVF pushed the model towards MI over HYP [E2].  
The QRS complex in Lead V5 pushed the model towards HYP over MI [E3].

### Measured findings
The QRS duration is 90 ms, which is within the normal range [M1].  
Neither Sokolow-Lyon voltage (3.31 mV) nor Cornell voltage (2.03 mV) met the criteria for hypertrophy [M1].  
All ST-segment levels measured at J+60 ms are within standard physiological thresholds [M2-M13].  
T-wave inversion is measured in lead aVR [M5] and lead aVL [M6].  
T waves are flat in lead I [M2] and lead V1 [M8], while remaining upright in leads II, III, aVF, V2, V3, V4, V5, and V6 [M3, M4, M7, M9-M13].

### Reference context
Textbook references describe standard criteria for coronary territory localization [T1], confounding secondary ST-T changes in LBBB [T2], right ventricular MI evaluation [T3], pathological Q-wave definition [T4], and temporal evolution of MI patterns [T5].  
Retrieved training cases illustrate attribution behavior across records evaluated for MI, normal ECGs, and ST/T changes [C1-C5].

### Limitations and confidence
The decision margin is narrow, with MI at 0.67 and HYP close behind at 0.64 [P1].  
The evidence supporting the predicted class is weak and mixed, as reflected by a negative net ΔIG (-0.012) and only two supporting attribution cells [E0].
