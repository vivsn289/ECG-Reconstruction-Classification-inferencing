# Calibration on fold 9: bce_full_seed44

Rule selected **platt**; used **platt**.

## Method comparison (5-fold CV inside fold 9, held-out scores)

| Method | #params | NLL (macro) | per-fold NLL mean ± sd | Brier | ECE 15 equal-width | ECE 15 equal-mass | held-out macro-F1 @ tuned thr. |
|---|---|---|---|---|---|---|---|
| none | 0 | 0.3211 | 0.3211 ± 0.0095 | 0.0997 | 0.0781 | 0.0785 | 0.7326 |
| temperature | 1 | 0.3149 | 0.3149 ± 0.0083 | 0.0985 | 0.0824 | 0.0829 | 0.7326 |
| class_temperature | 5 | 0.3144 | 0.3144 ± 0.0088 | 0.0983 | 0.0798 | 0.0811 | 0.7326 |
| platt | 10 | 0.2757 | 0.2757 ± 0.0078 | 0.0846 | 0.0216 | 0.0179 | 0.7326 |

Selection steps (paired per-fold NLL improvement of candidate over current choice):

- temperature vs none: mean improvement +0.0062 (SE 0.0006), better in 5/5 folds -> clearly better: True
- class_temperature vs temperature: mean improvement +0.0005 (SE 0.0003), better in 4/5 folds -> clearly better: False
- platt vs temperature: mean improvement +0.0392 (SE 0.0022), better in 5/5 folds -> clearly better: True

## Fitted parameters and thresholds (fit on all of fold 9)

| Class | a | b | threshold (calibrated) | same cut on raw prob |
|---|---|---|---|---|
| NORM | 0.7653 | -0.4075 | 0.3574 | 0.4418 |
| MI | 0.8161 | -0.6337 | 0.3921 | 0.5595 |
| STTC | 0.8679 | -1.0878 | 0.3915 | 0.6781 |
| CD | 0.8097 | -1.1203 | 0.3886 | 0.6950 |
| HYP | 0.7015 | -1.2787 | 0.2576 | 0.5779 |

## Per-class calibration, fold 9 (95% bootstrap CI over records)

Raw = sigmoid of the logits. Calibrated = held-out (out-of-fold) predictions of the chosen method. Percentile bootstrap CIs. ECE is biased upward (bin noise only adds |error|), so for a well-calibrated model the CI can sit slightly above the point; the bootstrap mean is in the JSON.

| Class | ECE-w raw | ECE-w cal | ECE-m raw | ECE-m cal | Brier raw | Brier cal |
|---|---|---|---|---|---|---|
| macro | 0.078 [0.075, 0.085] | 0.022 [0.024, 0.033] | 0.078 [0.076, 0.086] | 0.018 [0.020, 0.029] | 0.100 [0.095, 0.105] | 0.085 [0.080, 0.089] |
| NORM | 0.049 [0.042, 0.065] | 0.024 [0.022, 0.041] | 0.047 [0.039, 0.064] | 0.023 [0.018, 0.040] | 0.097 [0.088, 0.107] | 0.093 [0.085, 0.101] |
| MI | 0.059 [0.048, 0.073] | 0.027 [0.023, 0.043] | 0.059 [0.050, 0.074] | 0.019 [0.016, 0.036] | 0.097 [0.088, 0.106] | 0.089 [0.081, 0.097] |
| STTC | 0.101 [0.089, 0.114] | 0.020 [0.018, 0.037] | 0.101 [0.089, 0.115] | 0.013 [0.012, 0.030] | 0.112 [0.102, 0.121] | 0.092 [0.084, 0.100] |
| CD | 0.090 [0.079, 0.102] | 0.020 [0.018, 0.036] | 0.091 [0.082, 0.105] | 0.019 [0.016, 0.035] | 0.099 [0.090, 0.109] | 0.080 [0.071, 0.088] |
| HYP | 0.092 [0.082, 0.105] | 0.017 [0.016, 0.033] | 0.094 [0.085, 0.108] | 0.016 [0.014, 0.030] | 0.094 [0.086, 0.103] | 0.070 [0.063, 0.078] |

## F1 on fold 9

| Class | P@0.5 raw | R@0.5 raw | F1@0.5 raw | P tuned | R tuned | F1 tuned (in-sample) |
|---|---|---|---|---|---|---|
| NORM | 0.811 | 0.896 | 0.851 | 0.806 | 0.915 | 0.857 |
| MI | 0.707 | 0.796 | 0.749 | 0.731 | 0.776 | 0.753 |
| STTC | 0.620 | 0.884 | 0.729 | 0.694 | 0.799 | 0.743 |
| CD | 0.676 | 0.814 | 0.739 | 0.777 | 0.760 | 0.768 |
| HYP | 0.500 | 0.750 | 0.600 | 0.541 | 0.694 | 0.608 |
| macro | | | 0.734 | | | 0.746 |

Held-out (CV) macro-F1 with thresholds tuned on the other 4/5: 0.733.

## Downstream effect on fold 9

- predicted (top-1) class changed: 124 / 2146
- runner-up class changed: 348 / 2146
- predicted or runner-up changed (ΔIG target pair differs): 353 / 2146
- top-1 transitions: {'HYP->STTC': 28, 'CD->NORM': 19, 'STTC->NORM': 19, 'STTC->MI': 17, 'CD->MI': 13, 'HYP->NORM': 12, 'HYP->MI': 7, 'CD->STTC': 5, 'MI->NORM': 4}
- multi-label decision set changed (raw@0.5 vs calibrated@tuned): 348 / 2146

_Per-class calibration maps are strictly increasing, so they do not change per-class AUROC or the best achievable per-class F1; they change what the probabilities mean and where the decision threshold sits. They can change the ranking ACROSS classes (predicted/runner-up)._
