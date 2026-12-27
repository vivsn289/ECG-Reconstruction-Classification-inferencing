# Calibration on fold 9: bce_full_seed43

Rule selected **platt**; used **platt**.

## Method comparison (5-fold CV inside fold 9, held-out scores)

| Method | #params | NLL (macro) | per-fold NLL mean ± sd | Brier | ECE 15 equal-width | ECE 15 equal-mass | held-out macro-F1 @ tuned thr. |
|---|---|---|---|---|---|---|---|
| none | 0 | 0.3559 | 0.3559 ± 0.0115 | 0.1107 | 0.1079 | 0.1086 | 0.7361 |
| temperature | 1 | 0.3523 | 0.3523 ± 0.0101 | 0.1102 | 0.1140 | 0.1138 | 0.7361 |
| class_temperature | 5 | 0.3504 | 0.3504 ± 0.0103 | 0.1096 | 0.1105 | 0.1107 | 0.7361 |
| platt | 10 | 0.2816 | 0.2816 ± 0.0077 | 0.0866 | 0.0214 | 0.0154 | 0.7361 |

Selection steps (paired per-fold NLL improvement of candidate over current choice):

- temperature vs none: mean improvement +0.0036 (SE 0.0006), better in 5/5 folds -> clearly better: True
- class_temperature vs temperature: mean improvement +0.0019 (SE 0.0003), better in 5/5 folds -> clearly better: True
- platt vs class_temperature: mean improvement +0.0688 (SE 0.0025), better in 5/5 folds -> clearly better: True

## Fitted parameters and thresholds (fit on all of fold 9)

| Class | a | b | threshold (calibrated) | same cut on raw prob |
|---|---|---|---|---|
| NORM | 0.8281 | -0.3944 | 0.4312 | 0.5354 |
| MI | 0.8106 | -0.8663 | 0.4092 | 0.6492 |
| STTC | 0.9374 | -1.5653 | 0.4008 | 0.7757 |
| CD | 0.9641 | -1.1922 | 0.4630 | 0.7470 |
| HYP | 0.8123 | -1.7527 | 0.3252 | 0.7788 |

## Per-class calibration, fold 9 (95% bootstrap CI over records)

Raw = sigmoid of the logits. Calibrated = held-out (out-of-fold) predictions of the chosen method. Percentile bootstrap CIs. ECE is biased upward (bin noise only adds |error|), so for a well-calibrated model the CI can sit slightly above the point; the bootstrap mean is in the JSON.

| Class | ECE-w raw | ECE-w cal | ECE-m raw | ECE-m cal | Brier raw | Brier cal |
|---|---|---|---|---|---|---|
| macro | 0.108 [0.104, 0.114] | 0.021 [0.024, 0.033] | 0.109 [0.105, 0.115] | 0.015 [0.019, 0.027] | 0.111 [0.106, 0.116] | 0.087 [0.083, 0.091] |
| NORM | 0.044 [0.037, 0.061] | 0.021 [0.021, 0.041] | 0.042 [0.034, 0.059] | 0.017 [0.016, 0.035] | 0.100 [0.091, 0.110] | 0.097 [0.089, 0.106] |
| MI | 0.080 [0.068, 0.093] | 0.021 [0.018, 0.038] | 0.085 [0.072, 0.098] | 0.015 [0.015, 0.034] | 0.109 [0.100, 0.118] | 0.094 [0.086, 0.103] |
| STTC | 0.154 [0.140, 0.167] | 0.024 [0.022, 0.040] | 0.154 [0.140, 0.167] | 0.022 [0.016, 0.037] | 0.130 [0.120, 0.140] | 0.092 [0.084, 0.100] |
| CD | 0.113 [0.100, 0.125] | 0.025 [0.022, 0.041] | 0.113 [0.100, 0.125] | 0.013 [0.012, 0.030] | 0.101 [0.094, 0.110] | 0.081 [0.073, 0.089] |
| HYP | 0.149 [0.137, 0.162] | 0.017 [0.015, 0.031] | 0.149 [0.137, 0.162] | 0.010 [0.011, 0.027] | 0.113 [0.104, 0.122] | 0.069 [0.062, 0.076] |

## F1 on fold 9

| Class | P@0.5 raw | R@0.5 raw | F1@0.5 raw | P tuned | R tuned | F1 tuned (in-sample) |
|---|---|---|---|---|---|---|
| NORM | 0.810 | 0.896 | 0.851 | 0.822 | 0.892 | 0.855 |
| MI | 0.663 | 0.817 | 0.732 | 0.739 | 0.746 | 0.743 |
| STTC | 0.586 | 0.909 | 0.713 | 0.723 | 0.801 | 0.760 |
| CD | 0.671 | 0.836 | 0.745 | 0.824 | 0.709 | 0.762 |
| HYP | 0.438 | 0.828 | 0.573 | 0.594 | 0.616 | 0.604 |
| macro | | | 0.723 | | | 0.745 |

Held-out (CV) macro-F1 with thresholds tuned on the other 4/5: 0.736.

## Downstream effect on fold 9

- predicted (top-1) class changed: 169 / 2146
- runner-up class changed: 463 / 2146
- predicted or runner-up changed (ΔIG target pair differs): 470 / 2146
- top-1 transitions: {'STTC->NORM': 42, 'HYP->STTC': 35, 'STTC->MI': 23, 'HYP->NORM': 18, 'CD->NORM': 17, 'MI->NORM': 12, 'STTC->CD': 7, 'HYP->CD': 6, 'HYP->MI': 4, 'CD->MI': 3, 'MI->CD': 2}
- multi-label decision set changed (raw@0.5 vs calibrated@tuned): 681 / 2146

_Per-class calibration maps are strictly increasing, so they do not change per-class AUROC or the best achievable per-class F1; they change what the probabilities mean and where the decision threshold sits. They can change the ranking ACROSS classes (predicted/runner-up)._
