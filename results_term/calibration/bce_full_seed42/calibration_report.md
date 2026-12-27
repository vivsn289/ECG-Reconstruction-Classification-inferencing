# Calibration on fold 9: bce_full_seed42

Rule selected **platt**; used **platt**.

## Method comparison (5-fold CV inside fold 9, held-out scores)

| Method | #params | NLL (macro) | per-fold NLL mean ± sd | Brier | ECE 15 equal-width | ECE 15 equal-mass | held-out macro-F1 @ tuned thr. |
|---|---|---|---|---|---|---|---|
| none | 0 | 0.3432 | 0.3432 ± 0.0135 | 0.1071 | 0.0949 | 0.0955 | 0.7339 |
| temperature | 1 | 0.3344 | 0.3344 ± 0.0113 | 0.1054 | 0.1026 | 0.1028 | 0.7339 |
| class_temperature | 5 | 0.3342 | 0.3342 ± 0.0117 | 0.1053 | 0.1018 | 0.1017 | 0.7339 |
| platt | 10 | 0.2764 | 0.2764 ± 0.0108 | 0.0855 | 0.0205 | 0.0165 | 0.7339 |

Selection steps (paired per-fold NLL improvement of candidate over current choice):

- temperature vs none: mean improvement +0.0087 (SE 0.0011), better in 5/5 folds -> clearly better: True
- class_temperature vs temperature: mean improvement +0.0002 (SE 0.0002), better in 4/5 folds -> clearly better: False
- platt vs temperature: mean improvement +0.0580 (SE 0.0026), better in 5/5 folds -> clearly better: True

## Fitted parameters and thresholds (fit on all of fold 9)

| Class | a | b | threshold (calibrated) | same cut on raw prob |
|---|---|---|---|---|
| NORM | 0.8093 | -0.5487 | 0.4377 | 0.5911 |
| MI | 0.7876 | -1.2337 | 0.3300 | 0.6609 |
| STTC | 0.7981 | -0.7330 | 0.3389 | 0.5202 |
| CD | 0.7969 | -1.4884 | 0.4401 | 0.8271 |
| HYP | 0.7482 | -1.4338 | 0.3006 | 0.6873 |

## Per-class calibration, fold 9 (95% bootstrap CI over records)

Raw = sigmoid of the logits. Calibrated = held-out (out-of-fold) predictions of the chosen method. Percentile bootstrap CIs. ECE is biased upward (bin noise only adds |error|), so for a well-calibrated model the CI can sit slightly above the point; the bootstrap mean is in the JSON.

| Class | ECE-w raw | ECE-w cal | ECE-m raw | ECE-m cal | Brier raw | Brier cal |
|---|---|---|---|---|---|---|
| macro | 0.095 [0.091, 0.101] | 0.020 [0.024, 0.032] | 0.095 [0.092, 0.101] | 0.016 [0.019, 0.028] | 0.107 [0.102, 0.112] | 0.086 [0.081, 0.090] |
| NORM | 0.056 [0.048, 0.073] | 0.027 [0.024, 0.044] | 0.056 [0.045, 0.071] | 0.024 [0.019, 0.041] | 0.100 [0.092, 0.110] | 0.094 [0.086, 0.102] |
| MI | 0.119 [0.107, 0.133] | 0.021 [0.020, 0.039] | 0.120 [0.108, 0.134] | 0.018 [0.016, 0.037] | 0.124 [0.114, 0.133] | 0.094 [0.086, 0.103] |
| STTC | 0.063 [0.053, 0.077] | 0.020 [0.019, 0.038] | 0.064 [0.054, 0.078] | 0.013 [0.015, 0.034] | 0.100 [0.091, 0.110] | 0.092 [0.084, 0.100] |
| CD | 0.130 [0.117, 0.143] | 0.016 [0.017, 0.034] | 0.130 [0.118, 0.143] | 0.018 [0.014, 0.034] | 0.114 [0.104, 0.125] | 0.080 [0.071, 0.088] |
| HYP | 0.106 [0.095, 0.118] | 0.018 [0.016, 0.032] | 0.107 [0.097, 0.120] | 0.009 [0.010, 0.026] | 0.097 [0.088, 0.106] | 0.068 [0.061, 0.075] |

## F1 on fold 9

| Class | P@0.5 raw | R@0.5 raw | F1@0.5 raw | P tuned | R tuned | F1 tuned (in-sample) |
|---|---|---|---|---|---|---|
| NORM | 0.800 | 0.918 | 0.855 | 0.824 | 0.897 | 0.859 |
| MI | 0.607 | 0.857 | 0.711 | 0.678 | 0.811 | 0.739 |
| STTC | 0.674 | 0.837 | 0.747 | 0.691 | 0.820 | 0.750 |
| CD | 0.623 | 0.861 | 0.723 | 0.794 | 0.723 | 0.757 |
| HYP | 0.479 | 0.776 | 0.593 | 0.579 | 0.687 | 0.628 |
| macro | | | 0.726 | | | 0.746 |

Held-out (CV) macro-F1 with thresholds tuned on the other 4/5: 0.734.

## Downstream effect on fold 9

- predicted (top-1) class changed: 157 / 2146
- runner-up class changed: 422 / 2146
- predicted or runner-up changed (ΔIG target pair differs): 424 / 2146
- top-1 transitions: {'HYP->STTC': 29, 'MI->NORM': 27, 'MI->STTC': 26, 'CD->STTC': 24, 'CD->NORM': 21, 'HYP->NORM': 14, 'CD->MI': 7, 'HYP->MI': 5, 'STTC->NORM': 4}
- multi-label decision set changed (raw@0.5 vs calibrated@tuned): 488 / 2146

_Per-class calibration maps are strictly increasing, so they do not change per-class AUROC or the best achievable per-class F1; they change what the probabilities mean and where the decision threshold sits. They can change the ranking ACROSS classes (predicted/runner-up)._
