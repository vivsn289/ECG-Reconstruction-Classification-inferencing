# Fold-9 runner-up statistics and confusable classes

2146 fold-9 records, frozen Platt calibration of bce_full_seed42.

Runner-up calibrated probability < 0.1: **28.5%** of records (rule: > 30% makes the confusable variant mandatory → not triggered).

| predicted class | n | runner-up < 0.1 | confusable class |
|---|---|---|---|
| NORM | 1017 | 56% | MI |
| MI | 361 | 5% | NORM |
| STTC | 397 | 4% | MI |
| CD | 316 | 3% | NORM |
| HYP | 55 | 0% | STTC |

Directional confusion C[pred, true] over fold-9 records whose top-1 class is NOT among their true labels (rows: predicted, columns: true labels present; a multi-label record counts in each of its classes):

| pred \ true | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| NORM | 0 | 56 | 51 | 41 | 48 |
| MI | 43 | 0 | 32 | 14 | 8 |
| STTC | 32 | 44 | 0 | 18 | 13 |
| CD | 19 | 14 | 11 | 0 | 4 |
| HYP | 5 | 3 | 7 | 4 | 0 |

Confusable(c) = argmax over c' ≠ c of C[c, c']. HYP → STTC rests on few records (7 vs 5).
