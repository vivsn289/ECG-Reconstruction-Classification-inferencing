# Evidence k and minimum cell share (fold 9)

Source: `results_term/faithfulness/exploratory/fold9_cells.npz` (2137 fold-9 records, delineation ok/partial). No model run; fold 10 not read.
Contrast: runner-up, or the confusable class when runner-up probability < 0.1 (28.6% of records).

Rule (fixed before running): tau = 0.01 (a priori); k = smallest k whose top-k supporting cells hold >= 90% of the supporting share in >= 75% of records.

**Chosen: k = 5, tau = 0.01.**

| k | median coverage | 25th percentile |
|---|---|---|
| 1 | 0.35 | 0.28 |
| 2 | 0.61 | 0.50 |
| 3 | 0.81 | 0.67 |
| 4 | 1.00 | 0.82 |
| 5 | 1.00 | 0.92 |
| 6 | 1.00 | 1.00 |
| 7 | 1.00 | 1.00 |
| 8 | 1.00 | 1.00 |
| 9 | 1.00 | 1.00 |
| 10 | 1.00 | 1.00 |

Per predicted class (tau = 0.01):

| class | n | median supporting | median opposing | total net < 0 | < 2 supporting | either (weak-evidence flag) | confusable contrast |
|---|---|---|---|---|---|---|---|
| NORM | 1017 | 5 | 3 | 1.3% | 4.0% | 4.7% | 55.7% |
| MI | 356 | 4 | 3 | 29.5% | 2.2% | 30.1% | 5.1% |
| STTC | 397 | 2 | 4 | 97.7% | 28.2% | 98.2% | 4.3% |
| CD | 312 | 4 | 2 | 0.6% | 4.5% | 5.1% | 3.5% |
| HYP | 55 | 4 | 2 | 18.2% | 3.6% | 20.0% | 0.0% |

Reading: STTC-predicted records almost always have a negative total net ΔIG (the flat channel-mean baseline already resembles STTC), so their prompts carry the explicit negative-total warning.
