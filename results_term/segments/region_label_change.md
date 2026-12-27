# Evidence region labels: old fixed-cycle heuristic vs delineation mask

100 random fold-9 records (seed 0), frozen bce_full_seed42 + calibration, ΔIG with IG_STEPS from config; delineation quality {'partial': 13, 'ok': 87}. Same evidence windows, labelled both ways.

**13750 of 15493 windows (88.7%) change label** ("U-wave/baseline" -> "TP/baseline" counts as a change).

## Confusion matrix (rows: old label, columns: new label), all records

| old \ new | TP/baseline | P-wave | PR-segment | QRS | ST-segment | T-wave | unknown | total |
|---|---|---|---|---|---|---|---|---|
| P-wave | 625 | 41 | 47 | 419 | 285 | 173 | 0 | 1590 |
| QRS | 642 | 49 | 59 | 623 | 454 | 261 | 0 | 2088 |
| ST-segment | 801 | 73 | 82 | 856 | 700 | 413 | 0 | 2925 |
| T-wave | 625 | 89 | 99 | 916 | 630 | 379 | 0 | 2738 |
| U-wave/baseline | 1095 | 199 | 195 | 2064 | 1594 | 1005 | 0 | 6152 |
| total | 3788 | 451 | 482 | 4878 | 3663 | 2231 | 0 | 15493 |

## Only records with quality ok

| old \ new | TP/baseline | P-wave | PR-segment | QRS | ST-segment | T-wave | unknown | total |
|---|---|---|---|---|---|---|---|---|
| P-wave | 530 | 33 | 35 | 367 | 264 | 153 | 0 | 1382 |
| QRS | 590 | 37 | 51 | 535 | 408 | 235 | 0 | 1856 |
| ST-segment | 717 | 60 | 74 | 724 | 621 | 352 | 0 | 2548 |
| T-wave | 530 | 69 | 93 | 803 | 531 | 314 | 0 | 2340 |
| U-wave/baseline | 905 | 170 | 179 | 1780 | 1445 | 824 | 0 | 5303 |
| total | 3272 | 369 | 432 | 4209 | 3269 | 1878 | 0 | 13429 |

## Where |ΔIG| falls (records not failed; mean over records)

| segment | share of total abs ΔIG | share of time |
|---|---|---|
| TP/baseline | 15.9% | 39.6% |
| P | 4.7% | 11.7% |
| PR | 6.0% | 6.6% |
| QRS | 43.8% | 13.4% |
| ST | 14.8% | 14.1% |
| T | 14.7% | 14.6% |
