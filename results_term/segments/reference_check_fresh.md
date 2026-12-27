# NeuroKit2 (dwt, lead II) vs PTB-XL+ ECGDeli fiducial points

300 random fold-9 records (seed 1, excluding the records of results_term/segments/reference_check.json). QRS onset/offset by rule Q1 (delineation.py). Beats matched by R peak (±50 ms). Points after validation, before fallbacks. |error| in ms; NK points are on the 100 Hz grid (10 ms quantisation, ±5 ms rounding).

## NeuroKit 100 Hz source vs ECGDeli global

Matched beats: 3441 of 3675 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3381 | 18 | 60 | 60% | 98% |
| QRS onset | 3311 | 18 | 36 | 63% | 96% |
| QRS offset (J) | 3367 | 18 | 46 | 58% | 98% |
| T onset | 2961 | 20 | 106 | 52% | 86% |
| T offset | 3133 | 30 | 308 | 45% | 94% |

Mean of medians: 20.8 ms

## NeuroKit 100 Hz source vs ECGDeli lead_II

Matched beats: 3397 of 3675 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3336 | 16 | 68 | 64% | 98% |
| QRS onset | 3270 | 20 | 36 | 57% | 96% |
| QRS offset (J) | 3320 | 14 | 50 | 65% | 98% |
| T onset | 2924 | 14 | 129 | 58% | 87% |
| T offset | 3072 | 30 | 344 | 46% | 94% |

Mean of medians: 18.8 ms

## NeuroKit 500 Hz source vs ECGDeli global

Matched beats: 3450 of 3675 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3380 | 16 | 60 | 61% | 98% |
| QRS onset | 3335 | 16 | 38 | 67% | 97% |
| QRS offset (J) | 3372 | 16 | 44 | 59% | 98% |
| T onset | 2945 | 18 | 110 | 55% | 86% |
| T offset | 3095 | 26 | 306 | 48% | 92% |

Mean of medians: 18.4 ms

## NeuroKit 500 Hz source vs ECGDeli lead_II

Matched beats: 3410 of 3675 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3339 | 16 | 68 | 66% | 98% |
| QRS onset | 3296 | 18 | 36 | 62% | 97% |
| QRS offset (J) | 3329 | 14 | 46 | 65% | 98% |
| T onset | 2911 | 14 | 130 | 61% | 86% |
| T offset | 3032 | 24 | 336 | 49% | 92% |

Mean of medians: 17.2 ms

**Chosen source rate: 500 Hz** (lower mean of per-point median errors vs global ECGDeli; keep 100 Hz unless 500 Hz is > 2 ms better; 100 Hz 20.8 ms, 500 Hz 18.4 ms)
