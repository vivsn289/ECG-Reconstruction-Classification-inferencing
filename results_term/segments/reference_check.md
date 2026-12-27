# NeuroKit2 (dwt, lead II) vs PTB-XL+ ECGDeli fiducial points

300 random fold-9 records (seed 0). QRS onset/offset by rule Q1 (delineation.py). Beats matched by R peak (±50 ms). Points after validation, before fallbacks. |error| in ms; NK points are on the 100 Hz grid (10 ms quantisation, ±5 ms rounding).

## NeuroKit 100 Hz source vs ECGDeli global

Matched beats: 3353 of 3604 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3297 | 16 | 62 | 61% | 98% |
| QRS onset | 3214 | 16 | 34 | 65% | 96% |
| QRS offset (J) | 3296 | 16 | 46 | 59% | 98% |
| T onset | 2944 | 18 | 112 | 55% | 88% |
| T offset | 3087 | 22 | 288 | 49% | 94% |

Mean of medians: 17.6 ms

## NeuroKit 100 Hz source vs ECGDeli lead_II

Matched beats: 3290 of 3604 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3234 | 16 | 70 | 64% | 98% |
| QRS onset | 3152 | 20 | 34 | 56% | 96% |
| QRS offset (J) | 3232 | 14 | 50 | 67% | 98% |
| T onset | 2894 | 14 | 130 | 61% | 88% |
| T offset | 3015 | 20 | 336 | 51% | 95% |

Mean of medians: 16.8 ms

## NeuroKit 500 Hz source vs ECGDeli global

Matched beats: 3371 of 3604 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3306 | 16 | 60 | 62% | 98% |
| QRS onset | 3207 | 16 | 34 | 70% | 95% |
| QRS offset (J) | 3304 | 16 | 44 | 61% | 98% |
| T onset | 2936 | 16 | 113 | 57% | 87% |
| T offset | 3080 | 20 | 282 | 50% | 94% |

Mean of medians: 16.8 ms

## NeuroKit 500 Hz source vs ECGDeli lead_II

Matched beats: 3302 of 3604 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3240 | 16 | 68 | 66% | 98% |
| QRS onset | 3139 | 18 | 34 | 62% | 95% |
| QRS offset (J) | 3235 | 12 | 46 | 67% | 98% |
| T onset | 2883 | 12 | 132 | 64% | 88% |
| T offset | 3004 | 18 | 341 | 52% | 94% |

Mean of medians: 15.2 ms

**Chosen source rate: 100 Hz** (lower mean of per-point median errors vs global ECGDeli; keep 100 Hz unless 500 Hz is > 2 ms better; 100 Hz 17.6 ms, 500 Hz 16.8 ms)
