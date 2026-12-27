# NeuroKit2 (dwt, lead II) vs PTB-XL+ ECGDeli fiducial points (FIRST RUN: VERSION 1 rules, QRS onset = NeuroKit R onset, superseded by rule Q1)

300 random fold-9 records (seed 0). Beats matched by R peak (±50 ms). Points after validation, before fallbacks. |error| in ms; NK points are on the 100 Hz grid (10 ms quantisation, ±5 ms rounding).

## NeuroKit 100 Hz source vs ECGDeli global

Matched beats: 3353 of 3604 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3297 | 16 | 62 | 61% | 98% |
| QRS onset | 2545 | 40 | 90 | 39% | 76% |
| QRS offset (J) | 2347 | 16 | 45 | 63% | 70% |
| T onset | 2984 | 18 | 120 | 55% | 89% |
| T offset | 3087 | 22 | 288 | 49% | 94% |

Mean of medians: 22.4 ms

## NeuroKit 100 Hz source vs ECGDeli lead_II

Matched beats: 3290 of 3604 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3234 | 16 | 70 | 64% | 98% |
| QRS onset | 2509 | 36 | 90 | 41% | 76% |
| QRS offset (J) | 2326 | 12 | 50 | 72% | 71% |
| T onset | 2934 | 14 | 139 | 61% | 90% |
| T offset | 3015 | 20 | 336 | 51% | 95% |

Mean of medians: 19.6 ms

## NeuroKit 500 Hz source vs ECGDeli global

Matched beats: 3371 of 3604 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3306 | 16 | 60 | 62% | 98% |
| QRS onset | 2370 | 40 | 86 | 40% | 70% |
| QRS offset (J) | 2217 | 14 | 42 | 65% | 66% |
| T onset | 2965 | 16 | 120 | 56% | 88% |
| T offset | 3080 | 20 | 282 | 50% | 94% |

Mean of medians: 21.2 ms

## NeuroKit 500 Hz source vs ECGDeli lead_II

Matched beats: 3302 of 3604 ECGDeli beats.

| point | n | median | p90 | ≤20 ms | NK found (given ECGDeli has it) |
|---|---|---|---|---|---|
| P onset | 3240 | 16 | 68 | 66% | 98% |
| QRS onset | 2332 | 34 | 88 | 42% | 71% |
| QRS offset (J) | 2194 | 10 | 48 | 73% | 66% |
| T onset | 2912 | 12 | 136 | 63% | 89% |
| T offset | 3004 | 18 | 341 | 52% | 94% |

Mean of medians: 18.0 ms

**Chosen source rate: 100 Hz** (lower mean of per-point median errors vs global ECGDeli; keep 100 Hz unless 500 Hz is > 2 ms better; 100 Hz 22.4 ms, 500 Hz 21.2 ms)
