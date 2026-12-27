# Delineation agreement by superclass (NeuroKit2 100 Hz vs PTB-XL+ ECGDeli global)

300 fresh fold-9 records (results_term/segments/reference_check_fresh.json; disjoint from the records used to fix rule Q1). Points after validation, before fallbacks; beats matched by R peak (±50 ms). Superclass = ground-truth labels (multi-label records count in each class). Cells: median / p90 |error| in ms (n matched points). NK points are on the 100 Hz grid (10 ms quantisation).

| group | records | P onset | QRS onset | QRS offset (J) | T onset | T offset |
|---|---|---|---|---|---|---|
| all | 300 | 18 / 60 (3381) | 18 / 36 (3311) | 18 / 46 (3367) | 20 / 106 (2961) | 30 / 308 (3133) |
| NORM | 129 | 14 / 40 (1421) | 16 / 30 (1421) | 14 / 34 (1414) | 12 / 74 (1364) | 12 / 141 (1388) |
| MI | 72 | 20 / 81 (827) | 20 / 50 (778) | 28 / 58 (821) | 42 / 141 (645) | 101 / 416 (690) |
| STTC | 75 | 20 / 78 (882) | 18 / 40 (853) | 20 / 48 (885) | 43 / 134 (710) | 97 / 358 (806) |
| CD | 74 | 18 / 64 (846) | 18 / 50 (821) | 30 / 58 (854) | 21 / 118 (694) | 42 / 345 (747) |
| HYP | 46 | 18 / 66 (517) | 16 / 46 (495) | 24 / 52 (505) | 33 / 143 (382) | 86 / 378 (433) |

NeuroKit detection rate (point found, given ECGDeli has it on a matched beat):

| group | P onset | QRS onset | QRS offset (J) | T onset | T offset |
|---|---|---|---|---|---|
| all | 98% | 96% | 98% | 86% | 94% |
| NORM | 99% | 99% | 99% | 96% | 97% |
| MI | 97% | 92% | 97% | 77% | 87% |
| STTC | 97% | 94% | 98% | 79% | 93% |
| CD | 98% | 95% | 99% | 80% | 89% |
| HYP | 97% | 93% | 95% | 73% | 85% |

Focus: J point (QRS offset) and T onset, which bound the ST segment, for MI / STTC / CD:

| group | J point median / p90 | T onset median / p90 | T onset found |
|---|---|---|---|
| all | 18 / 46 ms | 20 / 106 ms | 86% |
| MI | 28 / 58 ms | 42 / 141 ms | 77% |
| STTC | 20 / 48 ms | 43 / 134 ms | 79% |
| CD | 30 / 58 ms | 21 / 118 ms | 80% |

## QRS duration: NeuroKit vs ECGDeli (record median over matched beats)

| records | n | |diff| > 20 ms | NK shorter by > 20 ms | NK longer by > 20 ms | median signed diff (NK − ECGDeli) | median |diff| |
|---|---|---|---|---|---|---|
| ECGDeli QRS > 120 ms (vs ECGDeli) | 133 | 66% (88) | 61% | 5% | -27 ms | 28 ms |
| 12SL QRS > 120 ms (vs ECGDeli) | 23 | 74% (17) | 65% | 9% | -28 ms | 28 ms |
| CLBBB/CRBBB code (vs ECGDeli) | 15 | 73% (11) | 60% | 13% | -24 ms | 28 ms |
| ECGDeli QRS ≤ 120 ms (vs ECGDeli) | 165 | 38% (62) | 30% | 8% | -11 ms | 17 ms |
| all (vs ECGDeli) | 298 | 50% (150) | 44% | 7% | -18 ms | 21 ms |
| 12SL QRS > 120 ms (vs 12SL) | 23 | 70% (16) | 61% | 9% | -50 ms | 50 ms |
| CLBBB/CRBBB code (vs 12SL) | 15 | 60% (9) | 53% | 7% | -50 ms | 50 ms |
| all (vs 12SL) | 298 | 43% (129) | 8% | 35% | +14 ms | 18 ms |

Median record QRS duration: NeuroKit 110 ms, ECGDeli global 120 ms, 12SL 94 ms. ECGDeli global points take the earliest onset and latest offset over all leads, so its QRS is the widest of the three and its > 120 ms set includes many normal-width QRS.


Wide-QRS records (ECGDeli definition) by superclass: NORM 31 (58% > 20 ms), MI 55 (78% > 20 ms), STTC 45 (56% > 20 ms), CD 41 (68% > 20 ms), HYP 28 (71% > 20 ms)

Rule Q1 caps the QRS at R ± 120 ms, so a NeuroKit QRS can be at most 240 ms long; wide complexes with a late S wave or terminal R' beyond R + 120 ms are cut short (and fall back to R + 60 ms when no offset lies in the window).
