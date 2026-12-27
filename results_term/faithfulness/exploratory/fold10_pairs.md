# EXPLORATORY, POST-HOC (not pre-registered; PROTOCOL.md unchanged)

## Signed ΔIG net evidence share by contrast pair — fold 10

Fold-10 subset T (300 records) — SAVED attributions of the single faithfulness run (results_term/faithfulness/fold10/raw.npz); no model was run.
Pairs with ≥ 15 records. Design and expectations: results_term/faithfulness/EXPLORATORY.md.

### ΔIG = IG(pred) − IG(runner-up), all records

300 records; pairs listed in order of size. Net evidence share per segment type = Σ_leads signed ΔIG / Σ_cells |ΔIG| (positive supports the predicted class). Mean [95% bootstrap CI].

| pair (pred vs contrast) | n | TP/baseline | P | PR | QRS | ST | T | unknown | precordial QRS | total | most supporting: top 3 leads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HYP vs STTC | 33 | +0.005 [+0.001, +0.010] | +0.009 [+0.004, +0.015] | -0.001 [-0.003, +0.002] | +0.100 [+0.085, +0.115] | +0.006 [+0.001, +0.011] | +0.006 [+0.002, +0.011] | +0.001 [-0.004, +0.006] | +0.055 [+0.036, +0.072] | +0.13 | QRS: V5 +0.022, I +0.014, aVL +0.014 |
| CD vs MI | 31 | +0.002 [-0.001, +0.005] | +0.002 [+0.000, +0.004] | +0.005 [+0.002, +0.009] | +0.012 [-0.003, +0.028] | +0.003 [-0.005, +0.012] | +0.006 [-0.000, +0.012] | +0.010 [+0.003, +0.017] | -0.012 [-0.025, +0.001] | +0.04 | QRS: aVF +0.010, aVR +0.005, V2 +0.004 |
| MI vs CD | 21 | +0.003 [-0.003, +0.011] | -0.003 [-0.007, +0.000] | -0.003 [-0.009, +0.003] | +0.016 [-0.002, +0.034] | +0.001 [-0.008, +0.013] | -0.008 [-0.014, -0.002] | -0.002 [-0.016, +0.011] | +0.023 [+0.008, +0.039] | +0.00 | QRS: V3 +0.013, V1 +0.008, V4 +0.008 |
| STTC vs NORM | 21 | -0.010 [-0.016, -0.003] | +0.004 [+0.001, +0.008] | -0.007 [-0.011, -0.003] | -0.050 [-0.063, -0.037] | +0.007 [+0.000, +0.014] | -0.015 [-0.025, -0.006] | +0.010 [+0.004, +0.018] | -0.039 [-0.054, -0.024] | -0.06 | unknown: V3 +0.003, V1 +0.003, V2 +0.003 |
| MI vs STTC | 20 | +0.000 [-0.009, +0.011] | +0.002 [-0.002, +0.005] | -0.006 [-0.010, -0.002] | +0.089 [+0.069, +0.110] | -0.003 [-0.007, +0.002] | +0.012 [-0.006, +0.033] | +0.005 [-0.003, +0.013] | +0.068 [+0.049, +0.089] | +0.10 | QRS: V1 +0.030, V4 +0.014, V3 +0.009 |
| STTC vs HYP | 19 | -0.003 [-0.010, +0.003] | -0.006 [-0.009, -0.003] | +0.006 [+0.002, +0.009] | -0.073 [-0.100, -0.050] | -0.011 [-0.022, -0.001] | -0.003 [-0.008, +0.002] | -0.004 [-0.011, +0.001] | -0.048 [-0.071, -0.026] | -0.09 | PR: V2 +0.002, aVR +0.001, II +0.001 |
| NORM vs CD | 18 | +0.005 [+0.001, +0.010] | -0.003 [-0.013, +0.008] | +0.011 [+0.004, +0.018] | +0.012 [+0.001, +0.023] | +0.009 [+0.004, +0.014] | +0.011 [+0.004, +0.019] | -0.004 [-0.014, +0.006] | +0.008 [-0.007, +0.024] | +0.04 | QRS: V2 +0.009, II +0.008, I +0.006 |
| STTC vs MI | 17 | -0.002 [-0.013, +0.008] | +0.002 [-0.000, +0.004] | +0.007 [+0.000, +0.014] | -0.059 [-0.084, -0.034] | +0.006 [-0.001, +0.016] | +0.010 [+0.003, +0.018] | -0.001 [-0.006, +0.005] | -0.071 [-0.093, -0.049] | -0.04 | T: V3 +0.003, V5 +0.002, aVR +0.001 |
| HYP vs NORM | 16 | -0.005 [-0.011, +0.001] | +0.003 [-0.001, +0.007] | -0.005 [-0.009, -0.001] | +0.007 [-0.009, +0.023] | +0.014 [+0.004, +0.024] | -0.015 [-0.031, +0.002] | +0.001 [-0.002, +0.005] | -0.001 [-0.019, +0.016] | +0.00 | ST: II +0.003, aVR +0.002, V1 +0.002 |
| NORM vs STTC | 15 | +0.018 [+0.010, +0.027] | -0.000 [-0.005, +0.004] | +0.004 [-0.001, +0.009] | +0.038 [+0.026, +0.049] | +0.004 [-0.006, +0.013] | +0.055 [+0.040, +0.071] | +0.005 [-0.004, +0.014] | +0.019 [+0.003, +0.036] | +0.12 | T: aVR +0.016, V5 +0.014, V4 +0.010 |

Pair-specific part: pair mean − class-balanced pooled mean (pooled: TP/baseline +0.001, P +0.001, PR +0.001, QRS +0.018, ST +0.003, T +0.005, unknown +0.002, precordial QRS +0.006). Positive = the segment supports the predicted class MORE in this contrast than on average.

| pair | TP/baseline | P | PR | QRS | ST | T | unknown | precordial QRS |
|---|---|---|---|---|---|---|---|---|
| HYP vs STTC | +0.004 [-0.000, +0.009] | +0.007 [+0.003, +0.014] | -0.002 [-0.004, +0.001] | +0.082 [+0.068, +0.097] | +0.004 [-0.001, +0.008] | +0.002 [-0.003, +0.006] | -0.002 [-0.006, +0.003] | +0.049 [+0.031, +0.066] |
| CD vs MI | +0.001 [-0.003, +0.004] | +0.001 [-0.001, +0.002] | +0.005 [+0.001, +0.008] | -0.007 [-0.021, +0.009] | +0.000 [-0.007, +0.009] | +0.001 [-0.005, +0.007] | +0.007 [+0.000, +0.015] | -0.019 [-0.032, -0.006] |
| MI vs CD | +0.001 [-0.005, +0.009] | -0.004 [-0.009, -0.001] | -0.004 [-0.010, +0.002] | -0.002 [-0.021, +0.016] | -0.001 [-0.011, +0.010] | -0.012 [-0.019, -0.007] | -0.004 [-0.018, +0.009] | +0.017 [+0.001, +0.033] |
| STTC vs NORM | -0.011 [-0.017, -0.005] | +0.003 [-0.001, +0.007] | -0.008 [-0.012, -0.004] | -0.068 [-0.082, -0.056] | +0.004 [-0.003, +0.011] | -0.020 [-0.029, -0.011] | +0.008 [+0.001, +0.016] | -0.045 [-0.059, -0.030] |
| MI vs STTC | -0.001 [-0.011, +0.009] | +0.000 [-0.003, +0.004] | -0.007 [-0.011, -0.003] | +0.071 [+0.051, +0.090] | -0.005 [-0.010, -0.001] | +0.007 [-0.011, +0.028] | +0.003 [-0.005, +0.010] | +0.061 [+0.042, +0.081] |
| STTC vs HYP | -0.004 [-0.011, +0.002] | -0.007 [-0.010, -0.004] | +0.005 [+0.001, +0.008] | -0.092 [-0.118, -0.067] | -0.014 [-0.025, -0.003] | -0.008 [-0.013, -0.003] | -0.007 [-0.014, -0.001] | -0.054 [-0.077, -0.033] |
| NORM vs CD | +0.004 [-0.001, +0.008] | -0.004 [-0.014, +0.006] | +0.010 [+0.003, +0.017] | -0.006 [-0.017, +0.005] | +0.006 [+0.002, +0.011] | +0.006 [-0.001, +0.014] | -0.007 [-0.017, +0.004] | +0.001 [-0.014, +0.018] |
| STTC vs MI | -0.004 [-0.015, +0.007] | +0.000 [-0.002, +0.003] | +0.006 [-0.001, +0.013] | -0.077 [-0.102, -0.052] | +0.004 [-0.005, +0.012] | +0.005 [-0.001, +0.013] | -0.003 [-0.008, +0.003] | -0.078 [-0.099, -0.057] |
| HYP vs NORM | -0.007 [-0.012, -0.000] | +0.002 [-0.002, +0.006] | -0.006 [-0.010, -0.001] | -0.011 [-0.027, +0.005] | +0.011 [+0.001, +0.021] | -0.020 [-0.037, -0.004] | -0.001 [-0.005, +0.003] | -0.007 [-0.025, +0.010] |
| NORM vs STTC | +0.017 [+0.008, +0.025] | -0.002 [-0.006, +0.003] | +0.003 [-0.002, +0.008] | +0.019 [+0.008, +0.031] | +0.001 [-0.009, +0.010] | +0.051 [+0.036, +0.067] | +0.002 [-0.006, +0.012] | +0.013 [-0.003, +0.032] |

### Confusable variant IG(pred) − IG(confusable), records with runner-up probability < 0.1

42 records; pairs listed in order of size. Net evidence share per segment type = Σ_leads signed ΔIG / Σ_cells |ΔIG| (positive supports the predicted class). Mean [95% bootstrap CI].

| pair (pred vs contrast) | n | TP/baseline | P | PR | QRS | ST | T | unknown | precordial QRS | total | most supporting: top 3 leads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NORM vs MI | 35 | +0.010 [+0.006, +0.015] | +0.006 [+0.001, +0.014] | +0.014 [+0.010, +0.018] | +0.030 [+0.018, +0.041] | -0.002 [-0.006, +0.002] | +0.029 [+0.024, +0.036] | +0.000 [-0.006, +0.006] | -0.001 [-0.016, +0.013] | +0.09 | QRS: aVR +0.018, II +0.016, V6 +0.011 |

Pair-specific part: pair mean − class-balanced pooled mean (pooled: TP/baseline +0.007, P +0.004, PR +0.005, QRS +0.029, ST +0.001, T +0.005, unknown -0.004, precordial QRS -0.010). Positive = the segment supports the predicted class MORE in this contrast than on average.

| pair | TP/baseline | P | PR | QRS | ST | T | unknown | precordial QRS |
|---|---|---|---|---|---|---|---|---|
| NORM vs MI | +0.004 [-0.001, +0.008] | +0.002 [-0.003, +0.010] | +0.009 [+0.005, +0.013] | +0.001 [-0.010, +0.013] | -0.003 [-0.006, +0.001] | +0.024 [+0.018, +0.030] | +0.004 [-0.002, +0.010] | +0.008 [-0.006, +0.023] |

### CD-predicted records: wide vs not-wide QRS (GE 12SL QRS_Dur_Global)

Net evidence share (signed) and |ΔIG| share of the ST and QRS segment types, mean [95% CI].

| group | n | ST net | ST \|ΔIG\| share | QRS net | QRS \|ΔIG\| share |
|---|---|---|---|---|---|
| all CD-predicted / 12SL QRS > 120 ms | 19 | +0.005 [-0.005, +0.015] | +0.186 [+0.141, +0.243] | +0.021 [+0.005, +0.038] | +0.447 [+0.379, +0.514] |
| all CD-predicted / 12SL QRS ≤ 120 ms | 41 | +0.005 [-0.004, +0.014] | +0.156 [+0.138, +0.174] | +0.032 [+0.018, +0.046] | +0.491 [+0.449, +0.528] |
| CD vs NORM / 12SL QRS > 120 ms | 1 | – | – | – | – |
| CD vs NORM / 12SL QRS ≤ 120 ms | 11 | -0.010 [-0.020, -0.001] | +0.135 [+0.113, +0.156] | +0.034 [+0.012, +0.059] | +0.519 [+0.491, +0.549] |
| CD vs MI / 12SL QRS > 120 ms | 12 | +0.006 [-0.005, +0.017] | +0.144 [+0.114, +0.174] | +0.011 [-0.010, +0.037] | +0.505 [+0.422, +0.580] |
| CD vs MI / 12SL QRS ≤ 120 ms | 19 | +0.001 [-0.010, +0.014] | +0.140 [+0.115, +0.166] | +0.012 [-0.007, +0.032] | +0.498 [+0.426, +0.564] |

### Clinical priors judged on fold 10 (ΔIG vs runner-up)

| pair | segment | n | net share [CI] | > 0? | pair − pooled [CI] | above pooled? |
|---|---|---|---|---|---|---|
| CD vs NORM | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| NORM vs CD | QRS | 18 | +0.012 [+0.001, +0.023] | holds | -0.006 [-0.017, +0.005] | inconclusive |
| NORM vs STTC | ST | 15 | +0.004 [-0.006, +0.013] | inconclusive | +0.001 [-0.009, +0.010] | inconclusive |
| NORM vs STTC | T | 15 | +0.055 [+0.040, +0.071] | holds | +0.051 [+0.036, +0.067] | holds |
| STTC vs NORM | ST | 21 | +0.007 [+0.000, +0.014] | holds | +0.004 [-0.003, +0.011] | inconclusive |
| STTC vs NORM | T | 21 | -0.015 [-0.025, -0.006] | contradicted | -0.020 [-0.029, -0.011] | contradicted |
| MI vs NORM | ST | – | – | not testable on fold 10 (n < 15) | – | – |
| MI vs NORM | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| NORM vs MI | ST | – | – | not testable on fold 10 (n < 15) | – | – |
| NORM vs MI | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| HYP vs NORM | precordial QRS | 16 | -0.001 [-0.019, +0.016] | inconclusive | -0.007 [-0.025, +0.010] | inconclusive |
| NORM vs HYP | precordial QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| CD vs MI | QRS | 31 | +0.012 [-0.003, +0.028] | inconclusive | -0.007 [-0.021, +0.009] | inconclusive |
| CD vs STTC | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| CD vs HYP | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| HYP vs STTC | precordial QRS | 33 | +0.055 [+0.036, +0.072] | holds | +0.049 [+0.031, +0.066] | holds |
| HYP vs CD | precordial QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| MI vs STTC | QRS | 20 | +0.089 [+0.069, +0.110] | holds | +0.071 [+0.051, +0.090] | holds |

### Fold-9 data-driven expectations judged on fold 10 (ΔIG vs runner-up; net share)

49 expectations: holds 29, inconclusive 19, contradicted 1.

| pair | segment | fold 9 | expected sign | fold 10 (n) | verdict |
|---|---|---|---|---|---|
| NORM vs STTC | TP/baseline | +0.012 [+0.011, +0.014] | + | +0.018 [+0.010, +0.027] (15) | holds |
| NORM vs STTC | PR | +0.004 [+0.003, +0.005] | + | +0.004 [-0.001, +0.009] (15) | inconclusive |
| NORM vs STTC | QRS | +0.046 [+0.042, +0.050] | + | +0.038 [+0.026, +0.049] (15) | holds |
| NORM vs STTC | T | +0.051 [+0.047, +0.056] | + | +0.055 [+0.040, +0.071] (15) | holds |
| NORM vs STTC | unknown | +0.002 [+0.000, +0.005] | + | +0.005 [-0.004, +0.014] (15) | inconclusive |
| NORM vs STTC | precordial QRS | +0.034 [+0.029, +0.038] | + | +0.019 [+0.003, +0.036] (15) | holds |
| NORM vs CD | TP/baseline | +0.004 [+0.003, +0.004] | + | +0.005 [+0.001, +0.010] (18) | holds |
| NORM vs CD | P | -0.003 [-0.004, -0.002] | − | -0.003 [-0.013, +0.008] (18) | inconclusive |
| NORM vs CD | PR | +0.007 [+0.006, +0.008] | + | +0.011 [+0.004, +0.018] (18) | holds |
| NORM vs CD | QRS | +0.020 [+0.016, +0.023] | + | +0.012 [+0.001, +0.023] (18) | holds |
| NORM vs CD | ST | +0.003 [+0.002, +0.005] | + | +0.009 [+0.004, +0.014] (18) | holds |
| NORM vs CD | T | +0.013 [+0.011, +0.014] | + | +0.011 [+0.004, +0.019] (18) | holds |
| NORM vs CD | unknown | -0.002 [-0.004, -0.000] | − | -0.004 [-0.014, +0.006] (18) | inconclusive |
| NORM vs CD | precordial QRS | +0.014 [+0.011, +0.018] | + | +0.008 [-0.007, +0.024] (18) | inconclusive |
| MI vs STTC | P | -0.002 [-0.003, -0.001] | − | +0.002 [-0.002, +0.005] (20) | inconclusive |
| MI vs STTC | PR | -0.006 [-0.008, -0.004] | − | -0.006 [-0.010, -0.002] (20) | holds |
| MI vs STTC | QRS | +0.099 [+0.090, +0.107] | + | +0.089 [+0.069, +0.110] (20) | holds |
| MI vs STTC | T | +0.008 [+0.003, +0.014] | + | +0.012 [-0.006, +0.033] (20) | inconclusive |
| MI vs STTC | precordial QRS | +0.079 [+0.071, +0.086] | + | +0.068 [+0.049, +0.089] (20) | holds |
| MI vs CD | P | -0.002 [-0.004, -0.001] | − | -0.003 [-0.007, +0.000] (21) | inconclusive |
| MI vs CD | PR | -0.006 [-0.009, -0.003] | − | -0.003 [-0.009, +0.003] (21) | inconclusive |
| MI vs CD | QRS | +0.033 [+0.025, +0.042] | + | +0.016 [-0.002, +0.034] (21) | inconclusive |
| MI vs CD | ST | -0.004 [-0.007, -0.001] | − | +0.001 [-0.008, +0.013] (21) | inconclusive |
| MI vs CD | T | -0.009 [-0.012, -0.006] | − | -0.008 [-0.014, -0.002] (21) | holds |
| MI vs CD | unknown | -0.004 [-0.007, -0.000] | − | -0.002 [-0.016, +0.011] (21) | inconclusive |
| MI vs CD | precordial QRS | +0.039 [+0.031, +0.046] | + | +0.023 [+0.008, +0.039] (21) | holds |
| STTC vs NORM | TP/baseline | -0.007 [-0.009, -0.004] | − | -0.010 [-0.016, -0.003] (21) | holds |
| STTC vs NORM | P | +0.002 [+0.000, +0.003] | + | +0.004 [+0.001, +0.008] (21) | holds |
| STTC vs NORM | PR | -0.003 [-0.004, -0.001] | − | -0.007 [-0.011, -0.003] (21) | holds |
| STTC vs NORM | QRS | -0.031 [-0.036, -0.025] | − | -0.050 [-0.063, -0.037] (21) | holds |
| STTC vs NORM | ST | -0.006 [-0.010, -0.002] | − | +0.007 [+0.000, +0.014] (21) | contradicted |
| STTC vs NORM | T | -0.012 [-0.017, -0.007] | − | -0.015 [-0.025, -0.006] (21) | holds |
| STTC vs NORM | precordial QRS | -0.029 [-0.036, -0.022] | − | -0.039 [-0.054, -0.024] (21) | holds |
| STTC vs MI | P | +0.002 [+0.000, +0.003] | + | +0.002 [-0.000, +0.004] (17) | inconclusive |
| STTC vs MI | PR | +0.008 [+0.006, +0.010] | + | +0.007 [+0.000, +0.014] (17) | holds |
| STTC vs MI | QRS | -0.054 [-0.061, -0.047] | − | -0.059 [-0.084, -0.034] (17) | holds |
| STTC vs MI | ST | +0.004 [+0.001, +0.007] | + | +0.006 [-0.001, +0.016] (17) | inconclusive |
| STTC vs MI | precordial QRS | -0.060 [-0.067, -0.052] | − | -0.071 [-0.093, -0.049] (17) | holds |
| STTC vs HYP | TP/baseline | -0.004 [-0.007, -0.001] | − | -0.003 [-0.010, +0.003] (19) | inconclusive |
| STTC vs HYP | P | -0.008 [-0.010, -0.006] | − | -0.006 [-0.009, -0.003] (19) | holds |
| STTC vs HYP | QRS | -0.066 [-0.075, -0.057] | − | -0.073 [-0.100, -0.050] (19) | holds |
| STTC vs HYP | ST | -0.011 [-0.014, -0.007] | − | -0.011 [-0.022, -0.001] (19) | holds |
| STTC vs HYP | T | -0.004 [-0.007, -0.001] | − | -0.003 [-0.008, +0.002] (19) | inconclusive |
| STTC vs HYP | precordial QRS | -0.038 [-0.047, -0.029] | − | -0.048 [-0.071, -0.026] (19) | holds |
| CD vs MI | TP/baseline | +0.005 [+0.003, +0.007] | + | +0.002 [-0.001, +0.005] (31) | inconclusive |
| CD vs MI | P | +0.003 [+0.002, +0.004] | + | +0.002 [+0.000, +0.004] (31) | holds |
| CD vs MI | PR | +0.004 [+0.003, +0.006] | + | +0.005 [+0.002, +0.009] (31) | holds |
| CD vs MI | QRS | +0.015 [+0.009, +0.022] | + | +0.012 [-0.003, +0.028] (31) | inconclusive |
| CD vs MI | T | +0.011 [+0.007, +0.014] | + | +0.006 [-0.000, +0.012] (31) | inconclusive |

### Fold-9 data-driven expectations judged on fold 10 (ΔIG vs runner-up; pair − pooled)

48 expectations: holds 25, inconclusive 23, contradicted 0.

| pair | segment | fold 9 | expected sign | fold 10 (n) | verdict |
|---|---|---|---|---|---|
| NORM vs STTC | TP/baseline | +0.011 [+0.010, +0.013] | + | +0.017 [+0.008, +0.025] (15) | holds |
| NORM vs STTC | P | -0.001 [-0.002, -0.000] | − | -0.002 [-0.006, +0.003] (15) | inconclusive |
| NORM vs STTC | PR | +0.004 [+0.003, +0.005] | + | +0.003 [-0.002, +0.008] (15) | inconclusive |
| NORM vs STTC | QRS | +0.021 [+0.017, +0.025] | + | +0.019 [+0.008, +0.031] (15) | holds |
| NORM vs STTC | T | +0.046 [+0.042, +0.051] | + | +0.051 [+0.036, +0.067] (15) | holds |
| NORM vs STTC | precordial QRS | +0.017 [+0.013, +0.021] | + | +0.013 [-0.003, +0.032] (15) | inconclusive |
| NORM vs CD | TP/baseline | +0.003 [+0.002, +0.003] | + | +0.004 [-0.001, +0.008] (18) | inconclusive |
| NORM vs CD | P | -0.004 [-0.005, -0.003] | − | -0.004 [-0.014, +0.006] (18) | inconclusive |
| NORM vs CD | PR | +0.007 [+0.006, +0.009] | + | +0.010 [+0.003, +0.017] (18) | holds |
| NORM vs CD | QRS | -0.005 [-0.009, -0.002] | − | -0.006 [-0.017, +0.005] (18) | inconclusive |
| NORM vs CD | ST | +0.003 [+0.002, +0.005] | + | +0.006 [+0.002, +0.011] (18) | holds |
| NORM vs CD | T | +0.008 [+0.006, +0.010] | + | +0.006 [-0.001, +0.014] (18) | inconclusive |
| NORM vs CD | unknown | -0.004 [-0.006, -0.002] | − | -0.007 [-0.017, +0.004] (18) | inconclusive |
| MI vs STTC | P | -0.003 [-0.004, -0.002] | − | +0.000 [-0.003, +0.004] (20) | inconclusive |
| MI vs STTC | PR | -0.006 [-0.008, -0.004] | − | -0.007 [-0.011, -0.003] (20) | holds |
| MI vs STTC | QRS | +0.074 [+0.065, +0.083] | + | +0.071 [+0.051, +0.090] (20) | holds |
| MI vs STTC | precordial QRS | +0.063 [+0.055, +0.070] | + | +0.061 [+0.042, +0.081] (20) | holds |
| MI vs CD | TP/baseline | -0.004 [-0.008, -0.000] | − | +0.001 [-0.005, +0.009] (21) | inconclusive |
| MI vs CD | P | -0.003 [-0.005, -0.002] | − | -0.004 [-0.009, -0.001] (21) | holds |
| MI vs CD | PR | -0.006 [-0.009, -0.003] | − | -0.004 [-0.010, +0.002] (21) | inconclusive |
| MI vs CD | ST | -0.004 [-0.007, -0.001] | − | -0.001 [-0.011, +0.010] (21) | inconclusive |
| MI vs CD | T | -0.014 [-0.017, -0.010] | − | -0.012 [-0.019, -0.007] (21) | holds |
| MI vs CD | unknown | -0.005 [-0.009, -0.002] | − | -0.004 [-0.018, +0.009] (21) | inconclusive |
| MI vs CD | precordial QRS | +0.022 [+0.014, +0.030] | + | +0.017 [+0.001, +0.033] (21) | holds |
| STTC vs NORM | TP/baseline | -0.008 [-0.010, -0.005] | − | -0.011 [-0.017, -0.005] (21) | holds |
| STTC vs NORM | PR | -0.002 [-0.004, -0.001] | − | -0.008 [-0.012, -0.004] (21) | holds |
| STTC vs NORM | QRS | -0.056 [-0.062, -0.050] | − | -0.068 [-0.082, -0.056] (21) | holds |
| STTC vs NORM | ST | -0.006 [-0.009, -0.002] | − | +0.004 [-0.003, +0.011] (21) | inconclusive |
| STTC vs NORM | T | -0.017 [-0.021, -0.012] | − | -0.020 [-0.029, -0.011] (21) | holds |
| STTC vs NORM | precordial QRS | -0.045 [-0.052, -0.038] | − | -0.045 [-0.059, -0.030] (21) | holds |
| STTC vs MI | PR | +0.008 [+0.006, +0.010] | + | +0.006 [-0.001, +0.013] (17) | inconclusive |
| STTC vs MI | QRS | -0.079 [-0.086, -0.073] | − | -0.077 [-0.102, -0.052] (17) | holds |
| STTC vs MI | ST | +0.004 [+0.001, +0.007] | + | +0.004 [-0.005, +0.012] (17) | inconclusive |
| STTC vs MI | T | -0.004 [-0.007, -0.000] | − | +0.005 [-0.001, +0.013] (17) | inconclusive |
| STTC vs MI | unknown | -0.003 [-0.006, -0.000] | − | -0.003 [-0.008, +0.003] (17) | inconclusive |
| STTC vs MI | precordial QRS | -0.076 [-0.083, -0.069] | − | -0.078 [-0.099, -0.057] (17) | holds |
| STTC vs HYP | TP/baseline | -0.005 [-0.008, -0.002] | − | -0.004 [-0.011, +0.002] (19) | inconclusive |
| STTC vs HYP | P | -0.008 [-0.010, -0.006] | − | -0.007 [-0.010, -0.004] (19) | holds |
| STTC vs HYP | QRS | -0.091 [-0.100, -0.082] | − | -0.092 [-0.118, -0.067] (19) | holds |
| STTC vs HYP | ST | -0.011 [-0.014, -0.007] | − | -0.014 [-0.025, -0.003] (19) | holds |
| STTC vs HYP | T | -0.008 [-0.011, -0.005] | − | -0.008 [-0.013, -0.003] (19) | holds |
| STTC vs HYP | precordial QRS | -0.055 [-0.063, -0.046] | − | -0.054 [-0.077, -0.033] (19) | holds |
| CD vs MI | TP/baseline | +0.004 [+0.002, +0.006] | + | +0.001 [-0.003, +0.004] (31) | inconclusive |
| CD vs MI | P | +0.002 [+0.001, +0.004] | + | +0.001 [-0.001, +0.002] (31) | inconclusive |
| CD vs MI | PR | +0.004 [+0.003, +0.006] | + | +0.005 [+0.001, +0.008] (31) | holds |
| CD vs MI | QRS | -0.010 [-0.016, -0.004] | − | -0.007 [-0.021, +0.009] (31) | inconclusive |
| CD vs MI | T | +0.006 [+0.003, +0.009] | + | +0.001 [-0.005, +0.007] (31) | inconclusive |
| CD vs MI | precordial QRS | -0.019 [-0.025, -0.013] | − | -0.019 [-0.032, -0.006] (31) | holds |

### Clinical priors judged on fold 10 (confusable variant, runner-up < 0.1)

| pair | segment | n | net share [CI] | > 0? | pair − pooled [CI] | above pooled? |
|---|---|---|---|---|---|---|
| CD vs NORM | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| NORM vs CD | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| NORM vs STTC | ST | – | – | not testable on fold 10 (n < 15) | – | – |
| NORM vs STTC | T | – | – | not testable on fold 10 (n < 15) | – | – |
| STTC vs NORM | ST | – | – | not testable on fold 10 (n < 15) | – | – |
| STTC vs NORM | T | – | – | not testable on fold 10 (n < 15) | – | – |
| MI vs NORM | ST | – | – | not testable on fold 10 (n < 15) | – | – |
| MI vs NORM | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| NORM vs MI | ST | 35 | -0.002 [-0.006, +0.002] | inconclusive | -0.003 [-0.006, +0.001] | inconclusive |
| NORM vs MI | QRS | 35 | +0.030 [+0.018, +0.041] | holds | +0.001 [-0.010, +0.013] | inconclusive |
| HYP vs NORM | precordial QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| NORM vs HYP | precordial QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| CD vs MI | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| CD vs STTC | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| CD vs HYP | QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| HYP vs STTC | precordial QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| HYP vs CD | precordial QRS | – | – | not testable on fold 10 (n < 15) | – | – |
| MI vs STTC | QRS | – | – | not testable on fold 10 (n < 15) | – | – |

### Fold-9 data-driven expectations judged on fold 10 (confusable variant, runner-up < 0.1; net share)

7 expectations: holds 5, inconclusive 2, contradicted 0.

| pair | segment | fold 9 | expected sign | fold 10 (n) | verdict |
|---|---|---|---|---|---|
| NORM vs MI | TP/baseline | +0.008 [+0.008, +0.009] | + | +0.010 [+0.006, +0.015] (35) | holds |
| NORM vs MI | P | +0.005 [+0.004, +0.005] | + | +0.006 [+0.001, +0.014] (35) | holds |
| NORM vs MI | PR | +0.013 [+0.012, +0.014] | + | +0.014 [+0.010, +0.018] (35) | holds |
| NORM vs MI | QRS | +0.034 [+0.031, +0.036] | + | +0.030 [+0.018, +0.041] (35) | holds |
| NORM vs MI | ST | -0.006 [-0.007, -0.004] | − | -0.002 [-0.006, +0.002] (35) | inconclusive |
| NORM vs MI | T | +0.028 [+0.026, +0.029] | + | +0.029 [+0.024, +0.036] (35) | holds |
| NORM vs MI | precordial QRS | +0.008 [+0.004, +0.012] | + | -0.001 [-0.016, +0.013] (35) | inconclusive |

### Fold-9 data-driven expectations judged on fold 10 (confusable variant, runner-up < 0.1; pair − pooled)

7 expectations: holds 2, inconclusive 5, contradicted 0.

| pair | segment | fold 9 | expected sign | fold 10 (n) | verdict |
|---|---|---|---|---|---|
| NORM vs MI | TP/baseline | +0.006 [+0.005, +0.006] | + | +0.004 [-0.001, +0.008] (35) | inconclusive |
| NORM vs MI | P | +0.001 [+0.001, +0.002] | + | +0.002 [-0.003, +0.010] (35) | inconclusive |
| NORM vs MI | PR | +0.009 [+0.008, +0.010] | + | +0.009 [+0.005, +0.013] (35) | holds |
| NORM vs MI | ST | -0.005 [-0.006, -0.004] | − | -0.003 [-0.006, +0.001] (35) | inconclusive |
| NORM vs MI | T | +0.019 [+0.017, +0.020] | + | +0.024 [+0.018, +0.030] (35) | holds |
| NORM vs MI | unknown | -0.003 [-0.004, -0.002] | − | +0.004 [-0.002, +0.010] (35) | inconclusive |
| NORM vs MI | precordial QRS | -0.007 [-0.011, -0.004] | − | +0.008 [-0.006, +0.023] (35) | inconclusive |
