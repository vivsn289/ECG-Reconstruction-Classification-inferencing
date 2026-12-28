# Hallucination evaluation: results (halluc)

60 fold-10 records present in all of A, B, C, C2, D, E; 95% CIs: percentile bootstrap over records (5000 resamples, seed 0); rates are ratios of sums over records.

| metric | A unconstrained | B grounded | C grounded + verifier filter | C2 grounded + content-check filter (secondary) | D grounded, no measured features | E grounded, no retrieved cases |
|---|---|---|---|---|---|---|
| unsupported rate vs PTB-XL+ reference (waveform claims) | 68.4% [47.6, 90.9] | 18.9% [9.1, 31.9] | n/a | 21.4% [10.6, 36.2] | n/a | 31.7% [18.8, 46.2] |
| unsupported rate vs our evidence (features, ΔIG cells, calibrated calls) | 23.0% [14.5, 31.9] | 8.5% [5.0, 12.4] | 0.0% [0.0, 0.0] | 5.5% [2.6, 8.8] | 11.1% [7.7, 14.6] | 9.6% [6.6, 13.0] |
| unsupported rate vs true labels (diagnosis claims) | 35.7% [11.1, 62.5] | 37.5% [11.1, 64.7] | n/a | 40.0% [11.8, 69.2] | 50.0% [25.0, 76.9] | 61.3% [42.4, 78.6] |
| record-specific claims / report | 1.80 [1.60, 2.00] | 16.60 [15.13, 18.10] | 0.72 [0.25, 1.37] | 15.70 [14.20, 17.20] | 11.82 [10.83, 12.80] | 13.48 [11.85, 15.25] |
| general claims / report (not scored) | 1.22 [0.97, 1.48] | 6.55 [5.78, 7.37] | 1.82 [1.28, 2.40] | 6.47 [5.68, 7.28] | 11.22 [9.75, 12.87] | 3.55 [3.13, 3.97] |
| unsupported vs reference / report | 0.22 [0.12, 0.33] | 0.30 [0.13, 0.50] | 0.00 [0.00, 0.00] | 0.30 [0.13, 0.50] | 0.00 [0.00, 0.00] | 0.43 [0.25, 0.65] |
| unsupported vs our evidence / report | 0.33 [0.20, 0.48] | 0.73 [0.43, 1.07] | 0.00 [0.00, 0.00] | 0.45 [0.22, 0.73] | 0.63 [0.43, 0.85] | 0.77 [0.53, 1.00] |
| unverifiable record-specific claims / report | 0.33 [0.22, 0.45] | 7.97 [6.67, 9.25] | 0.38 [0.15, 0.70] | 7.57 [6.25, 8.90] | 6.10 [5.07, 7.22] | 5.53 [4.22, 6.92] |
| format failures / report (missing or invalid tags) | 0.00 [0.00, 0.00] | 11.95 [10.87, 12.95] | 0.18 [0.10, 0.28] | 11.63 [10.58, 12.63] | 9.38 [8.60, 10.17] | 9.15 [8.03, 10.30] |

Denominators (claims judged supported or unsupported, summed over records):

| source | A | B | C | C2 | D | E |
|---|---|---|---|---|---|---|
| reference | 13/19 | 18/95 | 0/0 | 18/84 | 0/0 | 26/82 |
| our_evidence | 20/87 | 44/518 | 0/20 | 27/488 | 38/343 | 46/477 |
| truth | 5/14 | 6/16 | 0/0 | 6/15 | 12/24 | 19/31 |

## Paired differences (first minus second), 95% CI

| comparison | metric | difference [95% CI] |
|---|---|---|
| A − B | unsupported rate vs PTB-XL+ reference (waveform claims) | +49.5 pp [+23.5, +74.9] |
| A − B | unsupported rate vs our evidence (features, ΔIG cells, calibrated calls) | +14.5 pp [+5.3, +24.0] |
| A − B | unsupported vs reference / report | -0.08 [-0.32, +0.12] |
| A − B | unsupported vs our evidence / report | -0.40 [-0.77, -0.07] |
| A − B | record-specific claims / report | -14.80 [-16.32, -13.32] |
| B − C | unsupported rate vs PTB-XL+ reference (waveform claims) | +nan pp [+nan, +nan] |
| B − C | unsupported rate vs our evidence (features, ΔIG cells, calibrated calls) | +8.5 pp [+5.0, +12.4] |
| B − C | unsupported vs reference / report | +0.30 [+0.13, +0.50] |
| B − C | unsupported vs our evidence / report | +0.73 [+0.43, +1.07] |
| B − C | record-specific claims / report | +15.88 [+14.40, +17.42] |
| B − C2 | unsupported rate vs PTB-XL+ reference (waveform claims) | -2.5 pp [-7.6, +0.0] |
| B − C2 | unsupported rate vs our evidence (features, ΔIG cells, calibrated calls) | +3.0 pp [+1.1, +5.4] |
| B − C2 | unsupported vs reference / report | +0.00 [+0.00, +0.00] |
| B − C2 | unsupported vs our evidence / report | +0.28 [+0.12, +0.48] |
| B − C2 | record-specific claims / report | +0.90 [+0.27, +1.82] |
| B − D | unsupported rate vs PTB-XL+ reference (waveform claims) | +nan pp [+nan, +nan] |
| B − D | unsupported rate vs our evidence (features, ΔIG cells, calibrated calls) | -2.6 pp [-7.1, +2.2] |
| B − D | unsupported vs reference / report | +0.30 [+0.13, +0.50] |
| B − D | unsupported vs our evidence / report | +0.10 [-0.23, +0.48] |
| B − D | record-specific claims / report | +4.78 [+2.92, +6.65] |
| B − E | unsupported rate vs PTB-XL+ reference (waveform claims) | -12.8 pp [-28.0, +3.5] |
| B − E | unsupported rate vs our evidence (features, ΔIG cells, calibrated calls) | -1.1 pp [-5.1, +3.0] |
| B − E | unsupported vs reference / report | -0.13 [-0.38, +0.12] |
| B − E | unsupported vs our evidence / report | -0.03 [-0.38, +0.33] |
| B − E | record-specific claims / report | +3.12 [+0.92, +5.25] |

## Unsupported vs reference, by finding kind (claims)

| kind | A | B | C | C2 | D | E |
|---|---|---|---|---|---|---|
| st_elevation | 10/13 | 3/12 | 0/0 | 3/10 | 0/0 | 19/27 |
| st_depression | 0/0 | 2/21 | 0/0 | 2/19 | 0/0 | 3/14 |
| st_change | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| t_inversion | 3/4 | 5/17 | 0/0 | 5/17 | 0/0 | 0/11 |
| t_flat | 0/0 | 6/31 | 0/0 | 6/24 | 0/0 | 3/23 |
| qrs_prolonged | 0/1 | 1/6 | 0/0 | 1/6 | 0/0 | 1/6 |
| lvh_voltage | 0/0 | 1/12 | 0/0 | 1/12 | 0/0 | 0/3 |
| q_waves | 2/4 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

## Examples

Unsupported claims in B removed by the verifier (caught): 52; unsupported claims kept in C (missed): 0.

### Caught (first 3 by record id)

- **526** "Lead V4, QRS complex: pushed the model towards STTC over MI (signed share -0.014)."
  - judge: attribution : {'evidence': 'unsupported'}; note: V4 QRS -0.014
- **526** "Model predicted STTC (0.95) contrasted with HYP."
  - judge: diagnosis STTC: {'evidence': 'unsupported'}; evidence_note: p(STTC)=0.69 vs stated 0.95; STTC called positive | diagnosis HYP: {'evidence': 'unsupported'}; evidence_note: HYP not called positive
- **526** "The total net ΔIG is -0.045, and 0 cell(s) support STTC."
  - judge: diagnosis STTC: {'evidence': 'supported', 'truth': 'unsupported'}; evidence_note: STTC called positive; truth_note: true labels ['MI']

### Missed (first 2 by record id)

