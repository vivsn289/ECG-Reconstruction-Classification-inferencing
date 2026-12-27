# Faithfulness of ΔIG — fold 9 (development, subset D)

150 records; protocol: results_term/faithfulness/PROTOCOL.md. Model bce_full_seed42 with the frozen Platt calibration; IG 256 steps (midpoint rule). Cells: 12 leads × 7 segment types (TP, P, PR, QRS, ST, T, unknown). CIs: 95% percentile bootstrap over records, stratified by predicted class, 2000 resamples.

## Subset

Quota per predicted class: {'NORM': 30, 'MI': 30, 'STTC': 30, 'CD': 30, 'HYP': 30}. Fold 9: 2146 records, delineation {'ok': 1943, 'partial': 194, 'failed': 9}; failed (excluded) by predicted class: {'NORM': 0, 'MI': 5, 'STTC': 0, 'CD': 4, 'HYP': 0}. Subset quality: ok 136, partial 14.

IG completeness (relative gap |ΣIG − Δlogit| / |Δlogit|, default baseline): pred_rel_gap: median 1.5%, IQR 0.5–3.8%; ru_rel_gap: median 2.4%, IQR 0.8–6.0%; dig_rel_gap: median 2.6%, IQR 0.9–6.8%

## Deletion / insertion AUC

Cells ranked by each method's own cell scores (signed methods: net signed sum, highest first; amplitude: Σ|x − b|; random: random order). x-axis: fraction of the 12 000 input samples replaced/restored. AUC in logit units.

### Common target: logit margin (pred − runner-up)

**deletion, replacement = channel mean** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -2.55 [-3.02, -2.07] | – | – |
| ΔIG (positive-part ranking) | -0.48 [-0.90, -0.07] | 2.07 [1.65, 2.50] ✓ | 77% |
| IG (pred) | -1.63 [-2.12, -1.17] | 0.92 [0.66, 1.18] ✓ | 76% |
| Grad×Input | -0.95 [-1.42, -0.46] | 1.60 [1.21, 1.97] ✓ | 81% |
| Amplitude \|x−b\| | 0.47 [0.02, 0.89] | 3.01 [2.55, 3.47] ✓ | 83% |
| Random (mean of 5) | 1.37 [1.03, 1.71] | 3.92 [3.56, 4.27] ✓ | 95% |
| ΔIG vs confusable | -1.24 [-1.77, -0.76] | 1.30 [0.97, 1.64] ✓ | 53% |

**insertion, replacement = channel mean** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 4.85 [4.42, 5.28] | – | – |
| ΔIG (positive-part ranking) | 3.76 [3.38, 4.15] | 1.09 [0.76, 1.43] ✓ | 75% |
| IG (pred) | 4.26 [3.83, 4.69] | 0.59 [0.36, 0.82] ✓ | 70% |
| Grad×Input | 3.87 [3.42, 4.32] | 0.98 [0.62, 1.32] ✓ | 69% |
| Amplitude \|x−b\| | 2.41 [2.02, 2.79] | 2.45 [2.12, 2.78] ✓ | 87% |
| Random (mean of 5) | 1.33 [1.00, 1.66] | 3.52 [3.21, 3.82] ✓ | 95% |
| ΔIG vs confusable | 3.83 [3.38, 4.27] | 1.02 [0.73, 1.29] ✓ | 57% |

**deletion, replacement = Gaussian blur** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -1.57 [-2.07, -1.09] | – | – |
| ΔIG (positive-part ranking) | 0.38 [-0.04, 0.80] | 1.95 [1.55, 2.35] ✓ | 74% |
| IG (pred) | -0.92 [-1.39, -0.43] | 0.65 [0.43, 0.86] ✓ | 72% |
| Grad×Input | -0.53 [-1.01, -0.07] | 1.04 [0.69, 1.40] ✓ | 66% |
| Amplitude \|x−b\| | 1.15 [0.77, 1.52] | 2.72 [2.33, 3.13] ✓ | 86% |
| Random (mean of 5) | 1.63 [1.30, 1.96] | 3.20 [2.86, 3.57] ✓ | 93% |
| ΔIG vs confusable | -0.62 [-1.11, -0.14] | 0.95 [0.71, 1.21] ✓ | 66% |

**insertion, replacement = Gaussian blur** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 4.25 [3.83, 4.65] | – | – |
| ΔIG (positive-part ranking) | 3.53 [3.19, 3.85] | 0.72 [0.40, 1.04] ✓ | 63% |
| IG (pred) | 3.85 [3.41, 4.26] | 0.40 [0.19, 0.62] ✓ | 65% |
| Grad×Input | 3.79 [3.39, 4.20] | 0.45 [0.10, 0.79] ✓ | 58% |
| Amplitude \|x−b\| | 2.52 [2.17, 2.87] | 1.73 [1.43, 2.03] ✓ | 83% |
| Random (mean of 5) | 1.59 [1.26, 1.93] | 2.66 [2.35, 2.98] ✓ | 88% |
| ΔIG vs confusable | 3.59 [3.17, 3.98] | 0.66 [0.43, 0.88] ✓ | 67% |

✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.

### Target: logit of the predicted class

**deletion, replacement = channel mean** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -0.74 [-1.04, -0.43] | – | – |
| ΔIG (positive-part ranking) | -0.60 [-0.82, -0.37] | 0.14 [-0.15, 0.41] | 57% |
| IG (pred) | -1.16 [-1.45, -0.86] | -0.42 [-0.60, -0.24] ✗ | 33% |
| Grad×Input | -0.22 [-0.52, 0.08] | 0.51 [0.26, 0.77] ✓ | 65% |
| Amplitude \|x−b\| | 0.06 [-0.14, 0.27] | 0.79 [0.51, 1.07] ✓ | 71% |
| Random (mean of 5) | 1.30 [1.12, 1.50] | 2.04 [1.82, 2.26] ✓ | 90% |
| ΔIG vs confusable | -0.90 [-1.17, -0.62] | -0.17 [-0.37, 0.02] | 30% |

**insertion, replacement = channel mean** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 3.14 [2.92, 3.37] | – | – |
| ΔIG (positive-part ranking) | 3.36 [3.15, 3.58] | -0.22 [-0.43, -0.03] ✗ | 48% |
| IG (pred) | 3.64 [3.44, 3.84] | -0.50 [-0.67, -0.33] ✗ | 29% |
| Grad×Input | 3.19 [2.97, 3.40] | -0.05 [-0.27, 0.19] | 51% |
| Amplitude \|x−b\| | 2.55 [2.31, 2.77] | 0.59 [0.37, 0.79] ✓ | 68% |
| Random (mean of 5) | 1.29 [1.11, 1.48] | 1.85 [1.66, 2.05] ✓ | 88% |
| ΔIG vs confusable | 3.35 [3.13, 3.58] | -0.21 [-0.37, -0.06] ✗ | 27% |

**deletion, replacement = Gaussian blur** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 0.03 [-0.29, 0.37] | – | – |
| ΔIG (positive-part ranking) | 0.34 [0.06, 0.63] | 0.31 [0.02, 0.59] ✓ | 60% |
| IG (pred) | -0.24 [-0.56, 0.08] | -0.27 [-0.43, -0.11] ✗ | 36% |
| Grad×Input | 0.42 [0.10, 0.73] | 0.39 [0.15, 0.64] ✓ | 59% |
| Amplitude \|x−b\| | 0.90 [0.66, 1.15] | 0.87 [0.59, 1.16] ✓ | 69% |
| Random (mean of 5) | 1.77 [1.54, 1.99] | 1.73 [1.52, 1.96] ✓ | 87% |
| ΔIG vs confusable | -0.08 [-0.38, 0.23] | -0.11 [-0.28, 0.04] | 43% |

**insertion, replacement = Gaussian blur** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 3.20 [2.98, 3.43] | – | – |
| ΔIG (positive-part ranking) | 3.47 [3.28, 3.68] | -0.27 [-0.45, -0.10] ✗ | 43% |
| IG (pred) | 3.53 [3.31, 3.77] | -0.33 [-0.49, -0.18] ✗ | 33% |
| Grad×Input | 3.34 [3.13, 3.57] | -0.14 [-0.38, 0.08] | 47% |
| Amplitude \|x−b\| | 2.87 [2.66, 3.08] | 0.33 [0.14, 0.52] ✓ | 62% |
| Random (mean of 5) | 1.74 [1.53, 1.97] | 1.46 [1.26, 1.65] ✓ | 87% |
| ΔIG vs confusable | 3.37 [3.14, 3.61] | -0.18 [-0.32, -0.04] ✗ | 40% |

✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.

### Target: logit margin (pred − confusable class)

**deletion, replacement = channel mean** (AUC lower is better; advantage = ΔIG vs confusable better by, positive favours ΔIG vs confusable)

| method | mean AUC [95% CI] | advantage of ΔIG vs confusable [95% CI] | records where ΔIG vs confusable better |
|---|---|---|---|
| ΔIG vs confusable | -1.49 [-1.96, -1.00] | – | – |
| ΔIG | -0.06 [-0.61, 0.51] | 1.43 [1.08, 1.82] ✓ | 53% |
| IG (pred) | -0.54 [-1.01, -0.08] | 0.95 [0.65, 1.24] ✓ | 69% |
| Amplitude \|x−b\| | 1.58 [1.27, 1.88] | 3.07 [2.63, 3.49] ✓ | 82% |
| Random (mean of 5) | 2.99 [2.64, 3.32] | 4.48 [4.17, 4.79] ✓ | 96% |

**insertion, replacement = channel mean** (AUC higher is better; advantage = ΔIG vs confusable better by, positive favours ΔIG vs confusable)

| method | mean AUC [95% CI] | advantage of ΔIG vs confusable [95% CI] | records where ΔIG vs confusable better |
|---|---|---|---|
| ΔIG vs confusable | 6.51 [6.12, 6.91] | – | – |
| ΔIG | 5.29 [4.92, 5.68] | 1.22 [0.89, 1.56] ✓ | 55% |
| IG (pred) | 5.85 [5.51, 6.21] | 0.66 [0.41, 0.92] ✓ | 72% |
| Amplitude \|x−b\| | 4.49 [4.06, 4.93] | 2.02 [1.65, 2.35] ✓ | 82% |
| Random (mean of 5) | 2.84 [2.53, 3.16] | 3.67 [3.35, 3.99] ✓ | 94% |

**deletion, replacement = Gaussian blur** (AUC lower is better; advantage = ΔIG vs confusable better by, positive favours ΔIG vs confusable)

| method | mean AUC [95% CI] | advantage of ΔIG vs confusable [95% CI] | records where ΔIG vs confusable better |
|---|---|---|---|
| ΔIG vs confusable | -0.39 [-0.93, 0.14] | – | – |
| ΔIG | 0.81 [0.21, 1.40] | 1.20 [0.87, 1.54] ✓ | 71% |
| IG (pred) | 0.31 [-0.26, 0.86] | 0.70 [0.39, 1.03] ✓ | 69% |
| Amplitude \|x−b\| | 2.55 [2.14, 2.96] | 2.94 [2.53, 3.33] ✓ | 84% |
| Random (mean of 5) | 3.35 [2.95, 3.75] | 3.74 [3.41, 4.07] ✓ | 91% |

**insertion, replacement = Gaussian blur** (AUC higher is better; advantage = ΔIG vs confusable better by, positive favours ΔIG vs confusable)

| method | mean AUC [95% CI] | advantage of ΔIG vs confusable [95% CI] | records where ΔIG vs confusable better |
|---|---|---|---|
| ΔIG vs confusable | 6.08 [5.65, 6.51] | – | – |
| ΔIG | 5.18 [4.79, 5.57] | 0.90 [0.59, 1.22] ✓ | 70% |
| IG (pred) | 5.57 [5.15, 5.99] | 0.51 [0.29, 0.72] ✓ | 68% |
| Amplitude \|x−b\| | 4.81 [4.40, 5.23] | 1.27 [0.91, 1.62] ✓ | 75% |
| Random (mean of 5) | 3.25 [2.86, 3.64] | 2.83 [2.47, 3.19] ✓ | 87% |

✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.

### Secondary x-axis: fraction of CELLS (each cell one step), common target margin

**deletion, replacement = channel mean** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -2.51 [-2.98, -2.05] | – | – |
| ΔIG (positive-part ranking) | -0.50 [-0.93, -0.10] | 2.01 [1.59, 2.44] ✓ | 77% |
| IG (pred) | -1.63 [-2.12, -1.17] | 0.88 [0.63, 1.15] ✓ | 77% |
| Grad×Input | -0.98 [-1.46, -0.49] | 1.53 [1.15, 1.91] ✓ | 80% |
| Amplitude \|x−b\| | 0.27 [-0.16, 0.69] | 2.79 [2.30, 3.26] ✓ | 80% |
| Random (mean of 5) | 1.36 [1.02, 1.69] | 3.87 [3.52, 4.21] ✓ | 96% |
| ΔIG vs confusable | -1.22 [-1.75, -0.73] | 1.29 [0.97, 1.63] ✓ | 54% |

**insertion, replacement = channel mean** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 4.85 [4.42, 5.27] | – | – |
| ΔIG (positive-part ranking) | 3.73 [3.36, 4.10] | 1.12 [0.81, 1.46] ✓ | 74% |
| IG (pred) | 4.26 [3.84, 4.69] | 0.59 [0.37, 0.82] ✓ | 72% |
| Grad×Input | 3.91 [3.46, 4.36] | 0.94 [0.58, 1.29] ✓ | 70% |
| Amplitude \|x−b\| | 2.55 [2.19, 2.92] | 2.30 [1.97, 2.65] ✓ | 85% |
| Random (mean of 5) | 1.34 [1.01, 1.67] | 3.51 [3.20, 3.81] ✓ | 95% |
| ΔIG vs confusable | 3.82 [3.36, 4.24] | 1.04 [0.75, 1.30] ✓ | 57% |

**deletion, replacement = Gaussian blur** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -1.54 [-2.04, -1.07] | – | – |
| ΔIG (positive-part ranking) | 0.36 [-0.07, 0.78] | 1.90 [1.49, 2.31] ✓ | 72% |
| IG (pred) | -0.93 [-1.41, -0.44] | 0.61 [0.40, 0.82] ✓ | 71% |
| Grad×Input | -0.56 [-1.06, -0.08] | 0.99 [0.64, 1.34] ✓ | 66% |
| Amplitude \|x−b\| | 1.03 [0.66, 1.43] | 2.58 [2.18, 3.02] ✓ | 81% |
| Random (mean of 5) | 1.63 [1.29, 1.96] | 3.17 [2.84, 3.53] ✓ | 92% |
| ΔIG vs confusable | -0.61 [-1.10, -0.13] | 0.94 [0.69, 1.19] ✓ | 65% |

**insertion, replacement = Gaussian blur** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 4.25 [3.83, 4.65] | – | – |
| ΔIG (positive-part ranking) | 3.52 [3.18, 3.85] | 0.73 [0.41, 1.05] ✓ | 65% |
| IG (pred) | 3.84 [3.42, 4.25] | 0.40 [0.20, 0.61] ✓ | 66% |
| Grad×Input | 3.81 [3.41, 4.21] | 0.44 [0.08, 0.78] ✓ | 59% |
| Amplitude \|x−b\| | 2.64 [2.31, 2.97] | 1.61 [1.30, 1.92] ✓ | 79% |
| Random (mean of 5) | 1.59 [1.26, 1.93] | 2.66 [2.35, 2.97] ✓ | 89% |
| ΔIG vs confusable | 3.58 [3.16, 3.97] | 0.67 [0.45, 0.88] ✓ | 66% |

✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.

![curves](curves.png)

## Model-randomization sanity check (cascade, head → input)

Spearman ρ between trained-model and randomized-model cell attributions (median [IQR] over records). Same target classes as the trained model. Amplitude does not use the model (ρ = 1 by construction); random is ρ between two independent random cell scorings.

**|attribution| per cell**

| stage | ΔIG | IG (pred) | Grad×Input | Amplitude (model-free) | Random reference |
|---|---|---|---|---|---|
| trained | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| +classifier | 0.96 [0.93, 0.97] | 0.95 [0.93, 0.96] | 0.94 [0.89, 0.96] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +transformer.layers.1 | 0.95 [0.93, 0.97] | 0.95 [0.93, 0.97] | 0.94 [0.90, 0.96] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +transformer.layers.0 | 0.70 [0.61, 0.81] | 0.72 [0.62, 0.83] | 0.79 [0.71, 0.87] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +backbone.stage4 | 0.69 [0.60, 0.81] | 0.71 [0.59, 0.81] | 0.78 [0.68, 0.86] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +backbone.stage3 | 0.72 [0.61, 0.82] | 0.73 [0.62, 0.82] | 0.76 [0.69, 0.85] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +backbone.stage2 | 0.69 [0.58, 0.78] | 0.71 [0.59, 0.80] | 0.74 [0.63, 0.81] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +backbone.stage1 | 0.75 [0.67, 0.82] | 0.76 [0.68, 0.84] | 0.74 [0.66, 0.83] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |

**signed attribution per cell**

| stage | ΔIG | IG (pred) | Grad×Input | Amplitude (model-free) | Random reference |
|---|---|---|---|---|---|
| trained | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| +classifier | -0.04 [-0.29, 0.30] | 0.04 [-0.13, 0.24] | -0.11 [-0.31, 0.16] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +transformer.layers.1 | -0.06 [-0.30, 0.30] | 0.05 [-0.14, 0.22] | -0.04 [-0.32, 0.17] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +transformer.layers.0 | 0.03 [-0.06, 0.13] | 0.06 [-0.05, 0.18] | 0.06 [-0.07, 0.17] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +backbone.stage4 | -0.12 [-0.24, 0.00] | -0.10 [-0.19, 0.01] | -0.06 [-0.17, 0.04] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +backbone.stage3 | 0.01 [-0.08, 0.08] | -0.01 [-0.08, 0.09] | -0.06 [-0.14, 0.04] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +backbone.stage2 | -0.00 [-0.09, 0.09] | -0.01 [-0.10, 0.09] | -0.02 [-0.10, 0.08] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |
| +backbone.stage1 | -0.00 [-0.07, 0.10] | -0.00 [-0.08, 0.08] | -0.00 [-0.06, 0.08] | 1.00 [1.00, 1.00] | 0.02 [-0.07, 0.09] |

How much of each trained-model ranking is amplitude: Spearman ρ between the method's |attribution| per cell and |x − b| per cell (trained model), median [IQR]: ΔIG 0.78 [0.70, 0.85], IG (pred) 0.79 [0.71, 0.85], Grad×Input 0.79 [0.70, 0.85].

![sanity](sanity.png)

## Robustness: rank correlation with the default setting

Default: channel-mean baseline, clean input. Spearman ρ over cells, median [IQR]. Noise: white Gaussian, per-lead SNR; target classes kept fixed; cells from the clean-signal delineation.

**|attribution| per cell**

| setting | ΔIG | IG (pred) | Grad×Input | Amplitude |
|---|---|---|---|---|
| baseline zero | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] | – | 1.00 [1.00, 1.00] |
| baseline blur | 0.81 [0.74, 0.86] | 0.80 [0.74, 0.86] | – | 0.82 [0.75, 0.89] |
| noise 30 dB | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.97] | 1.00 [1.00, 1.00] |
| noise 20 dB | 0.99 [0.98, 0.99] | 0.99 [0.98, 0.99] | 0.92 [0.88, 0.95] | 1.00 [1.00, 1.00] |
| noise 10 dB | 0.94 [0.91, 0.96] | 0.94 [0.91, 0.96] | 0.87 [0.78, 0.91] | 0.98 [0.97, 0.99] |

**signed attribution per cell**

| setting | ΔIG | IG (pred) | Grad×Input | Amplitude |
|---|---|---|---|---|
| baseline zero | 0.97 [0.95, 0.99] | 0.97 [0.94, 0.99] | – | 1.00 [1.00, 1.00] |
| baseline blur | 0.39 [0.26, 0.51] | 0.35 [0.26, 0.46] | – | 0.82 [0.75, 0.89] |
| noise 30 dB | 0.98 [0.97, 0.99] | 0.98 [0.97, 0.99] | 0.77 [0.66, 0.86] | 1.00 [1.00, 1.00] |
| noise 20 dB | 0.92 [0.86, 0.94] | 0.91 [0.86, 0.94] | 0.58 [0.44, 0.67] | 1.00 [1.00, 1.00] |
| noise 10 dB | 0.73 [0.61, 0.79] | 0.72 [0.60, 0.78] | 0.35 [0.18, 0.46] | 0.98 [0.97, 0.99] |

Predicted class changed by the noise: 30 dB 1.3%, 20 dB 7.3%, 10 dB 14.7%

## Clinical signatures: |ΔIG| share vs amplitude share

Per predicted class: mean over records of each segment type's share of |ΔIG| and of |x − b|; enrichment = ratio of the two means [95% bootstrap CI]. > 1: the model's contrastive attribution puts more weight there than amplitude alone would.

**pred NORM** (n = 30)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 7.3% | 5.5% | 5.2% | 43.9% | 13.4% | 14.9% | 9.8% |
| \|x − b\| share | 21.7% | 7.3% | 3.5% | 28.8% | 9.5% | 19.8% | 9.4% |
| enrichment | 0.33 [0.28, 0.40] | 0.76 [0.67, 0.85] | 1.47 [1.30, 1.64] | 1.53 [1.40, 1.67] | 1.41 [1.28, 1.56] | 0.75 [0.64, 0.89] | 1.04 [0.86, 1.24] |

Lead enrichment: I 0.87, II 1.13, III 1.01, aVR 1.63, aVL 0.82, aVF 1.04, V1 1.35, V2 1.05, V3 0.84, V4 0.68, V5 0.97, V6 0.93

**pred MI** (n = 30)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 6.2% | 4.3% | 6.1% | 43.7% | 14.0% | 14.2% | 11.4% |
| \|x − b\| share | 17.5% | 7.1% | 4.2% | 31.1% | 12.2% | 18.3% | 9.7% |
| enrichment | 0.36 [0.27, 0.44] | 0.61 [0.51, 0.72] | 1.46 [1.21, 1.80] | 1.41 [1.29, 1.52] | 1.14 [1.04, 1.25] | 0.78 [0.65, 0.91] | 1.18 [0.86, 1.50] |

Lead enrichment: I 0.93, II 1.11, III 1.06, aVR 1.57, aVL 0.88, aVF 1.04, V1 1.39, V2 1.04, V3 0.86, V4 0.69, V5 0.88, V6 0.96

**pred STTC** (n = 30)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 8.3% | 4.6% | 5.5% | 50.1% | 14.4% | 9.0% | 8.0% |
| \|x − b\| share | 17.5% | 7.6% | 4.5% | 38.1% | 12.6% | 11.0% | 8.8% |
| enrichment | 0.47 [0.39, 0.55] | 0.61 [0.52, 0.70] | 1.23 [1.04, 1.43] | 1.32 [1.21, 1.43] | 1.15 [1.05, 1.25] | 0.82 [0.65, 1.04] | 0.92 [0.69, 1.17] |

Lead enrichment: I 0.86, II 1.03, III 0.96, aVR 1.49, aVL 0.80, aVF 0.96, V1 1.37, V2 1.11, V3 0.85, V4 0.72, V5 1.00, V6 0.99

**pred CD** (n = 30)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 6.6% | 3.6% | 4.6% | 47.6% | 19.0% | 9.0% | 9.5% |
| \|x − b\| share | 16.7% | 6.2% | 4.4% | 33.3% | 13.6% | 16.0% | 9.9% |
| enrichment | 0.40 [0.31, 0.48] | 0.58 [0.50, 0.66] | 1.06 [0.87, 1.28] | 1.43 [1.32, 1.55] | 1.40 [1.28, 1.54] | 0.57 [0.45, 0.71] | 0.96 [0.77, 1.23] |

Lead enrichment: I 0.92, II 1.09, III 1.05, aVR 1.63, aVL 0.91, aVF 1.04, V1 1.36, V2 1.01, V3 0.88, V4 0.68, V5 0.89, V6 0.94

**pred HYP** (n = 30)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 8.2% | 5.1% | 5.4% | 44.5% | 13.2% | 13.6% | 10.0% |
| \|x − b\| share | 17.8% | 6.6% | 4.4% | 36.3% | 11.1% | 15.8% | 8.1% |
| enrichment | 0.46 [0.39, 0.54] | 0.76 [0.67, 0.85] | 1.24 [1.09, 1.39] | 1.23 [1.13, 1.33] | 1.19 [1.06, 1.34] | 0.86 [0.78, 0.95] | 1.24 [0.86, 1.81] |

Lead enrichment: I 0.94, II 1.13, III 1.05, aVR 1.60, aVL 0.82, aVF 1.02, V1 1.31, V2 1.03, V3 0.81, V4 0.68, V5 1.02, V6 0.99

![types](enrichment_types.png)

![cells](enrichment_cells.png)

### Pre-registered hypotheses

Verdict: holds if the enrichment CI lies above 1, contradicted if below 1, otherwise inconclusive.

| id | class | hypothesis | \|ΔIG\| share | \|x − b\| share | enrichment [95% CI] | verdict | pred ∧ true: enrichment [CI], verdict |
|---|---|---|---|---|---|---|---|
| H1a | MI | ST enriched | 14.0% | 12.2% | 1.14 [1.04, 1.25] | **holds** | 1.15 [1.00, 1.31] (n=19), holds |
| H1b | MI | T enriched | 14.2% | 18.3% | 0.78 [0.65, 0.91] | **contradicted** | 0.83 [0.64, 1.03] (n=19), inconclusive |
| H2a | STTC | ST enriched | 14.4% | 12.6% | 1.15 [1.05, 1.25] | **holds** | 1.12 [1.03, 1.20] (n=25), holds |
| H2b | STTC | T enriched | 9.0% | 11.0% | 0.82 [0.65, 1.04] | **inconclusive** | 0.74 [0.59, 0.92] (n=25), contradicted |
| H3 | CD | QRS enriched | 47.6% | 33.3% | 1.43 [1.32, 1.55] | **holds** | 1.44 [1.31, 1.56] (n=27), holds |
| H4 | HYP | QRS in precordial leads V1–V6 enriched | 29.6% | 24.8% | 1.19 [1.09, 1.30] | **holds** | 1.25 [1.13, 1.39] (n=20), holds |

## Runner-up check

Runner-up calibrated probability < 0.1: subset 16.7% (by predicted class: NORM 63%, MI 7%, STTC 10%, CD 3%, HYP 0%); whole fold 9: 28.5% (NORM 56%, MI 5%, STTC 4%, CD 3%, HYP 0%). Subset runner-up probability quantiles (10/25/50/75/90%): 0.07, 0.18, 0.36, 0.59, 0.76. Confusable class equals the runner-up in 32% of records (ΔIG-vs-confusable = ΔIG there).

## Delineation quality and predicted class

ΔIG advantage on the common margin target (positive = ΔIG better) [95% CI], channel-mean replacement.

| group | n | deletion vs amplitude | insertion vs amplitude | deletion vs random | insertion vs random | deletion vs IG (pred) | insertion vs IG (pred) |
|---|---|---|---|---|---|---|---|
| all | 150 | 3.01 [2.55, 3.47] | 2.45 [2.12, 2.78] | 3.92 [3.56, 4.27] | 3.52 [3.21, 3.82] | 0.92 [0.66, 1.18] | 0.59 [0.36, 0.82] |
| quality ok | 136 | 3.15 [2.67, 3.67] | 2.48 [2.13, 2.83] | 3.98 [3.63, 4.38] | 3.57 [3.25, 3.90] | 0.96 [0.69, 1.24] | 0.59 [0.35, 0.82] |
| quality partial | 14 | 1.64 [0.62, 2.76] | 2.11 [1.35, 2.86] | 3.27 [2.43, 4.22] | 3.03 [2.61, 3.39] | 0.46 [-0.21, 1.13] | 0.58 [0.35, 0.81] |
| pred NORM | 30 | 3.67 [2.87, 4.56] | 2.49 [1.46, 3.50] | 5.55 [4.82, 6.32] | 3.55 [2.67, 4.44] | 0.65 [0.26, 1.05] | 0.35 [-0.36, 1.18] |
| pred MI | 30 | 2.53 [1.23, 3.90] | 3.36 [2.89, 3.84] | 4.48 [3.47, 5.50] | 4.54 [3.92, 5.14] | 1.15 [0.39, 1.96] | 0.57 [0.30, 0.89] |
| pred STTC | 30 | 4.20 [3.56, 4.91] | 1.37 [0.54, 2.20] | 3.59 [3.02, 4.18] | 1.77 [1.15, 2.40] | 1.16 [0.69, 1.61] | 0.85 [0.27, 1.43] |
| pred CD | 30 | 2.13 [1.05, 3.16] | 3.54 [2.83, 4.24] | 2.88 [2.18, 3.57] | 3.58 [3.07, 4.11] | 0.32 [-0.23, 0.85] | 0.70 [0.32, 1.13] |
| pred HYP | 30 | 2.53 [1.35, 3.71] | 1.46 [0.97, 1.94] | 3.08 [2.27, 3.92] | 4.15 [3.48, 4.81] | 1.30 [0.70, 1.92] | 0.46 [0.03, 0.87] |
| pred NORM, ok | 30 | 3.67 [2.87, 4.56] | 2.49 [1.46, 3.50] | 5.55 [4.82, 6.32] | 3.55 [2.67, 4.44] | 0.65 [0.26, 1.05] | 0.35 [-0.36, 1.18] |
| pred MI, ok | 26 | 3.00 [1.59, 4.39] | 3.51 [2.98, 4.00] | 4.56 [3.44, 5.69] | 4.77 [4.08, 5.42] | 1.32 [0.45, 2.28] | 0.62 [0.30, 0.98] |
| pred MI, partial (n < 10: not interpreted) | 4 | -0.51 [-1.86, 0.36] | 2.41 [1.12, 3.74] | 3.95 [2.78, 5.40] | 3.02 [2.77, 3.36] | 0.06 [-0.09, 0.20] | 0.26 [0.05, 0.46] |
| pred STTC, ok | 27 | 4.20 [3.51, 4.92] | 1.43 [0.54, 2.33] | 3.65 [3.09, 4.26] | 1.91 [1.25, 2.60] | 1.13 [0.65, 1.59] | 0.87 [0.24, 1.51] |
| pred STTC, partial (n < 10: not interpreted) | 3 | 4.18 [2.05, 7.47] | 0.84 [-0.69, 3.60] | 3.07 [1.23, 5.70] | 0.53 [-0.89, 1.63] | 1.45 [0.21, 2.86] | 0.71 [0.24, 1.28] |
| pred CD, ok | 26 | 2.23 [1.03, 3.27] | 3.73 [2.93, 4.51] | 2.91 [2.17, 3.59] | 3.71 [3.13, 4.30] | 0.44 [-0.10, 0.99] | 0.70 [0.30, 1.19] |
| pred CD, partial (n < 10: not interpreted) | 4 | 1.50 [-0.24, 4.60] | 2.29 [0.72, 3.85] | 2.73 [0.82, 5.13] | 2.78 [1.97, 3.60] | -0.49 [-2.42, 0.64] | 0.67 [0.28, 1.05] |
| pred HYP, ok | 27 | 2.58 [1.25, 4.00] | 1.32 [0.81, 1.83] | 3.06 [2.15, 4.09] | 3.96 [3.24, 4.72] | 1.30 [0.66, 1.95] | 0.42 [-0.03, 0.85] |
| pred HYP, partial (n < 10: not interpreted) | 3 | 2.16 [0.72, 4.06] | 2.74 [2.23, 3.66] | 3.29 [2.82, 3.85] | 5.85 [5.14, 6.71] | 1.30 [-0.02, 3.69] | 0.78 [-0.25, 1.33] |
