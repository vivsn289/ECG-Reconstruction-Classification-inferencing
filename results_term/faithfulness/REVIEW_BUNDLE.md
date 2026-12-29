# Review bundle: ΔIG faithfulness (Prompt 4)

Assembled from committed files without re-running anything. Results in parts 3–9 are from the single fold-10 run (subset T, 300 records; commit `17b6576`, results committed in `5e57db4`), copied from `results_term/faithfulness/fold10/REPORT.md` unless stated otherwise. Model bce_full_seed42 with the frozen Platt calibration; IG 256 steps.

## 1. PROTOCOL.md (verbatim)

Source: `results_term/faithfulness/PROTOCOL.md`.

````markdown
# Faithfulness protocol for ΔIG (Prompt 4)

Written and committed **before** any attribution was computed on fold 10. The fold-10 run
(`python -m scripts.run_faithfulness --fold 10 --n-records 300 --seed 0`) refuses to start unless this
file is committed and unmodified, the tree is clean, and the checkpoint + calibration are the frozen
pair. It runs **once**. No choice below may change after it; any analysis added later is labelled
post hoc.

Development used fold 9 only: subset D (150 records), plus the whole of fold 9 for the runner-up rule
and the confusable-class map. Code: `src_ecg_1d/evaluation/faithfulness.py` (methods, cells, curves,
randomization, bootstrap), `src_ecg_1d/evaluation/faithfulness_report.py` (every statistic and
verdict rule), `scripts/run_faithfulness.py` (driver, subset rule, fold-10 guards).

## 1. Model and attribution settings (unchanged from FROZEN.md)

- Checkpoint `checkpoints/term/bce_full_seed42/best.pt` (SHA-256 `974b2904…`), Platt calibration
  `calibration.json` (SHA-256 `1b3c7d68…`). Nothing in `results_term/frozen/FROZEN.md` is changed.
- Predicted / runner-up = the top two **calibrated** probabilities (same as ΔIG everywhere else).
- IG: midpoint rule, `IG_STEPS = 256`, TF32 off. IG explains raw logits.
- Input: the 100 Hz record, i.e. one window of 12 × 1000 samples, in raw mV (no normalisation, as in
  training).

## 2. Subsets

| | D (development) | T (final) |
|---|---|---|
| fold | 9 | 10 |
| size | 150 | 300 |
| eligible | delineation quality ok or partial | same |
| excluded | quality failed (counted per predicted class) | same |
| stratification | calibrated top-1 class, **equal allocation** (n/5 per class) | same |
| seed | 0 | 0 |
| saved list | `subset_fold9.json` | `subset_fold10.json` |

- Equal allocation rather than proportional: fold 9 predicts NORM 1017, MI 361, STTC 397, CD 316,
  HYP 55 times. A proportional draw of 300 would contain about 8 HYP records, too few for the
  per-class signature analysis. Pooled numbers are therefore class-balanced and NOT weighted like
  the fold. If a class has fewer eligible records than its quota, it gives all it has and the
  deficit is spread one record at a time over the other classes, in class order.
- Sampling: `numpy.random.default_rng(seed).choice(..., replace=False)` within each class pool;
  pools are taken in PTB-XL CSV order.

## 3. Cells

- Segment mask: `segments/delineation.py` (NeuroKit2 dwt, lead II, 100 Hz source, rules VERSION 3),
  the same boundaries for all 12 leads.
- 7 cell types: TP, P, PR, QRS, ST, T, **unknown**. A label-0 sample stays TP only if it lies between
  one beat's T offset and the next beat's first labelled sample, with that RR at most
  `2 ×` the record's median RR. All other label-0 samples are unknown: before the first beat, after
  the last T offset (the interval may hold the next, undetected P wave), and in gaps where a beat was
  probably missed. Unknown is a cell type of its own in every analysis.
- A cell = (lead, type); up to 84 per record; types absent from a record give no cells.
- Cell score = sum of the attribution over the cell's samples (signed, or of |·|, as stated).

## 4. Attribution methods

| key | method | role |
|---|---|---|
| dig | ΔIG = IG(pred) − IG(runner-up), baseline b = per-lead mean | method under test |
| ig_pred | IG(pred), same baseline | comparison |
| gxi | Gradient × Input: x ⊙ ∂logit_pred/∂x at x | comparison |
| amp | \|x − b\| with the same b: no model involved | **control** |
| rand0–4 | random cell order, `default_rng([0, ecg_id, 100 + j])` | floor |
| dig_pos | ΔIG with cells ranked by their positive part Σ max(ΔIG, 0) | secondary |
| dig_conf | IG(pred) − IG(confusable class) (section 9) | secondary |

**Ranking for curves.** Signed methods (dig, ig_pred, gxi, dig_conf) rank cells by their **net signed
sum**, highest first. "Positive mass" is read as the net evidence a cell contributes for the
predicted class. By completeness, the cell's net ΔIG approximates the change in margin when the cell
moves to the baseline, so that sum is the quantity deletion measures. Cells with net negative ΔIG
(evidence for the runner-up) come last. The literal positive-part ranking is reported as `dig_pos`.
amp ranks by Σ|x − b|; random uses a random order.

Why the amplitude control: IG_i = (x_i − b_i) · avg ∂f/∂x_i. Regions far from the baseline (QRS,
large T waves) therefore collect attribution mechanically, whatever the gradient says. |x − b| keeps
that factor and removes the model. A method is informative only to the extent that it beats |x − b|.

## 5. Deletion and insertion

- Deletion: starting from x, replace the top-ranked cell with the replacement signal, then the next,
  until all cells are replaced. Insertion: starting from the replacement, restore cells to x in
  rank order. The model output is recorded after each step (K + 1 points, K = number of cells).
- Replacements: (a) **channel mean** (= the IG baseline); (b) **Gaussian blur** of x, per lead,
  σ = 10 samples (100 ms), reflect at the edges. σ was fixed a priori, without tuning: it erases QRS
  and P morphology while keeping slow baseline and some T-wave shape, so it is a "less
  off-distribution" replacement than a flat line.
- x-axis (primary): cumulative fraction of the 12 000 input samples replaced or restored. Cells differ
  in size: on a per-cell axis, a method that picks long cells (TP) first would look better simply
  because it removes more signal per step. Secondary: fraction of cells (each cell one step).
- AUC: trapezoid over x ∈ [0, 1], in logit units. Deletion: lower is better. Insertion: higher is
  better.
- Targets, all read from the same forward passes:
  - **margin** = logit_pred − logit_runner-up, for every method (the common target);
  - logit_pred, for every method (the natural target of ig_pred and gxi);
  - margin_conf = logit_pred − logit_confusable (dig_conf vs dig, ig_pred, amp, random).
  pred / runner-up / confusable are fixed from the original input.
- **Advantage** of ΔIG over method m (per record): deletion AUC_m − AUC_ΔIG; insertion
  AUC_ΔIG − AUC_m. Positive = ΔIG better. Mean advantage with a 95% CI.
- **Primary endpoint** (one, fixed now): ΔIG vs the amplitude control, target margin, channel-mean
  replacement, samples axis, deletion AND insertion. ΔIG "beats the control" if both CIs lie above 0.
  Everything else (other methods, targets, replacement, axis, subgroups) is secondary and descriptive.
  There is no multiplicity correction; secondary CIs that exclude 0 are reported as such, not as
  confirmed findings.

## 6. Statistics

- CIs: 95% percentile bootstrap over records, 2000 resamples, seed 0, **stratified by predicted
  class** (resample within each class), matching the design of the subset. Per-class analyses use a
  plain bootstrap within the class.
- Random: the five seeds are averaged per record before any comparison.

## 7. Model-randomization sanity check (Adebayo et al., 2018)

- Cascade, cumulative, from the output back to the input: classifier head (LayerNorm + Linear) →
  transformer layer 2 → transformer layer 1 → CNN stage 4 → 3 → 2 → 1. Each step re-initialises that
  block's parameters with PyTorch's default initialiser (`reset_parameters`; BatchNorm running stats
  are reset to 0 / 1) under seed `1000·seed + k`.
- Attributions recomputed for ΔIG, IG(pred) and Grad×Input with the **same target classes** as the
  trained model (the randomized model's own prediction is meaningless).
- Spearman ρ between trained and randomized cell scores over the record's valid cells:
  |attribution| per cell (primary: it is what the evidence/prompt shares use) and signed per cell
  (secondary). Median and IQR over records, per stage.
- References: amplitude (ρ = 1 at every stage by construction) and random (ρ between two independent
  random scorings, ≈ 0). Also reported: ρ between each method and the amplitude control on the
  trained model.
- Descriptive criterion: a method "decorrelates" if the median ρ at full randomization is < 0.5.

## 8. Robustness

- (a) IG baselines: zero, channel mean (default), Gaussian blur (σ = 10). For ΔIG and IG(pred). The
  amplitude control is recomputed with the same baselines as a reference.
- (b) Input noise: white Gaussian per lead at SNR 30, 20 and 10 dB (noise variance = lead variance /
  10^(SNR/10)), `default_rng([0, ecg_id, k])`. The baseline is the channel mean of the noisy input.
  Target classes are held fixed, and cells come from the clean-signal delineation. For ΔIG, IG(pred),
  Grad×Input and amplitude.
- Spearman ρ with the default setting over valid cells (|·| primary, signed secondary), median
  [IQR]. Also reported: how often the noise changes the predicted class.

## 9. Runner-up check and confusable variant

- Fold 9, all 2146 records (`fold9_runner_up.md`): runner-up calibrated probability < 0.1 in
  **28.5%** of records (NORM-predicted 56%, MI 5%, STTC 4%, CD 3%, HYP 0%). Against the > 30% rule
  the variant is therefore **not mandatory**. It is included anyway, as a **secondary** method fixed
  now, because NORM-predicted records are dominated by near-irrelevant runner-ups.
- Confusable class (from the fold-9 directional confusion C[pred, true] over records whose top-1
  class is not a true label; argmax over the other classes):
  NORM → MI, MI → NORM, STTC → MI, CD → NORM, HYP → STTC (HYP → STTC rests on 7 vs 5 records).
- Reported on T: the fraction with runner-up < 0.1 (subset and whole fold, by class), quantiles, and
  how often the confusable class equals the runner-up (then dig_conf = dig).

## 10. Clinical signatures (hypotheses stated before any result)

Per predicted superclass (primary group: calibrated top-1 class; secondary: top-1 class that is also
a true label):

- |ΔIG| share of each cell = Σ|ΔIG| in the cell / Σ|ΔIG| in the record; |x − b| share likewise.
- Segment-type share = sum over leads; lead share = sum over types; averaged over records.
- **Enrichment = mean |ΔIG| share / mean |x − b| share** (a ratio of means); 95% bootstrap CI within the
  class.
- Verdict: **holds** if the CI lies above 1, **contradicted** if below 1, otherwise **inconclusive**.

| id | predicted class | hypothesis (enrichment > 1) |
|---|---|---|
| H1a | MI | ST segment |
| H1b | MI | T wave |
| H2a | STTC | ST segment |
| H2b | STTC | T wave |
| H3 | CD | QRS |
| H4 | HYP | QRS in precordial leads V1–V6 (the 6 cells pooled) |

Nothing is tuned to make them hold. Known limits, stated now, from the fold-9 delineation check
(`results_term/segments/delineation_by_class.md`):

- In genuinely wide QRS (12SL QRS > 120 ms or a CLBBB/CRBBB code), the NeuroKit QRS is shorter than
  the 12SL QRS by a median of 50 ms in 60–70% of records (rule Q1 caps QRS at R ± 120 ms). In CD
  records, terminal-QRS attribution can therefore land in the ST cells, which biases **against** H3
  and **towards** "ST enriched" in CD.
- T onset is the least accurate boundary in MI / STTC / HYP (median error 33–43 ms, p90 134–143 ms;
  detected on 73–79% of matched beats vs 96% in NORM). The ST/T split is therefore blurred, so H1a
  vs H1b and H2a vs H2b are less separable than ST+T vs the rest.

## 11. Delineation-quality sensitivity

The fold-10 run uses ok and partial records; failed records are excluded and counted. ΔIG's
advantage on the primary target (vs amplitude, random and IG-pred; deletion and insertion) is reported
for all records, for ok vs partial, per predicted class, and per class × quality.

## 12. Runtime

Measured on 10 and 16 fold-9 records (RTX 4050, all of the above per record: about 27 IG passes of
256 steps and about 3 700 forward passes for the curves): **2.15 s per record**. Bigger batches did not
help (the GPU is compute-bound). Estimate for T: 300 × 2.15 s ≈ 11 min, plus about 20 s of data
loading / delineation, plus about 1 min of bootstrap.

## 13. Development record (fold 9, subset D)

See `fold9_dev/REPORT.md`. Choices made or changed after looking at subset-D or timing-run output are
listed here:

Subset D (150 records, 136 ok / 14 partial), run at commit `459ad30`, 2.10 s/record. Primary
endpoint on D: ΔIG beats the amplitude control, deletion +3.01 [2.55, 3.47], insertion
+2.45 [2.12, 2.78] (logit units). These are development numbers and are not reported as results.

Changes made after looking at development output (timing runs on 10/16 records, then subset D).
None of them changes a method, a parameter, a test, a hypothesis or a verdict rule:

1. Markdown table cells escape "|" (|x − b|, |ΔIG|). Cosmetic.
2. Added a reference statistic to the sanity section: ρ between each method's |attribution| per cell
   and |x − b| per cell on the trained model. Prompted by the timing run, where |·| ρ stayed around 0.7
   after full randomization; this number shows how much of that is the amplitude imprint.
3. Subgroups with n < 10 (e.g. per class × partial, n = 3–4 on D) are listed but marked "not
   interpreted".
4. Sanity table/figure: the random reference is labelled "Random reference" (it is ρ between two random
   scorings, not the mean of 5 seeds).
5. (Delineation reporting, not faithfulness.) ECGDeli's global QRS has a median of 120 ms in this
   sample, so "ECGDeli QRS > 120 ms" was supplemented with two independent wide-QRS definitions (12SL
   QRS_Dur_Global > 120 ms; CLBBB/CRBBB code) in `delineation_by_class.md`.

Observed on D and declared now, so it is not read as a fold-10 discovery: ΔIG cell rankings depend
strongly on the baseline (signed ρ 0.39 between blurred and channel-mean baselines), and |·|-cell
rankings keep ρ ≈ 0.7 under full model randomization.
````

## 2. Delineation agreement by superclass (task 0, fold 9)

Source: `results_term/segments/delineation_by_class.md` (300 fresh fold-9 records).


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

#### QRS duration: NeuroKit vs ECGDeli (record median over matched beats)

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

## 3. Deletion / insertion AUC (all methods, both replacements)

Sign convention: the **advantage** column is ΔIG better by (positive favours ΔIG). For deletion (lower AUC is better) it equals AUC_method − AUC_ΔIG; for insertion (higher is better) it equals AUC_ΔIG − AUC_method. The **Amplitude |x−b|** row therefore gives the ΔIG-vs-amplitude-control difference with its 95% CI (stratified bootstrap, 2000 resamples). The primary target is the logit margin (first subsection); the other targets and the per-cell x-axis are secondary.


Cells ranked by each method's own cell scores (signed methods: net signed sum, highest first; amplitude: Σ|x − b|; random: random order). x-axis: fraction of the 12 000 input samples replaced/restored. AUC in logit units.

#### Common target: logit margin (pred − runner-up)

**deletion, replacement = channel mean** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -2.68 [-3.03, -2.32] | – | – |
| ΔIG (positive-part ranking) | -0.56 [-0.86, -0.27] | 2.12 [1.78, 2.46] ✓ | 74% |
| IG (pred) | -2.01 [-2.38, -1.65] | 0.67 [0.51, 0.84] ✓ | 69% |
| Grad×Input | -1.33 [-1.67, -0.98] | 1.35 [1.08, 1.63] ✓ | 70% |
| Amplitude \|x−b\| | 0.41 [0.14, 0.69] | 3.09 [2.75, 3.44] ✓ | 87% |
| Random (mean of 5) | 1.28 [1.01, 1.55] | 3.96 [3.70, 4.21] ✓ | 98% |
| ΔIG vs confusable | -1.56 [-1.93, -1.20] | 1.12 [0.91, 1.34] ✓ | 54% |

**insertion, replacement = channel mean** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 4.92 [4.60, 5.24] | – | – |
| ΔIG (positive-part ranking) | 3.62 [3.35, 3.89] | 1.30 [1.07, 1.55] ✓ | 78% |
| IG (pred) | 4.41 [4.09, 4.73] | 0.50 [0.36, 0.66] ✓ | 69% |
| Grad×Input | 4.00 [3.68, 4.31] | 0.92 [0.65, 1.19] ✓ | 67% |
| Amplitude \|x−b\| | 2.20 [1.92, 2.50] | 2.72 [2.45, 3.00] ✓ | 88% |
| Random (mean of 5) | 1.26 [1.01, 1.53] | 3.65 [3.44, 3.88] ✓ | 96% |
| ΔIG vs confusable | 4.02 [3.68, 4.36] | 0.89 [0.73, 1.07] ✓ | 55% |

**deletion, replacement = Gaussian blur** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -1.65 [-1.99, -1.31] | – | – |
| ΔIG (positive-part ranking) | -0.04 [-0.32, 0.25] | 1.61 [1.30, 1.92] ✓ | 71% |
| IG (pred) | -1.19 [-1.54, -0.85] | 0.46 [0.31, 0.62] ✓ | 67% |
| Grad×Input | -0.67 [-1.02, -0.33] | 0.98 [0.74, 1.22] ✓ | 67% |
| Amplitude \|x−b\| | 0.85 [0.59, 1.12] | 2.50 [2.18, 2.82] ✓ | 82% |
| Random (mean of 5) | 1.48 [1.21, 1.74] | 3.13 [2.89, 3.38] ✓ | 93% |
| ΔIG vs confusable | -0.80 [-1.16, -0.46] | 0.85 [0.65, 1.05] ✓ | 69% |

**insertion, replacement = Gaussian blur** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 4.30 [3.98, 4.61] | – | – |
| ΔIG (positive-part ranking) | 3.47 [3.22, 3.72] | 0.82 [0.60, 1.06] ✓ | 69% |
| IG (pred) | 3.97 [3.66, 4.27] | 0.33 [0.18, 0.47] ✓ | 67% |
| Grad×Input | 3.84 [3.56, 4.15] | 0.46 [0.20, 0.70] ✓ | 60% |
| Amplitude \|x−b\| | 2.38 [2.12, 2.64] | 1.91 [1.66, 2.18] ✓ | 80% |
| Random (mean of 5) | 1.42 [1.17, 1.68] | 2.87 [2.67, 3.09] ✓ | 93% |
| ΔIG vs confusable | 3.80 [3.46, 4.12] | 0.50 [0.35, 0.67] ✓ | 60% |

✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.

#### Target: logit of the predicted class

**deletion, replacement = channel mean** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -1.00 [-1.21, -0.78] | – | – |
| ΔIG (positive-part ranking) | -0.69 [-0.83, -0.56] | 0.30 [0.08, 0.51] ✓ | 63% |
| IG (pred) | -1.57 [-1.76, -1.37] | -0.57 [-0.70, -0.45] ✗ | 31% |
| Grad×Input | -0.67 [-0.86, -0.46] | 0.33 [0.15, 0.51] ✓ | 55% |
| Amplitude \|x−b\| | -0.06 [-0.18, 0.06] | 0.94 [0.73, 1.14] ✓ | 72% |
| Random (mean of 5) | 1.15 [1.01, 1.28] | 2.15 [1.98, 2.31] ✓ | 93% |
| ΔIG vs confusable | -1.14 [-1.34, -0.95] | -0.15 [-0.28, -0.01] ✗ | 34% |

**insertion, replacement = channel mean** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 3.10 [2.93, 3.26] | – | – |
| ΔIG (positive-part ranking) | 3.22 [3.07, 3.37] | -0.13 [-0.25, 0.01] | 49% |
| IG (pred) | 3.54 [3.39, 3.68] | -0.44 [-0.54, -0.34] ✗ | 31% |
| Grad×Input | 3.16 [3.00, 3.31] | -0.07 [-0.23, 0.10] | 43% |
| Amplitude \|x−b\| | 2.38 [2.21, 2.56] | 0.71 [0.55, 0.88] ✓ | 67% |
| Random (mean of 5) | 1.12 [0.99, 1.24] | 1.98 [1.83, 2.12] ✓ | 89% |
| ΔIG vs confusable | 3.20 [3.04, 3.36] | -0.11 [-0.21, -0.01] ✗ | 31% |

**deletion, replacement = Gaussian blur** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -0.18 [-0.39, 0.04] | – | – |
| ΔIG (positive-part ranking) | 0.02 [-0.14, 0.20] | 0.20 [-0.01, 0.38] | 61% |
| IG (pred) | -0.56 [-0.78, -0.35] | -0.39 [-0.51, -0.27] ✗ | 34% |
| Grad×Input | 0.04 [-0.16, 0.25] | 0.22 [0.06, 0.38] ✓ | 51% |
| Amplitude \|x−b\| | 0.60 [0.45, 0.76] | 0.78 [0.58, 0.96] ✓ | 71% |
| Random (mean of 5) | 1.59 [1.44, 1.73] | 1.77 [1.62, 1.91] ✓ | 86% |
| ΔIG vs confusable | -0.30 [-0.51, -0.10] | -0.13 [-0.26, 0.01] | 50% |

**insertion, replacement = Gaussian blur** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 3.08 [2.90, 3.25] | – | – |
| ΔIG (positive-part ranking) | 3.34 [3.18, 3.48] | -0.26 [-0.39, -0.12] ✗ | 42% |
| IG (pred) | 3.43 [3.26, 3.58] | -0.35 [-0.46, -0.25] ✗ | 35% |
| Grad×Input | 3.31 [3.16, 3.46] | -0.23 [-0.39, -0.07] ✗ | 43% |
| Amplitude \|x−b\| | 2.69 [2.52, 2.86] | 0.39 [0.23, 0.53] ✓ | 63% |
| Random (mean of 5) | 1.54 [1.38, 1.68] | 1.54 [1.40, 1.69] ✓ | 87% |
| ΔIG vs confusable | 3.29 [3.12, 3.45] | -0.21 [-0.32, -0.11] ✗ | 37% |

✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.

#### Target: logit margin (pred − confusable class)

**deletion, replacement = channel mean** (AUC lower is better; advantage = ΔIG vs confusable better by, positive favours ΔIG vs confusable)

| method | mean AUC [95% CI] | advantage of ΔIG vs confusable [95% CI] | records where ΔIG vs confusable better |
|---|---|---|---|
| ΔIG vs confusable | -1.75 [-2.08, -1.43] | – | – |
| ΔIG | -0.39 [-0.75, -0.03] | 1.37 [1.14, 1.59] ✓ | 60% |
| IG (pred) | -1.09 [-1.41, -0.77] | 0.67 [0.50, 0.84] ✓ | 69% |
| Amplitude \|x−b\| | 1.40 [1.18, 1.61] | 3.16 [2.84, 3.47] ✓ | 83% |
| Random (mean of 5) | 2.71 [2.49, 2.92] | 4.47 [4.22, 4.72] ✓ | 96% |

**insertion, replacement = channel mean** (AUC higher is better; advantage = ΔIG vs confusable better by, positive favours ΔIG vs confusable)

| method | mean AUC [95% CI] | advantage of ΔIG vs confusable [95% CI] | records where ΔIG vs confusable better |
|---|---|---|---|
| ΔIG vs confusable | 6.45 [6.16, 6.72] | – | – |
| ΔIG | 5.29 [5.00, 5.57] | 1.15 [0.94, 1.38] ✓ | 58% |
| IG (pred) | 5.80 [5.53, 6.05] | 0.65 [0.49, 0.80] ✓ | 72% |
| Amplitude \|x−b\| | 4.28 [3.97, 4.60] | 2.16 [1.88, 2.44] ✓ | 83% |
| Random (mean of 5) | 2.63 [2.42, 2.84] | 3.82 [3.57, 4.07] ✓ | 96% |

**deletion, replacement = Gaussian blur** (AUC lower is better; advantage = ΔIG vs confusable better by, positive favours ΔIG vs confusable)

| method | mean AUC [95% CI] | advantage of ΔIG vs confusable [95% CI] | records where ΔIG vs confusable better |
|---|---|---|---|
| ΔIG vs confusable | -0.66 [-1.00, -0.32] | – | – |
| ΔIG | 0.47 [0.10, 0.83] | 1.13 [0.89, 1.35] ✓ | 71% |
| IG (pred) | -0.12 [-0.46, 0.24] | 0.55 [0.38, 0.73] ✓ | 67% |
| Amplitude \|x−b\| | 2.18 [1.93, 2.44] | 2.85 [2.57, 3.14] ✓ | 83% |
| Random (mean of 5) | 3.03 [2.77, 3.28] | 3.70 [3.43, 3.95] ✓ | 94% |

**insertion, replacement = Gaussian blur** (AUC higher is better; advantage = ΔIG vs confusable better by, positive favours ΔIG vs confusable)

| method | mean AUC [95% CI] | advantage of ΔIG vs confusable [95% CI] | records where ΔIG vs confusable better |
|---|---|---|---|
| ΔIG vs confusable | 6.02 [5.70, 6.30] | – | – |
| ΔIG | 4.97 [4.67, 5.24] | 1.05 [0.84, 1.25] ✓ | 77% |
| IG (pred) | 5.41 [5.11, 5.68] | 0.61 [0.45, 0.77] ✓ | 68% |
| Amplitude \|x−b\| | 4.53 [4.20, 4.83] | 1.49 [1.23, 1.75] ✓ | 74% |
| Random (mean of 5) | 2.91 [2.65, 3.16] | 3.10 [2.86, 3.33] ✓ | 92% |

✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.

#### Secondary x-axis: fraction of CELLS (each cell one step), common target margin

**deletion, replacement = channel mean** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -2.70 [-3.05, -2.35] | – | – |
| ΔIG (positive-part ranking) | -0.59 [-0.88, -0.31] | 2.11 [1.78, 2.44] ✓ | 74% |
| IG (pred) | -2.02 [-2.38, -1.67] | 0.68 [0.51, 0.84] ✓ | 73% |
| Grad×Input | -1.37 [-1.72, -1.02] | 1.33 [1.06, 1.60] ✓ | 70% |
| Amplitude \|x−b\| | 0.21 [-0.07, 0.49] | 2.90 [2.56, 3.26] ✓ | 79% |
| Random (mean of 5) | 1.28 [1.02, 1.56] | 3.98 [3.73, 4.23] ✓ | 97% |
| ΔIG vs confusable | -1.56 [-1.93, -1.19] | 1.14 [0.92, 1.37] ✓ | 55% |

**insertion, replacement = channel mean** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 4.97 [4.65, 5.28] | – | – |
| ΔIG (positive-part ranking) | 3.59 [3.34, 3.85] | 1.37 [1.14, 1.63] ✓ | 79% |
| IG (pred) | 4.44 [4.12, 4.74] | 0.53 [0.38, 0.69] ✓ | 69% |
| Grad×Input | 4.06 [3.74, 4.37] | 0.91 [0.64, 1.17] ✓ | 68% |
| Amplitude \|x−b\| | 2.42 [2.17, 2.68] | 2.55 [2.29, 2.83] ✓ | 88% |
| Random (mean of 5) | 1.26 [1.01, 1.53] | 3.70 [3.49, 3.93] ✓ | 96% |
| ΔIG vs confusable | 4.05 [3.71, 4.39] | 0.91 [0.75, 1.09] ✓ | 57% |

**deletion, replacement = Gaussian blur** (AUC lower is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | -1.67 [-2.01, -1.33] | – | – |
| ΔIG (positive-part ranking) | -0.03 [-0.31, 0.25] | 1.63 [1.32, 1.94] ✓ | 74% |
| IG (pred) | -1.21 [-1.56, -0.86] | 0.46 [0.31, 0.62] ✓ | 67% |
| Grad×Input | -0.72 [-1.07, -0.37] | 0.95 [0.72, 1.18] ✓ | 66% |
| Amplitude \|x−b\| | 0.67 [0.38, 0.96] | 2.34 [2.01, 2.65] ✓ | 80% |
| Random (mean of 5) | 1.48 [1.21, 1.74] | 3.15 [2.91, 3.40] ✓ | 92% |
| ΔIG vs confusable | -0.80 [-1.16, -0.46] | 0.87 [0.67, 1.08] ✓ | 68% |

**insertion, replacement = Gaussian blur** (AUC higher is better; advantage = ΔIG better by, positive favours ΔIG)

| method | mean AUC [95% CI] | advantage of ΔIG [95% CI] | records where ΔIG better |
|---|---|---|---|
| ΔIG | 4.33 [4.02, 4.65] | – | – |
| ΔIG (positive-part ranking) | 3.45 [3.20, 3.68] | 0.89 [0.66, 1.13] ✓ | 70% |
| IG (pred) | 3.98 [3.67, 4.29] | 0.35 [0.20, 0.50] ✓ | 66% |
| Grad×Input | 3.89 [3.60, 4.19] | 0.45 [0.20, 0.70] ✓ | 60% |
| Amplitude \|x−b\| | 2.54 [2.29, 2.78] | 1.79 [1.54, 2.06] ✓ | 80% |
| Random (mean of 5) | 1.43 [1.17, 1.68] | 2.91 [2.71, 3.12] ✓ | 94% |
| ΔIG vs confusable | 3.81 [3.47, 4.14] | 0.52 [0.37, 0.68] ✓ | 60% |

✓ = CI excludes 0 in favour of the reference method; ✗ = CI excludes 0 against it.



## 4. Rank correlation between method cell rankings and amplitude cell rankings

Spearman ρ between each method's |attribution| per cell and |x − b| per cell on the trained model, over the record's valid cells; median [IQR] over 300 records.

How much of each trained-model ranking is amplitude: Spearman ρ between the method's |attribution| per cell and |x − b| per cell (trained model), median [IQR]: ΔIG 0.79 [0.69, 0.86], IG (pred) 0.79 [0.70, 0.86], Grad×Input 0.81 [0.71, 0.87].

For comparison, the absolute-value ρ between the trained and the fully randomized model is 0.76 [0.65, 0.84] for ΔIG (part 6).

## 5. Enrichment per predicted class (including NORM)

Enrichment = mean |ΔIG| share / mean |x − b| share; 95% bootstrap CI within class. See also `fold10/POSTHOC_NOTES.md` (post hoc: the pattern is the same in all classes, NORM included).


Per predicted class: mean over records of each segment type's share of |ΔIG| and of |x − b|; enrichment = ratio of the two means [95% bootstrap CI]. > 1: the model's contrastive attribution puts more weight there than amplitude alone would.

**pred NORM** (n = 60)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 8.8% | 5.8% | 7.0% | 41.4% | 13.1% | 16.1% | 7.8% |
| \|x − b\| share | 21.1% | 7.3% | 4.7% | 30.0% | 10.1% | 19.2% | 7.6% |
| enrichment | 0.42 [0.37, 0.48] | 0.79 [0.71, 0.88] | 1.47 [1.36, 1.59] | 1.38 [1.30, 1.47] | 1.30 [1.22, 1.39] | 0.84 [0.75, 0.94] | 1.03 [0.87, 1.19] |

Lead enrichment: I 0.90, II 1.10, III 1.04, aVR 1.61, aVL 0.84, aVF 1.01, V1 1.35, V2 1.06, V3 0.84, V4 0.67, V5 0.95, V6 0.95

**pred MI** (n = 60)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 8.6% | 4.6% | 7.1% | 44.1% | 13.8% | 12.3% | 9.4% |
| \|x − b\| share | 18.7% | 7.3% | 5.4% | 32.2% | 11.8% | 15.5% | 9.2% |
| enrichment | 0.46 [0.39, 0.53] | 0.62 [0.56, 0.68] | 1.32 [1.16, 1.49] | 1.37 [1.31, 1.44] | 1.17 [1.08, 1.27] | 0.80 [0.69, 0.92] | 1.03 [0.89, 1.19] |

Lead enrichment: I 0.89, II 1.08, III 1.02, aVR 1.51, aVL 0.85, aVF 0.98, V1 1.36, V2 1.11, V3 0.85, V4 0.73, V5 0.95, V6 0.93

**pred STTC** (n = 60)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 9.2% | 5.1% | 4.9% | 48.8% | 16.0% | 9.4% | 6.7% |
| \|x − b\| share | 18.9% | 7.3% | 3.7% | 37.4% | 13.3% | 11.7% | 7.8% |
| enrichment | 0.49 [0.41, 0.57] | 0.69 [0.63, 0.76] | 1.32 [1.20, 1.44] | 1.31 [1.25, 1.37] | 1.20 [1.12, 1.29] | 0.80 [0.72, 0.90] | 0.86 [0.75, 0.98] |

Lead enrichment: I 0.91, II 1.04, III 0.93, aVR 1.52, aVL 0.78, aVF 0.94, V1 1.32, V2 1.06, V3 0.85, V4 0.79, V5 0.97, V6 1.00

**pred CD** (n = 60)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 8.7% | 3.8% | 4.7% | 47.7% | 16.5% | 9.7% | 8.9% |
| \|x − b\| share | 18.1% | 6.4% | 4.4% | 33.8% | 12.7% | 16.0% | 8.6% |
| enrichment | 0.48 [0.38, 0.60] | 0.59 [0.51, 0.69] | 1.08 [0.93, 1.23] | 1.41 [1.32, 1.51] | 1.30 [1.20, 1.42] | 0.61 [0.54, 0.69] | 1.03 [0.92, 1.16] |

Lead enrichment: I 0.87, II 1.10, III 1.05, aVR 1.57, aVL 0.84, aVF 1.09, V1 1.39, V2 1.08, V3 0.87, V4 0.69, V5 0.89, V6 0.90

**pred HYP** (n = 60)

| | TP/baseline | P | PR | QRS | ST | T | unknown |
|---|---|---|---|---|---|---|---|
| \|ΔIG\| share | 9.6% | 5.0% | 5.4% | 47.9% | 14.7% | 11.4% | 6.2% |
| \|x − b\| share | 17.9% | 6.3% | 3.9% | 38.3% | 11.8% | 13.9% | 7.8% |
| enrichment | 0.53 [0.47, 0.61] | 0.79 [0.70, 0.89] | 1.37 [1.26, 1.49] | 1.25 [1.19, 1.31] | 1.24 [1.16, 1.33] | 0.82 [0.74, 0.89] | 0.79 [0.68, 0.89] |

Lead enrichment: I 0.93, II 1.11, III 1.03, aVR 1.57, aVL 0.88, aVF 1.04, V1 1.29, V2 0.99, V3 0.83, V4 0.70, V5 0.99, V6 0.99



#### Pre-registered hypotheses

Verdict: holds if the enrichment CI lies above 1, contradicted if below 1, otherwise inconclusive.

| id | class | hypothesis | \|ΔIG\| share | \|x − b\| share | enrichment [95% CI] | verdict | pred ∧ true: enrichment [CI], verdict |
|---|---|---|---|---|---|---|---|
| H1a | MI | ST enriched | 13.8% | 11.8% | 1.17 [1.08, 1.27] | **holds** | 1.20 [1.09, 1.32] (n=44), holds |
| H1b | MI | T enriched | 12.3% | 15.5% | 0.80 [0.69, 0.92] | **contradicted** | 0.81 [0.67, 0.95] (n=44), contradicted |
| H2a | STTC | ST enriched | 16.0% | 13.3% | 1.20 [1.12, 1.29] | **holds** | 1.21 [1.12, 1.32] (n=44), holds |
| H2b | STTC | T enriched | 9.4% | 11.7% | 0.80 [0.72, 0.90] | **contradicted** | 0.74 [0.64, 0.85] (n=44), contradicted |
| H3 | CD | QRS enriched | 47.7% | 33.8% | 1.41 [1.32, 1.51] | **holds** | 1.41 [1.30, 1.53] (n=46), holds |
| H4 | HYP | QRS in precordial leads V1–V6 enriched | 30.0% | 25.0% | 1.20 [1.14, 1.26] | **holds** | 1.18 [1.12, 1.26] (n=46), holds |

## 6. Model-randomization sanity check



Spearman ρ between trained-model and randomized-model cell attributions (median [IQR] over records). Same target classes as the trained model. Amplitude does not use the model (ρ = 1 by construction); random is ρ between two independent random cell scorings.

**|attribution| per cell**

| stage | ΔIG | IG (pred) | Grad×Input | Amplitude (model-free) | Random reference |
|---|---|---|---|---|---|
| trained | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| +classifier | 0.95 [0.93, 0.97] | 0.95 [0.92, 0.96] | 0.94 [0.91, 0.96] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +transformer.layers.1 | 0.95 [0.93, 0.97] | 0.94 [0.92, 0.96] | 0.94 [0.91, 0.96] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +transformer.layers.0 | 0.72 [0.60, 0.82] | 0.73 [0.61, 0.81] | 0.82 [0.72, 0.88] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +backbone.stage4 | 0.70 [0.58, 0.82] | 0.71 [0.59, 0.81] | 0.79 [0.68, 0.86] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +backbone.stage3 | 0.73 [0.59, 0.83] | 0.73 [0.59, 0.81] | 0.79 [0.69, 0.86] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +backbone.stage2 | 0.69 [0.56, 0.80] | 0.69 [0.58, 0.79] | 0.75 [0.64, 0.83] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +backbone.stage1 | 0.76 [0.65, 0.84] | 0.76 [0.66, 0.83] | 0.77 [0.67, 0.84] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |

**signed attribution per cell**

| stage | ΔIG | IG (pred) | Grad×Input | Amplitude (model-free) | Random reference |
|---|---|---|---|---|---|
| trained | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| +classifier | -0.08 [-0.36, 0.27] | 0.06 [-0.13, 0.21] | -0.13 [-0.35, 0.10] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +transformer.layers.1 | -0.09 [-0.38, 0.28] | 0.05 [-0.14, 0.23] | -0.11 [-0.36, 0.10] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +transformer.layers.0 | 0.01 [-0.09, 0.13] | 0.08 [-0.04, 0.17] | 0.05 [-0.07, 0.16] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +backbone.stage4 | -0.09 [-0.21, 0.02] | -0.09 [-0.19, 0.04] | -0.05 [-0.15, 0.05] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +backbone.stage3 | 0.01 [-0.10, 0.11] | -0.02 [-0.11, 0.07] | -0.02 [-0.12, 0.06] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +backbone.stage2 | -0.01 [-0.10, 0.08] | -0.01 [-0.10, 0.08] | -0.02 [-0.10, 0.06] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |
| +backbone.stage1 | 0.02 [-0.07, 0.10] | 0.01 [-0.08, 0.10] | 0.01 [-0.08, 0.08] | 1.00 [1.00, 1.00] | 0.01 [-0.07, 0.08] |




## 7. Robustness



Default: channel-mean baseline, clean input. Spearman ρ over cells, median [IQR]. Noise: white Gaussian, per-lead SNR; target classes kept fixed; cells from the clean-signal delineation.

**|attribution| per cell**

| setting | ΔIG | IG (pred) | Grad×Input | Amplitude |
|---|---|---|---|---|
| baseline zero | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] | – | 1.00 [1.00, 1.00] |
| baseline blur | 0.83 [0.76, 0.87] | 0.82 [0.75, 0.88] | – | 0.84 [0.77, 0.90] |
| noise 30 dB | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.98] | 1.00 [1.00, 1.00] |
| noise 20 dB | 0.98 [0.97, 0.99] | 0.98 [0.97, 0.99] | 0.93 [0.88, 0.95] | 1.00 [1.00, 1.00] |
| noise 10 dB | 0.94 [0.91, 0.96] | 0.94 [0.91, 0.96] | 0.87 [0.80, 0.91] | 0.98 [0.97, 0.99] |

**signed attribution per cell**

| setting | ΔIG | IG (pred) | Grad×Input | Amplitude |
|---|---|---|---|---|
| baseline zero | 0.97 [0.95, 0.99] | 0.97 [0.94, 0.99] | – | 1.00 [1.00, 1.00] |
| baseline blur | 0.42 [0.30, 0.53] | 0.39 [0.25, 0.51] | – | 0.84 [0.77, 0.90] |
| noise 30 dB | 0.98 [0.96, 0.99] | 0.98 [0.96, 0.99] | 0.78 [0.65, 0.87] | 1.00 [1.00, 1.00] |
| noise 20 dB | 0.91 [0.86, 0.94] | 0.92 [0.87, 0.94] | 0.59 [0.46, 0.69] | 1.00 [1.00, 1.00] |
| noise 10 dB | 0.67 [0.59, 0.77] | 0.69 [0.60, 0.77] | 0.36 [0.23, 0.47] | 0.98 [0.97, 0.99] |

Predicted class changed by the noise: 30 dB 1.7%, 20 dB 5.0%, 10 dB 12.7%


## 8. Runner-up statistics

Fold 10 (subset T and whole fold):


Runner-up calibrated probability < 0.1: subset 14.0% (by predicted class: NORM 58%, MI 8%, STTC 3%, CD 0%, HYP 0%); whole fold 10: 27.9% (NORM 53%, MI 4%, STTC 3%, CD 4%, HYP 0%). Subset runner-up probability quantiles (10/25/50/75/90%): 0.08, 0.18, 0.35, 0.53, 0.77. Confusable class equals the runner-up in 30% of records (ΔIG-vs-confusable = ΔIG there).


Fold 9 (used to decide the rule and the confusable map; source `results_term/faithfulness/fold9_runner_up.md`):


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

## 9. Delineation quality: ok vs partial (and per predicted class)



ΔIG advantage on the common margin target (positive = ΔIG better) [95% CI], channel-mean replacement.

| group | n | deletion vs amplitude | insertion vs amplitude | deletion vs random | insertion vs random | deletion vs IG (pred) | insertion vs IG (pred) |
|---|---|---|---|---|---|---|---|
| all | 300 | 3.09 [2.75, 3.44] | 2.72 [2.45, 3.00] | 3.96 [3.70, 4.21] | 3.65 [3.44, 3.88] | 0.67 [0.51, 0.84] | 0.50 [0.36, 0.66] |
| quality ok | 262 | 3.27 [2.91, 3.64] | 2.77 [2.45, 3.06] | 4.14 [3.86, 4.41] | 3.71 [3.46, 3.95] | 0.70 [0.51, 0.88] | 0.50 [0.34, 0.67] |
| quality partial | 38 | 1.88 [1.16, 2.62] | 2.34 [1.86, 2.82] | 2.76 [2.18, 3.35] | 3.27 [2.87, 3.72] | 0.50 [0.12, 0.88] | 0.51 [0.25, 0.77] |
| pred NORM | 60 | 3.36 [2.72, 4.03] | 3.58 [2.67, 4.56] | 5.36 [4.85, 5.88] | 4.95 [4.30, 5.59] | 0.35 [0.05, 0.64] | 0.16 [-0.25, 0.54] |
| pred MI | 60 | 2.06 [1.12, 3.02] | 3.35 [2.84, 3.89] | 3.92 [3.18, 4.65] | 3.90 [3.49, 4.34] | 0.54 [0.11, 0.97] | 0.59 [0.32, 0.86] |
| pred STTC | 60 | 4.28 [3.67, 4.87] | 2.08 [1.51, 2.61] | 3.41 [2.99, 3.84] | 1.74 [1.26, 2.20] | 1.11 [0.77, 1.44] | 0.60 [0.26, 0.93] |
| pred CD | 60 | 4.01 [3.18, 4.78] | 3.45 [2.98, 3.94] | 4.02 [3.42, 4.57] | 3.59 [3.19, 4.00] | 0.70 [0.25, 1.12] | 0.62 [0.32, 0.95] |
| pred HYP | 60 | 1.77 [0.96, 2.59] | 1.11 [0.67, 1.55] | 3.11 [2.54, 3.67] | 4.10 [3.64, 4.53] | 0.66 [0.31, 1.04] | 0.55 [0.23, 0.89] |
| pred NORM, ok | 58 | 3.32 [2.63, 4.02] | 3.61 [2.72, 4.52] | 5.41 [4.85, 5.92] | 4.98 [4.31, 5.71] | 0.33 [0.02, 0.63] | 0.19 [-0.20, 0.58] |
| pred NORM, partial (n < 10: not interpreted) | 2 | 4.50 [3.28, 5.72] | 2.78 [-1.12, 6.69] | 3.99 [3.72, 4.25] | 3.96 [3.33, 4.59] | 0.86 [-0.06, 1.78] | -0.70 [-1.15, -0.24] |
| pred MI, ok | 52 | 2.23 [1.22, 3.29] | 3.24 [2.66, 3.86] | 4.11 [3.32, 4.91] | 3.84 [3.39, 4.31] | 0.54 [0.05, 1.00] | 0.58 [0.28, 0.88] |
| pred MI, partial (n < 10: not interpreted) | 8 | 1.00 [-0.80, 2.80] | 4.07 [2.90, 5.13] | 2.67 [1.16, 4.46] | 4.30 [3.25, 5.46] | 0.55 [-0.04, 1.13] | 0.67 [0.30, 1.11] |
| pred STTC, ok | 54 | 4.30 [3.70, 4.96] | 2.04 [1.39, 2.65] | 3.39 [2.97, 3.86] | 1.66 [1.14, 2.19] | 1.07 [0.73, 1.43] | 0.66 [0.30, 1.05] |
| pred STTC, partial (n < 10: not interpreted) | 6 | 4.01 [1.92, 6.07] | 2.45 [1.97, 2.99] | 3.59 [2.19, 4.78] | 2.39 [1.29, 3.73] | 1.48 [0.60, 2.36] | 0.04 [-0.52, 0.53] |
| pred CD, ok | 48 | 4.35 [3.42, 5.32] | 3.68 [3.12, 4.27] | 4.26 [3.60, 4.95] | 3.79 [3.34, 4.23] | 0.69 [0.14, 1.24] | 0.63 [0.29, 1.00] |
| pred CD, partial | 12 | 2.64 [1.41, 3.81] | 2.54 [1.96, 3.18] | 3.04 [2.26, 3.74] | 2.82 [2.12, 3.68] | 0.70 [0.22, 1.31] | 0.58 [0.01, 1.16] |
| pred HYP, ok | 50 | 2.15 [1.21, 3.10] | 1.22 [0.70, 1.71] | 3.37 [2.80, 3.97] | 4.24 [3.75, 4.75] | 0.88 [0.53, 1.25] | 0.49 [0.09, 0.88] |
| pred HYP, partial | 10 | -0.15 [-1.35, 1.40] | 0.55 [-0.27, 1.17] | 1.76 [0.39, 2.89] | 3.38 [2.81, 4.05] | -0.44 [-1.44, 0.51] | 0.84 [0.32, 1.32] |
