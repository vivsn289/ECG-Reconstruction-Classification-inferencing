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
