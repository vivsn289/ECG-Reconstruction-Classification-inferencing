# EXPLORATORY, POST-HOC analysis: signed ΔIG by contrast pair

**Status: exploratory, post hoc.** It is not part of the pre-registered faithfulness protocol.
`PROTOCOL.md` and `results_term/frozen/FROZEN.md` are unchanged. No model is run on fold 10: the fold-10
numbers come from the SAVED attributions of the single fold-10 faithfulness run
(`fold10/raw.npz`, commit `1144ad7`). Development is on fold 9. Nothing here is tuned, and no fold-10
number may be read as confirmatory.

Code: `scripts/exploratory_signed_evidence.py`. Outputs: `exploratory/fold9_pairs.{md,json}` and
`exploratory/fold10_pairs.{md,json}`.

## 1. Motivation (from the fold-10 faithfulness run)

- |ΔIG| per cell tracks amplitude (ρ 0.79 with |x − b|) and survives full model randomization
  (ρ 0.76).
- Signed ΔIG decorrelates as soon as the head is randomized (ρ ≈ 0).
- |ΔIG| enrichment is nearly identical across predicted classes, NORM included.

So whatever model-specific information exists should be in the sign.

## 2. Quantity

For a record, its contrast (predicted class P vs contrast class C), and segment type t:

    net evidence share_t = Σ_leads ΔIG(lead, t) / Σ_all cells |ΔIG|

Here ΔIG = IG(P) − IG(C), with the channel-mean baseline, 256 steps, and the same 7 cell types as
PROTOCOL.md §3. Positive means segment t supports P over C. The 7 shares add up to the record's net
ΔIG over its total |ΔIG|, a number between −1 and 1.

Also reported:
- "precordial QRS": the QRS cells of V1–V6 only.
- For the most-supporting segment (the type with the highest mean share in the pair), the 3 leads
  with the highest mean per-lead share.

Two views per pair:

- **net share**, mean over the pair's records [95% bootstrap CI, 2000 resamples, seed 0];
- **pair − pooled**: the pair's mean minus the class-balanced pooled mean (the mean of the 5
  predicted-class means, so fold 9, which is mostly NORM, and fold 10, which is balanced, use the same
  reference). The CI covers the pair's records only (the pooled mean is treated as fixed).

Why the second view: margins are positive by construction, so net ΔIG tends to be positive, and most
segments will "support the predicted class" in every pair. A segment carries **contrast-specific**
evidence only if it supports the predicted class more in this pair than on average.

## 3. Groups

- Main: contrast = runner-up, all records. Fold 9: all records with delineation ok/partial, pairs with
  ≥ 30 records. Fold 10: subset T (300, class-balanced), pairs with ≥ 15 records.
- Confusable variant: contrast = confusable class (PROTOCOL.md §9), only records with runner-up
  probability < 0.1. Same pair-size limits.
- CD wide-QRS check: CD-predicted records split by GE 12SL QRS_Dur_Global > 120 ms vs ≤ 120 ms. For
  each group: ST and QRS net share and |ΔIG| share. Overall, plus CD vs NORM and CD vs MI.

## 4. Expectations (fixed before any fold-10 share was computed)

Verdicts on fold 10 for an expected sign: **holds** if the 95% CI is entirely on the expected side of
0, **contradicted** if entirely on the other side, otherwise **inconclusive**.

### 4a. Clinical priors

For each prior, two things are judged: net share > 0, and pair − pooled > 0.

| pair (pred vs contrast) | segment expected to support the predicted class |
|---|---|
| CD vs NORM | QRS |
| NORM vs CD | QRS (a narrow QRS argues for NORM) |
| NORM vs STTC | ST, T |
| STTC vs NORM | ST, T |
| MI vs NORM | ST, QRS (Q waves) |
| NORM vs MI | ST, QRS |
| HYP vs NORM | precordial QRS (voltage) |
| NORM vs HYP | precordial QRS |
| CD vs MI, CD vs STTC, CD vs HYP | QRS |
| HYP vs STTC, HYP vs CD | precordial QRS |
| MI vs STTC | QRS (Q waves separate MI from repolarisation-only changes) |

The same priors apply to the confusable variant when its pair matches (e.g. NORM vs MI).

### 4b. Fold-9 data-driven expectations

Every (pair, segment) whose fold-9 CI excludes 0, in either view, is an expectation that fold 10 shows
the same sign. They are generated mechanically from `exploratory/fold9_pairs.json`, which was
committed together with this file before fold 10 was computed, and judged by the rule above. With
n = 15–33 per fold-10 pair, many will be inconclusive; inconclusive means "not replicated at this
sample size", not "refuted".

### 4c. CD wide-QRS check

If the R ± 120 ms QRS cap pushes terminal-QRS evidence into ST cells, CD-predicted records with 12SL
QRS > 120 ms should show a higher ST net share and ST |ΔIG| share than CD-predicted records with
QRS ≤ 120 ms. This is checked on both folds.

## 5. Fold-9 results summary

Written after the fold-9 run and BEFORE any fold-10 share was computed. Full tables:
`exploratory/fold9_pairs.md`. Fold 9: 2137 records (9 with failed delineation excluded); 15 runner-up
pairs and 1 confusable pair with ≥ 30 records; ΔIG provenance in `exploratory/fold9_compute.json`.

- **Shares are small.** Total net share is −0.09 to +0.12: positive and negative evidence largely
  cancel within a record.
- **The sign is relative to the baseline.** Net ΔIG = margin(x) − margin(baseline). A negative total
  (STTC vs MI, STTC vs HYP, STTC vs NORM, STTC vs CD) means the flat baseline already favoured the
  predicted class more than the real ECG does. "Supports the predicted class" therefore means "moves
  the margin toward it relative to a flat signal".
- **Mirror pairs often agree on direction, whatever the predicted side.**
  - QRS favours MI over STTC: MI vs STTC +0.099, STTC vs MI −0.054.
  - QRS and T favour NORM over STTC: NORM vs STTC +0.046 / +0.051; STTC vs NORM −0.031 / −0.012.
  - QRS favours NORM over HYP when NORM is predicted (+0.034); HYP-predicted pairs are too small on
    fold 9.

  A segment that points to the same class in both orderings encodes the pair, not "whatever was
  predicted". This is the strongest sign of contrast-specific evidence on fold 9.
- **Clinical priors on fold 9:**
  - Hold: CD vs NORM QRS (+0.044); NORM vs CD QRS (+0.020); MI vs NORM QRS (+0.038); MI vs STTC QRS
    (+0.099); CD vs MI / STTC / HYP QRS; NORM vs STTC T (+0.051).
  - Do not hold: MI vs NORM ST (−0.002, CI includes 0); NORM vs STTC ST (+0.001, CI includes 0);
    STTC vs NORM ST and T (both negative).
- **CD wide-QRS check (fold 9):**
  - 12SL QRS > 120 ms (n = 130): ST net share +0.006 [+0.001, +0.011]; ST |ΔIG| share 21.3%.
  - QRS ≤ 120 ms (n = 182): ST net share −0.005 [−0.008, −0.002]; ST |ΔIG| share 14.7%.

  The QRS net share falls correspondingly (0.028 vs 0.043). This is the direction 4c predicts.

Mechanical fold-9 expectations for fold 10 (§4b) are every (pair, segment) with a fold-9 CI excluding
0 in `exploratory/fold9_pairs.json`. They are judged only for the 8 runner-up pairs and 1 confusable
pair that reach n ≥ 15 in subset T. Pairs that cannot be tested on fold 10 (n < 15 in T): CD vs NORM
(12), MI vs NORM (13), NORM vs MI (14), NORM vs HYP (13), CD vs STTC (11), and the rest.

## 6. Fold-10 results (exploratory; from saved attributions, no model run)

Written after `exploratory/fold10_pairs.md` was produced. §1–§5 above were committed (`1e0854a`)
before that. The only code change in between is a display bug fix in the priors table (eager
`dict.get` default); no number or rule changed.

Subset T (class-balanced, 300 records): 10 runner-up pairs and 1 confusable pair (NORM vs MI, 35
records with runner-up < 0.1) have n ≥ 15.

**Clinical priors (§4a), 9 testable of 18 (+2 in the confusable variant):**

| pair | segment | net share > 0 | above pooled |
|---|---|---|---|
| MI vs STTC | QRS | holds (+0.089) | holds |
| HYP vs STTC | precordial QRS | holds (+0.055) | holds |
| NORM vs STTC | T | holds (+0.055) | holds |
| NORM vs CD | QRS | holds (+0.012) | inconclusive |
| STTC vs NORM | ST | holds, barely (+0.007 [+0.000, +0.014]) | inconclusive |
| STTC vs NORM | T | **contradicted** (−0.015) | **contradicted** |
| NORM vs STTC | ST | inconclusive | inconclusive |
| HYP vs NORM | precordial QRS | inconclusive | inconclusive |
| CD vs MI | QRS | inconclusive | inconclusive |
| NORM vs MI (confusable) | QRS | holds (+0.030) | inconclusive |
| NORM vs MI (confusable) | ST | inconclusive | inconclusive |

Not testable on fold 10 (n < 15): CD vs NORM, MI vs NORM, NORM vs MI (runner-up), NORM vs HYP,
CD vs STTC/HYP, HYP vs CD.

**Fold-9 data-driven expectations (§4b):**
- Net share: 49 expectations, holds 29, inconclusive 19, contradicted 1 (STTC vs NORM ST: −0.006 on
  fold 9, +0.007 on fold 10).
- Pair − pooled: 48 expectations, holds 25, inconclusive 23, contradicted 0.
- Confusable NORM vs MI: net share 5/7 hold; pair − pooled 2/7 hold; none contradicted.

**CD wide-QRS (§4c), fold 10:**
- 12SL QRS > 120 ms (n = 19): ST |ΔIG| share 18.6% [14.1, 24.3].
- QRS ≤ 120 ms (n = 41): 15.6% [13.8, 17.4].
- Same direction as fold 9, but the CIs overlap. The ST net share is equal (+0.005 in both groups).
- Only 1 CD vs NORM record has a wide QRS, so the CD vs NORM QRS pattern (fold 9) comes from
  narrow-QRS CD records and is not explained by the truncation.

**Reading.** Grouped by contrast, the sign of ΔIG carries reproducible, contrast-specific evidence,
mostly in the QRS:
- QRS favours MI over STTC and HYP over STTC.
- The T wave favours NORM over STTC.
- No pair-specific (pair − pooled) expectation was contradicted.

Often the direction is fixed by the pair, not by the predicted side: in STTC-predicted records the T
wave and the QRS still point towards NORM, MI and HYP. Effects are small (a few % of the record's
|ΔIG|). ST carries almost no net evidence in any pair, contrary to the MI/STTC priors. None of this
shows clinical correctness; the sign is relative to a flat baseline.
