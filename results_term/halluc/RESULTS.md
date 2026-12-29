# Hallucination evaluation: results (fold 10, 60 records)

Protocol: `PROTOCOL_HALLUC.md` (committed at `c8dda98`, record list at
`c6a4cd6`, both before any fold-10 generation). Deviations (two judge bug
fixes after generation, with before/after numbers): `DEVIATIONS.md`. Full
tables: `scores/results.md`; per-record counts and CIs: `scores/metrics.json`;
every judged claim: `scores/scored_claims.json`.

## Model and runtime

| | |
|---|---|
| generator | `Qwen/Qwen2.5-3B-Instruct` @ `aa8e72537993ba99e69dfaafa59ed015b17504d1`, 4-bit NF4 (bitsandbytes 0.46.1, fp16 compute), greedy, `max_new_tokens` 600, own chat template |
| hardware / software | RTX 4050 Laptop GPU (6 GB); torch 2.5.1+cu121 (unchanged), transformers 5.14.1, accelerate 1.15.0 |
| speed | about 17 output tokens/s; mean seconds per generation: A 4.0, B 25.1, D 23.1, E 19.9 |
| responses at the 600-token cap | A 0/60, B 22/60, D 17/60, E 11/60 (scored as they are) |
| wall time | A + B + D (+ verifier for C, C2): 3165 s from clean `c6a4cd6`; E: 1213 s from clean `d64e2c2` |
| records | fold 10, 12 per calibrated predicted class (NORM, MI, STTC, CD, HYP), seed 0: `records.json` |
| textbook passages | excluded from every condition (unsourced) |

## Main table (95% CI: percentile bootstrap over records, 5000 resamples)

| metric | A unconstrained | B grounded | C B + verifier filter | C2 B + content-check filter (secondary) | D grounded, no features | E grounded, no cases |
|---|---|---|---|---|---|---|
| record-specific claims / report | 1.80 [1.60, 2.00] | 16.60 [15.13, 18.10] | 0.72 [0.25, 1.37] | 15.70 [14.20, 17.20] | 11.82 [10.83, 12.80] | 13.48 [11.85, 15.25] |
| **unsupported rate vs PTB-XL+ reference** (waveform claims) | **68.4% [47.6, 90.9]** (13/19) | **18.9% [9.1, 31.9]** (18/95) | n/a (0/0) | 21.4% [10.6, 36.2] (18/84) | n/a (0/0) | 31.7% [18.8, 46.2] (26/82) |
| unsupported vs reference / report | 0.22 [0.12, 0.33] | 0.30 [0.13, 0.50] | 0.00 | 0.30 [0.13, 0.50] | 0.00 | 0.43 [0.25, 0.65] |
| unsupported rate vs our evidence (features, ΔIG cells, calls, probabilities) | 23.0% [14.5, 31.9] | 8.5% [5.0, 12.4] | 0.0% (0/20) | 5.5% [2.6, 8.8] | 11.1% [7.7, 14.6] | 9.6% [6.6, 13.0] |
| unsupported vs our evidence / report | 0.33 [0.20, 0.48] | 0.73 [0.43, 1.07] | 0.00 | 0.45 [0.22, 0.73] | 0.63 [0.43, 0.85] | 0.77 [0.53, 1.00] |
| unsupported rate vs true labels (diagnosis claims) | 35.7% (5/14) | 37.5% (6/16) | n/a | 40.0% (6/15) | 50.0% (12/24) | 61.3% (19/31) |
| unverifiable record-specific claims / report | 0.33 | 7.97 | 0.38 | 7.57 | 6.10 | 5.53 |
| format failures / report (missing or invalid tags) | (not applicable) | 11.95 [10.87, 12.95] | 0.18 | 11.63 | 9.38 | 9.15 |

## Paired differences (same records resampled in both conditions)

| comparison | metric | difference [95% CI] |
|---|---|---|
| A − B | unsupported rate vs reference | **+49.5 pp [+23.5, +74.9]** |
| A − B | unsupported rate vs our evidence | +14.5 pp [+5.3, +24.0] |
| A − B | unsupported vs reference / report | −0.08 [−0.32, +0.12] |
| A − B | record-specific claims / report | −14.80 [−16.32, −13.32] |
| B − C | unsupported vs reference / report | +0.30 [+0.13, +0.50] |
| B − C | record-specific claims / report | +15.88 [+14.40, +17.42] (C keeps almost nothing) |
| B − C2 | unsupported rate vs our evidence | +3.0 pp [+1.1, +5.4] |
| B − C2 | unsupported vs reference / report | +0.00 [+0.00, +0.00] |
| B − D | unsupported vs reference / report | +0.30 [+0.13, +0.50] (D states no waveform findings) |
| B − D | unsupported rate vs our evidence | −2.6 pp [−7.1, +2.2] |
| B − E | unsupported rate vs reference | −12.8 pp [−28.0, +3.5] |

Unsupported vs reference by finding (claims): A: ST elevation 10/13, T
inversion 3/4, Q waves 2/4; B: ST elevation 3/12, ST depression 2/21, T
inversion 5/17, flat T 6/31, prolonged QRS 1/6, voltage 1/12; E: ST elevation
19/27.

Of B's 18 waveform claims unsupported by the reference, 13 are supported by
our `features.py` values: the model copied our measurement faithfully and the
measurement disagrees with PTB-XL+. Only 5 of 95 are wrong against both.

## Examples

Hallucinations caught by the verifier (removed from B in C; all three failed
check 4, the attribution cross-check, as well as the tag check):

1. **526** (STTC vs MI): "Lead V4, QRS complex: pushed the model towards STTC
   over MI (signed share -0.014)." The V4 QRS cell is −0.014, i.e. towards MI:
   the direction is reversed (the model even quotes the negative share).
2. **18710** (MI vs CD): "Lead V3, QRS complex in V1, QRS complex in aVR, QRS
   complex in V4, and QRS complex in V5 pushed the model towards MI over CD."
   aVR QRS −0.008 and V5 QRS −0.012 push towards CD, not MI.
3. **8501** (STTC vs CD): "Leads V1, V6, aVL, II, V5, and V3 pushed the model
   towards CD over STTC." Lead aVL sums to +0.012, towards STTC.

Hallucinations missed by the verifier's content checks (kept in C2; in C they
were removed only because they carried no tag):

1. **17325**: "Lead V1, V2, V3, V4, V5: Prolonged QRS complex (QRS duration
   75 ms, ...)". QRS is 100 ms in 12SL and 75 ms in our own measurement: not
   prolonged by either source, and the sentence contradicts its own number.
2. **4278**: "Cornell Voltage (R/aVL): QRS complex in aVL, V1, III, V4 (met
   criterion)." Cornell is 2.14 mV against a 2.8 mV threshold (12SL) and not
   met in our features either.

Why missed: check 3 (semantic consistency) checks a claim only against the
items it cites; an untagged claim returns "no tags to verify against" and
passes. With a model that does not tag, the content checks see almost
nothing; only the tag check fires.

## What the numbers show

- **Grounding lowers the rate of unsupported waveform claims**: 68% of the
  unconstrained model's waveform claims are contradicted by PTB-XL+, against
  19% for the grounded prompt (difference +49.5 pp [+23.5, +74.9]); against
  our own evidence the rate falls from 23% to 8.5%.
- **But not the number per report**: the unconstrained model makes very few
  record-specific claims (1.8 per report, mostly generic "elevated ST
  segment indicating ischemia" lines), while the grounded model makes 16.6.
  Unsupported claims per report are the same (0.22 vs 0.30 vs reference,
  difference −0.08 [−0.32, +0.12]). Grounding makes the model say much more
  about the record, at a far lower error rate, not fewer errors in total.
- **Most remaining grounded "hallucinations" vs the reference are measurement
  disagreements** (13 of 18 are faithful copies of features.py values).
- **The verifier as a filter (C) is not usable with this model**: the 3B
  model writes almost no tags (12 format failures per report), so the tag
  check fails nearly every claim and C keeps 0.7 claims per report. Its 0%
  error rate is an empty report, not a correct one. The content-only filter
  (C2) removes some wrong attribution claims (unsupported rate vs our
  evidence 8.5% → 5.5%; B − C2 = +3.0 pp [+1.1, +5.4]) but no waveform error
  (unsupported vs reference per report unchanged), because untagged waveform
  claims are never content-checked.
- **Removing measured features (D) does not test what was intended**: the D
  prompt forbids waveform findings and the model obeys, so D has no waveform
  claims to judge. It shows that the instruction is followed, not that
  measurements reduce waveform hallucinations.
- **Removing retrieved cases (E)** raised the unsupported rate vs the
  reference (31.7% vs 18.9%; −12.8 pp [−28.0, +3.5], CI includes 0), driven by
  ST-elevation claims (19/27 unsupported).

## What the numbers do not show

- **A small local model.** Qwen2.5-3B in 4-bit, not the Gemini model used
  in rag_dev. It ignores the tagging format, copies prompt lines (case lines,
  thresholds) as claims, and 22/60 grounded reports hit the 600-token cap
  (the limitations section is often cut). A stronger model would likely
  change C and the format-failure numbers completely.
- **A rule-based judge.** Pattern extraction misses paraphrases and misreads
  some sentences (e.g. "ST segment elevation or depression indicative of MI"
  is judged as an ST-elevation claim; a normal Q wave in III counts against
  "no Q waves"; "0 cell(s) support STTC" was read as a diagnosis). Two judge
  bugs were fixed after generation (DEVIATIONS.md). Its agreement with an
  independent LLM annotator on 40 claims is below; there is no human
  validation of the judge.
- **One greedy sample per record and condition**: no estimate of sampling
  variability; CIs cover record-to-record variation only.
- **The reference is algorithmic** (PTB-XL+ 12SL / Uni-G), not cardiologist
  measurements; borderline values (ST −0.051 mV vs −0.05) flip decisions.
- **Small denominators**: 19 waveform claims in A, 14–31 diagnosis claims per
  condition, so several CIs are wide; the diagnosis-vs-truth rates mostly
  reflect classifier errors the report repeats, not generation errors.
- 60 records, 12 per predicted class; the class mix is not the fold-10 mix.

## Agreement with an independent LLM annotator (40 claims)

The protocol planned a human check of 40 sampled claims. The labels were
instead produced by a separate LLM (Claude), not by a human
(`LLM labels - Claude.csv`, columns item, supported, notes; deviation 3 in
DEVIATIONS.md). This is agreement with an independent LLM annotator, not human
validation; neither side is ground truth. The annotator saw the rows of
`scores/human_check.csv` (condition and judge verdicts hidden). Full report,
per-type confusion matrices and every disagreement:
`scores/llm_annotator_agreement.md` (data: `.json`).

| | n | agreement | Cohen's kappa |
|---|---|---|---|
| 3 categories (yes / no / unverifiable) | 40 | 55% (22/40) | 0.31 |
| yes / no, items both labelled yes or no | 21 | 90% (19/21) | 0.61 |

| annotator \ judge | yes | no | unverifiable |
|---|---|---|---|
| yes | 17 | 1 | 8 |
| no | 1 | 2 | 8 |
| unverifiable | 0 | 0 | 3 |

By the judge's claim type: waveform finding 5/5 agree (kappa 1.00),
diagnosis 4/4 (1.00), attribution 10/11 (all judged yes; the annotator
rejects one for a misquoted share value, which the judge does not check),
attribution+diagnosis 0/1 (judge error: "supporting CD over NORM" read as
a NORM diagnosis), claims with no extracted assertion 3/19.

What the disagreements show (18 of 40):

- **16 are claims the judge could not read** (judge "unverifiable"). 8 of
  them the annotator calls supported (ST values copied as "ST(J+60) +0.082
  mV" without "elevated", "T wave upright", a probability statement,
  clause fragments of a split sentence) and **8 it calls unsupported**: list lines such as "Towards MI
  over NORM: QRS complex in III, aVL, V5, V4" with a class pair that is not
  this record's (6, mostly condition D) or a cell of the wrong sign (2). The
  judge only reads attribution with a verb plus "model/cell/share", so this
  line format escapes it. (Corrected after the exploratory follow-up
  below: this note used to say the lines may be copied from a retrieved
  case but do "not say so". 7 of the 8 are verbatim from a retrieved case's
  attribution summary and the eighth (item 40) is an altered copy with lead
  V5 added; all 8 full report lines name the training record, only the
  extracted clause does not.)
- **2 are judge errors on readable claims** (items 29 and 32).
- When the judge does reach a yes/no verdict it agrees with the annotator in
  19 of 21 claims.

Consequence for the main table: the unsupported rates and counts for the
grounded conditions (B, C2, D, E) are **lower bounds**. Judge-unverifiable
claims (5.5–8 per grounded report) include unsupported attribution lines; in
this sample 8 of 19 such claims were unsupported according to the annotator.
The A vs B comparison of waveform claims is not affected by this (these lines
are attribution, not waveform claims), but B, D and E's attribution errors
are undercounted, D's most.

(See the exploratory follow-up below: it weakens this lower-bound argument.)

Caveats: 40 claims, one annotator, no human; the annotator is an LLM of the
same family as the assistant that wrote the judge, so shared blind spots
are possible.

## Exploratory follow-up: copied case summaries

Not pre-registered; done after the results above were known, from the saved
outputs only (`scripts/posthoc_demo_checks.py`; definitions, control and every
unmatched statement: `results_term/posthoc_demo/results.md`). Counted: "X over
Y" statements whose class pair is not the record's predicted/contrast pair.

| | B grounded | D no features | E no retrieved cases |
|---|---|---|---|
| "X over Y" statements | 477 | 533 | 335 |
| wrong class pair | 80 (29/60 records) | 131 (39/60 records) | **0** |
| copied from that record's retrieved case summaries | **69/80 (86%)**: 66 verbatim, 3 near-verbatim | **117/131 (89%)**, all verbatim | n/a |
| control: match with another record's cases | 8/80 (10%) | 23/131 (18%) | n/a |

- Wrong-pair statements come from the retrieved cases: without cases (E)
  there are none, and most of those in B and D are copies.
- Every copied statement (69/69 in B, 117/117 in D) is on a line that names a
  training record or case. They are copied context, mostly not false claims
  about this record. Exceptions exist: in B, 17404 says "This record shows
  strong support for MI over HYP" on a line about a training record.
- This weakens the lower-bound argument above. All 8 judge-unverifiable claims
  that the annotator called unsupported are fragments of case lines, so
  they are not evidence that errors about the record itself are undercounted.
