# Hallucination evaluation: protocol

Written and committed BEFORE any evaluation generation (fold 10). Nothing in
this evaluation is tuned on fold 10. The classifier (`bce_full_seed42`),
calibration, thresholds, delineation and measured features (v2) are frozen
(`results_term/frozen/FROZEN.md`; features: `results_term/features/validation.md`).

## Question

Does grounding (signed ΔIG evidence, measured features, retrieved cases), and
the verifier used as a filter, reduce record-specific hallucinations in
generated ECG explanations, compared with an unconstrained explanation from the
same model?

## Generator (same for every condition)

- Model: `Qwen/Qwen2.5-3B-Instruct`, revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1`, 4-bit NF4 (bitsandbytes 0.46.1,
  fp16 compute), on an RTX 4050 Laptop GPU (6 GB). torch 2.5.1+cu121,
  transformers 5.14.1, accelerate 1.15.0 (torch unchanged by the installs).
- Decoding: greedy (`do_sample=False`), `max_new_tokens = 600` fixed, the
  model's own chat template (system + user message). One sample per record
  and condition. A response that reaches 600 tokens is scored as it is
  (counted as `max_new_tokens` in the run log).
- Client: `LocalHFClient` (`src_ecg_1d/generation/llm_client.py`); responses
  cached by request hash in `data/cache/llm/`.
- Speed (measured on one real grounded prompt before this protocol was
  committed): 3 fold-9 records (9658, 7023, 946), first generation
  of each prompt: A 2.3–6.5 s (41–124 tokens), B 22.0–35.5 s (422–600
  tokens), D 13.6–30.9 s (260–600 tokens); about 17 output tokens/s, so a
  600-token response takes about 35 s; A + B + D about 60 s per record (2 of
  the 6 grounded responses reached 600 tokens). Peak GPU memory of the ΔIG
  analysis 0.26 GB, about 2 s per record.

## Records

- Fold 10, N = 60 (12 per predicted class), stratified by the calibrated predicted class
  (equal numbers per class: N/5 each), seed 0. Rule: records of fold 10
  grouped by predicted class, each group shuffled with
  `numpy.random.default_rng(0)` (one generator, classes in the order NORM, MI,
  STTC, CD, HYP), first N/5 of each group. The list is in
  `results_term/halluc/records.json`, committed with this protocol.
- N was chosen from the speed test so that conditions A, B and D finish in
  about 75 minutes (N = 60 if possible, else 40): 60 records x about 60 s
  is about 60–70 min, so N = 60.

## Textbook passages are excluded from every condition

The textbook passages in `data/indices/textbook` have no traceable source
(no citation per passage), so a claim resting on them cannot be checked and a
passage could itself be wrong. They are removed from every condition: the
retrieval result is passed to the prompt builder with an empty textbook list
(Block 4 then reads "(No textbook passages retrieved.)" followed by the
retrieved training cases). Retrieved cases come from `data/indices/case_v2`
(folds 1–8 only).

## Conditions (same model, same decoding)

- **A. Unconstrained.** The calibrated probabilities of the 5 classes with
  their thresholds, the classes called positive, and the predicted class
  only; asked: "Explain which ECG findings in this record support the
  diagnosis." No evidence, no measurements, no tags (prompt:
  `scripts/run_halluc.py`, `a_prompt`).
- **B. Grounded.** The current prompt (`PromptBuilder`): prediction block,
  signed ΔIG evidence cells, measured features (Block 3), retrieved cases
  (Block 4, no textbook), the current rules, tags required.
- **C. B + verifier filter.** Post-processing of B only: every claim the
  current verifier (`src_ecg_1d/verification/`, commit of this protocol)
  marks FAIL is removed from the B text by its character span. No
  regeneration.
- **C2 (secondary, added after the fold-9 dry run, before any fold-10
  generation).** B filtered by the verifier's CONTENT checks only (check 3
  semantic consistency, check 4 attribution cross-check); claims failing only
  the tag checks are kept. Reason: in the dry run the 3B model copied the
  evidence but wrote no [E]/[M] tags, so the tag-completeness check failed
  almost every claim and C was nearly empty; C2 separates the content filter
  from the tagging failure. Reported as B vs C2 next to the primary B vs C.
- **D. Grounded without measured features.** As B with Block 3 removed
  (`use_features=False`; the prompt then forbids stating waveform findings).
  Tests whether measurements reduce waveform hallucinations.
- **E. (optional, only if time remains)** As B without retrieved cases.

## Judge (independent; `src_ecg_1d/evaluation/hallucination.py`)

It does not import or reuse the verifier or the generation parser. Rules:

1. **Claims.** Each report is split into lines, sentences (`.!?` followed by a
   capital) and clauses (`;`, while, whereas, but, however, although).
   Heading lines (≤ 6 words without final punctuation and without tags) and
   untagged list headers ending in ":" are not claims. Tags are removed from
   the claim text; the tags of the sentence are kept for the format check.
2. **Record-specific vs general.** A claim is record-specific if it names a
   lead (or a territory followed by "leads/wall": inferior = II, III, aVF;
   lateral = I, aVL, V5, V6; high lateral = I, aVL; anterior = V1–V4; septal =
   V1, V2; anteroseptal = V1–V3; anterolateral = V3–V6, I, aVL; precordial =
   V1–V6; limb = the 6 limb leads), a probability, "this ECG/record/patient/
   tracing", "the model", "observed/measured/present in/seen in", or a
   finding or segment without a generic marker (typically, usually, often,
   can, may, characterised, is defined, is associated, criteria for, ...).
   Otherwise it is general: counted, not scored. A claim about a retrieved
   training case ("training record/case", "similar case", "retrieved case",
   "case C2", "similarity 0.9x") is general: it is not about this record.
3. **Waveform findings** (with negation before the finding in the same span,
   or "is/are not / not met / absent" after it, up to the next different
   finding): ST elevation, ST depression, "ST changes" (either), T inversion,
   flat T, prolonged/wide QRS or bundle branch block (a stated QRS duration
   ≥ 120 ms counts as prolonged, < 120 ms as not prolonged; "normal/narrow
   QRS" as not prolonged), LVH voltage criteria (Sokolow-Lyon / Cornell
   checked separately when named), Q waves. The leads of a finding are those
   between the neighbouring findings or polarity words (upright, positive,
   biphasic, within limits).
   - Reference (independent): PTB-XL+. ST at J+60 from Uni-G (ST_Amp +
     0.75 (ST_Amp80ms − ST_Amp)); elevation ≥ the Fourth Universal Definition
     threshold of the lead (0.10 mV; V2–V3: 0.15 women, 0.25 men < 40, 0.20
     otherwise); depression ≤ −0.05 mV. T polarity from Uni-G T+/T−
     (upright ≥ +0.10, inverted ≤ −0.10, both: biphasic, neither: flat). QRS
     duration from 12SL `QRS_Dur_Global` (prolonged ≥ 120 ms). Voltage from
     12SL amplitudes: Sokolow-Lyon = S V1 + max(R V5, R V6) ≥ 3.5 mV; Cornell
     = R aVL + S V3 ≥ 2.8 mV (men) / 2.0 mV (women). Pathological Q wave
     (Uni-G): Q duration ≥ 40 ms or |Q amplitude| ≥ 25% of R amplitude.
   - Ours (separately): the same decisions from `features.py` values (ST
     J+60, T polarity, QRS duration, Sokolow/Cornell met). Q waves are not
     measured by features.py: unverifiable against ours.
   - Decision: with leads named, the claim holds if it is true in at least
     half of the named leads that have a value; with no lead named, a
     positive finding needs at least one lead, a negated finding needs none
     (aVR is excluded from the T-inversion and Q-wave pools). No value:
     unverifiable.
4. **Attribution claims** (an attribution verb — pushed, drove, favoured,
   supports, contributed, argued — together with model / attribution / ΔIG /
   cell / share, and a named lead or segment): direction = the class after
   "towards/for/favouring/supporting". Each named lead is paired with the
   nearest segment mention ("undelineated samples" = no segment); with only
   leads, the lead's summed share; with only segments, the segment's share
   summed over leads. Supported only if every region exists and its signed
   share has the claimed sign with magnitude ≥ 0.01 (positive = towards the
   predicted class, negative = towards the contrast class). A direction
   towards any other class is unverifiable.
5. **Diagnosis claims** (a class name with a positive or negative wording):
   vs our evidence, a class stated present/predicted must be called positive
   (or be the predicted class), a class stated absent/rejected/not positive
   must not be called positive; vs the true labels (separately), only for
   statements about the patient (not about "the model ... predicted/scored"):
   present must be a true label, absent must not. A stated probability (an
   unsigned number in brackets right after the class name, or after
   "probability (of)"; signed attribution shares are not probabilities) must
   be within ±0.015 of the calibrated probability (vs our evidence).
6. **Claim verdict per source** (reference / ours / evidence / truth):
   unsupported if any assertion is unsupported; supported if all checkable
   ones are; unverifiable if assertions exist but none could be checked; n/a
   if none. "Our evidence" combines ours + evidence. A record-specific claim
   with no checked assertion in any source is counted as unverifiable.

## Metrics (per condition)

- record-specific claims per report; general claims per report;
- **primary: unsupported rate vs the independent reference** = waveform
  claims judged unsupported / waveform claims judged (ratio of sums over
  records), and unsupported claims per report;
- unsupported rate vs our evidence (features, ΔIG cells, calibrated calls,
  probabilities) and per report;
- unsupported rate vs true labels (diagnosis claims);
- unverifiable record-specific claims per report;
- format failures per report (B, C, D): record-specific sentences without a
  tag plus cited tag ids not in the prompt.

**CIs:** percentile bootstrap over records, 5000 resamples, seed 0; for
differences between conditions a PAIRED bootstrap (the same resampled records
in both conditions): A vs B, B vs C, B vs D (and B vs C2, B vs E if run). Reported as
point estimate [95% CI].

## Human check

40 record-specific claims sampled at random (seed 0) across conditions, with
the condition hidden, the reference measurements, our features, the evidence
cells, calibrated calls and true labels shown, and an empty column
supported (yes/no/unverifiable) (`scores/human_check.csv`; key in
`scores/human_check_key.csv`). Agreement with the judge: Cohen's kappa
(3 categories, and yes/no only).

## Procedure

1. Dry run on 3 fold-9 records (not fold 10: 9658, 7023, 946); fix crashes
   only. Two judge extraction bugs found there were fixed before this commit
   (no threshold or rule value changed): the grounded prompt's own format
   "ST(J+60) +0.345 mV (elevated)" was not read as an ST-elevation claim;
   "signed share of +0.022" was read
   as a class probability, and lines copied from a retrieved case ("training
   record 5903; ... model predicted NORM (0.77)") were judged as claims about
   this record.
2. Commit this protocol, the record list and the code.
3. Run fold 10 (`python -m scripts.run_halluc run --fold 10 --seed 0`), from
   a clean tree; then score (`python -m scripts.score_halluc --name halluc`).
4. Any change to the judge after fold-10 generation is reported as a
   deviation with before/after numbers.

## Limits stated in advance

A small local 3B model, a rule-based judge (pattern-based extraction can miss
or misread claims), one greedy sample per record and condition, PTB-XL+
algorithms as the reference (not cardiologist measurements), N records.
