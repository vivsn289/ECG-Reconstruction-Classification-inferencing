# Deviations from PROTOCOL_HALLUC.md

## 1. Training-case rule applied per sentence (judge bug fix)

- When: during the fold-10 run (after 10 of 60 records), while crash-checking
  the scorer on the finished records, as the procedure allows.
- What: the protocol says a claim about a retrieved training case is general,
  not about this record. The judge applied that test per CLAUSE, so a case
  line the model copied from the prompt and that is split at ";" ("[C1]
  (similarity 0.99) training record 19807; true labels: STTC; model predicted
  STTC (0.48) contrasted with NORM") lost the "training record" context in
  its later clauses, which were then judged as claims about THIS record (a
  wrong probability, a class not called positive). Now the test is applied
  to the whole sentence the clause belongs to. No threshold or other rule
  changed.
- Effect: reported below as before (judge at `c6a4cd6`, as committed with
  the protocol) and after (this fix), on the same 60 records.

## 2. A "Lead X:" label carries to findings in later clauses (judge bug fix)

- When: after the fold-10 run, while choosing the examples ("caught" / "missed").
- What: grounded reports list measurements as "Lead aVR: ST(J+60) -0.013 mV,
  R 0.05 mV; T wave inverted". Split at ";", the clause "T wave inverted" had
  no lead, so the judge checked T inversion over all leads except aVR and
  called a true statement (T inverted in aVR) unsupported. Now a finding
  with no lead of its own takes the leads of the sentence's "Lead X:" label
  (not for QRS duration or voltage, which are record-level). No threshold or
  other rule changed. The fix also makes some claims stricter: "Lead V6: ...;
  T wave inverted" is now checked in V6 only.

## Effect of both fixes (60 fold-10 records; before = judge at `c6a4cd6`, as committed with the protocol; after = judge at `3c771f8`)

Same outputs, same bootstrap seed. Point estimates:

| metric | A before → after | B before → after | C before → after | C2 before → after | D before → after |
|---|---|---|---|---|---|
| reference_rate | 68.4% → 68.4% | 14.7% → 18.9% | n/a → n/a | 16.7% → 21.4% | n/a → n/a |
| our_evidence_rate | 23.0% → 23.0% | 12.8% → 8.5% | 41.2% → 0.0% | 10.2% → 5.5% | 28.4% → 11.1% |
| truth_rate | 35.7% → 35.7% | 37.5% → 37.5% | n/a → n/a | 40.0% → 40.0% | 50.0% → 50.0% |
| specific_per_report | 1.80 → 1.80 | 17.17 → 16.60 | 0.97 → 0.72 | 16.25 → 15.70 | 13.42 → 11.82 |
| general_per_report | 1.22 → 1.22 | 5.98 → 6.55 | 1.57 → 1.82 | 5.92 → 6.47 | 9.62 → 11.22 |
| reference_unsup_per_report | 0.22 → 0.22 | 0.23 → 0.30 | 0.00 → 0.00 | 0.23 → 0.30 | 0.00 → 0.00 |
| our_evidence_unsup_per_report | 0.33 → 0.33 | 1.15 → 0.73 | 0.23 → 0.00 | 0.87 → 0.45 | 2.03 → 0.63 |
| unverifiable_per_report | 0.33 → 0.33 | 8.15 → 7.97 | 0.40 → 0.38 | 7.73 → 7.57 | 6.27 → 6.10 |

The primary comparison (A − B, unsupported rate vs the reference) is +53.7 pp [+27.9, +79.3] before and +49.5 pp [+23.5, +74.9] after; both fixes act mostly on the grounded conditions (B, C2, D), which copy case lines and lead-labelled measurements.


## 3. The planned human check was done by an independent LLM annotator

- The protocol specifies a human check of 40 sampled claims (Cohen's kappa
  against the judge). The labels supplied (`LLM labels - Claude.csv`) were
  produced by a separate LLM (Claude), not by a human.
- They are reported as agreement with an independent LLM annotator
  (`scores/llm_annotator_agreement.md`), never as human validation. The
  sample, the rows shown and the kappa computation are as planned; only the
  annotator differs. No judge rule was changed after seeing the labels.
