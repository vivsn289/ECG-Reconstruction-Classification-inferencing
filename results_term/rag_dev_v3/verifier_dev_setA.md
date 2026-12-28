# Verifier development on set A (rag_dev_v3)

Set A = 20 fold-9 records, stratified by predicted class (seed 0, `sets.json`,
committed at `bc977f3` before any LLM run). Development used ONLY set A and the
rag_dev_v2 debug outputs (the original 5). Set B has not been generated yet.

Status on 2026-12-28: 16 of 20 set-A outputs exist. The Gemini free tier
allows 20 requests per day for `gemini-3.6-flash`
(`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, value 20), and 5 had
been used earlier that day. The remaining 4, the whole HYP stratum (12311, 6481, 5330, 7441), are
generated after the quota reset and checked with the same verifier before
the verifier is frozen for set B.

- Before: `results_term/rag_dev_v3_devA/` (verifier at `dbad746`, clean tree)
- After: `results_term/rag_dev_v3_devA_after/` (verifier at `6fe952e`, clean
  tree, same cached LLM outputs, 0 new calls)

| | substantive claims | pass | warn | fail |
|---|---|---|---|---|
| before | 329 | 286 | 26 | 17 |
| after | 325 | 303 | 19 | 3 |

The 4 fewer claims are list-header lines ("Cells pushing the model towards MI
over NORM:"), which are now headings.

## Every set-A failure before the fixes, with my judgment

| record | claim (abridged) | verifier said | judgment | fix |
|---|---|---|---|---|
| 11505 | "Attribution evidence supporting STTC over HYP is weak and net negative (-0.076), with the largest cell contributions pushing the model towards HYP over STTC [E0, E3, E4]" | direction "supports", but E3/E4 opposing | false failure: a strength remark plus a correct "towards HYP over STTC" | strength remarks are not direction claims |
| 12168 | "Sokolow-Lyon (2.24 mV) and Cornell (1.40 mV) criteria ... were not met [M1]" | absence not read; "does not show lvh_voltage" | false failure (both not met) | negation after the noun, up to the next different finding |
| 17294 | "No class is called positive ...; the highest probability is NORM (0.40)." | untagged | **true failure** (required sentence without [P1]) | none |
| 17294 | "Sokolow-Lyon (1.36 mV) and Cornell (1.59 mV) ... are not met [M1]" | as 12168 | false failure | as 12168 |
| 17294 | "Attribution evidence is weak and mixed across different QRS lead segments [E0]" | QRS named, no QRS cell cited | **true failure** (segment claim cites only E0) | none |
| 19599 | "Sokolow-Lyon and Cornell voltage criteria ... were not met [M1]" | as 12168 | false failure | as 12168 |
| 19599 | "Attribution evidence towards STTC over MI is weak, with only 5 supporting cells and a total net share of -0.017 [E0]" | read as "net evidence pushed towards STTC" | false failure | strength remark |
| 4223 | "The Sokolow-Lyon voltage criterion is not met [M1]" | Sokolow and Cornell merged (Cornell is met) | false failure (Sokolow 1.94 mV, not met) | each named criterion checked on its own |
| 7023 | "... QRS complex of leads V1, V5, and I, alongside undelineated samples in lead V6 [E1-E4]" | V6 paired with QRS | false failure | "undelineated samples" pairs as no segment; a segment binds the lead list after it |
| 7023 | "Voltage criteria ... (Sokolow-Lyon and Cornell) are not met [M1]" | as 12168 | false failure | as 12168 |
| 7205 | "Training cases [C2-C5] describe records where QRS complexes in limb leads pushed the model towards NORM over MI while anterior leads pushed towards MI [E1, E2, E4, E6, E7]" | whole sentence read as "supports"; E6/E7 opposing | false failure (each half matches its cells) | mixed sentences checked per clause, each clause against the cited cells of its own sign (now WARN: both directions in one sentence) |
| 7653 | "Only 3 cells pushed the model towards STTC over HYP, indicating very weak supporting evidence for STTC over HYP [E0]" | read as net direction | false failure | counted cells and strength remarks state no direction |
| 889 | "Cells pushing the model towards MI over NORM:" (x2) | untagged claim | false failure (list header) | untagged lines ending in ":" are headings |
| 889 | "Attribution evidence favoring MI over NORM is weak, as total net ΔIG is negative (-0.014) ... [E0]" | read as net direction | false failure | strength remark |
| 946 | "The T wave is inverted in lead aVR [M5] and lead aVL [M6], upright in leads II, III, ... and biphasic in lead I" | inversion checked against all 12 leads | false failure | finding leads scoped by neighbouring polarity words |
| 9718 | "Called positive at the validation-tuned thresholds: STTC (0.81)." | untagged | **true failure** (required sentence without [P1]) | none |

17 failures: 3 true, 14 false. After the fixes, only the 3 true failures remain.

## Fixes found while reading the warnings (they affect false PASSES)

- The count exemption ("3 cells supporting X over Y" states no direction)
  also caught "Supporting cells pushed the model towards MI over STTC in ...",
  "The cells that pushed ..." and "The following cells pushed ..." (7023,
  7205, 17294). Those sentences were never sign-checked; they passed checks
  3 and 4 by default. Now a number or quantifier is needed before "cells",
  and those six sentences are checked (all pass on their signs).
- New rule 7: a stated count ("only 5 supporting cells") must equal the count
  under [E0] or the number of cells listed.

## Fixes from the rag_dev_v2 debug set (the original 5)

- Method / limitation remarks: a hedged clause about delineation, boundaries
  or under/overestimation, with no measured value, states no finding
  ("delineation rules note that wide QRS boundaries can sometimes be
  underestimated"; 17165). "Lead II delineation" names no lead (21837).
- Negated counts up to 7 words before the direction phrase: "No individual
  cells reached the threshold to push the model towards STTC over HYP" (7856).

## Tried and dropped

- A WARN for "evidence called weak but the record is not flagged weak". It
  fired 12 times on set A, all reasonable: prompt rule 10 asks the model to
  say "weak" whenever shares are small, which is broader than the `weak`
  flag (negative total or < 2 supporting cells).

Each fix is a regression test in `tests/test_rag_v3.py`.
