# Knowledge-base review: `src_ecg_1d/retrieval/knowledge_base/ecg_passages.json`

Reviewed 2026-12-27 (Prompt 5). The index is built from this file only; drafts in
`draft_passages_FOR_REVIEW.json` are NOT indexed until you approve them.

## What is there

- **62 passages**, 87–117 words each (very uniform). Fields: `id, text, condition, morphology, leads`.
- By superclass: NORM 12, MI 14, STTC 12, CD 12, HYP 12. All 5 superclasses are covered.
- **Provenance: none.** No passage records a source, and git shows only one commit for the file
  (`514a647`, 2026-07-24, "all the files which werent pushed into the repo"). The uniform length and
  style suggest the passages were written (possibly by an LLM) rather than excerpted from a textbook.
  Every number in them is therefore unverified. A `source` field is now supported by the index
  (`TextbookPassage.source`) and shown in the prompt when present.

## Coverage of QRS-morphology findings (where the signed evidence lives)

| finding | passages | comment |
|---|---|---|
| Q waves | mi_005, norm_012, norm_004 | Use the older "≥ 40 ms or ≥ 25% of R" rule. The Fourth Universal Definition (2018) uses ≥ 30 ms and ≥ 0.1 mV in 2 contiguous leads, and > 20 ms in V2–V3. **Content issue.** |
| Posterior MI (tall R in V1–V2) | mi_008 | No UDMI R/S criterion. |
| Poor R-wave progression | norm_006 (normal progression only) | No passage on loss of R wave as an MI sign. |
| Fragmented QRS | none | Gap. |
| Complete LBBB / RBBB | cd_001, cd_002 | Present; no source. |
| Incomplete LBBB / RBBB (110–119 ms) | none | **Gap**: IRBBB and ILBBB are CD labels in PTB-XL. |
| Non-specific IVCD | cd_010 | "> 110 ms", consistent with AHA 2009 Part III. |
| Fascicular blocks | cd_007, cd_008, cd_009 | Present. |
| LVH voltage (Sokolow–Lyon, Cornell) | hyp_001, hyp_002 | Present; numbers agree with the published criteria. |
| Other LVH criteria (Romhilt–Estes, Peguero–Lo Presti) | none | Gap (minor). |
| RVH | hyp_004, hyp_008, hyp_011 | Present. |
| Septal hypertrophy (SEHYP, a PTB-XL HYP label) | none | Gap. |
| Low QRS voltage | none | Gap (minor). |

## Other gaps

1. **What the PTB-XL labels mean.** No passage says which SCP statements make up each superclass,
   e.g. that STTC includes long QT (LNGQT), digitalis effect (DIG), electrolyte/drug effect (EL),
   ventricular-aneurysm ST-T (ANEUR) and non-diagnostic T abnormalities (NDT), or that MI includes
   "subendocardial injury" statements (INJ*). The LLM cannot explain a class without this.
   Drafts: `draft_ptbxl_{norm,mi,sttc,cd,hyp}_def` (copied from the local `scp_statements.csv`).
2. **Current ST/T thresholds.** No passage gives the UDMI 2018 sex/age-specific V2–V3 ST-elevation
   thresholds or the ST-depression / T-inversion thresholds that the measured-feature block uses.
   Draft: `draft_udmi_st_t`.
3. **Long QT** is an STTC label, but QT is only covered as a normal value (norm_009).
4. Rhythm passages (sinus node dysfunction, Mobitz I/II, complete heart block) cannot be linked to
   any evidence: ΔIG cells and measured features say nothing about rhythm.

## Drafts for review (`draft_passages_FOR_REVIEW.json`, 8 passages)

Each has a `source` and a `verify` note. The 5 label-definition passages are copied from PTB-XL's own
`scp_statements.csv` and are the safest. The 3 guideline passages (UDMI Q waves, UDMI ST/T, AHA 2009
bundle-branch block) were written from memory of those guidelines: **check every number against the
original before approving**. To add them: move the approved entries into `ecg_passages.json`,
then rebuild with `python -m src_ecg_1d.retrieval.build_textbook_index`.

Recommended before reporting Prompt 6 numbers: verify or replace the 62 unsourced passages (at least
the 14 that state numeric criteria), and fix mi_005 / norm_012 / norm_004.
