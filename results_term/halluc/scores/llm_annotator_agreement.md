# Judge vs an independent LLM annotator (40 sampled claims)

Labels: `LLM labels - Claude.csv`, produced by a separate LLM (Claude (LLM)), **not by a human**. This measures agreement of the rule-based judge with an independent LLM annotator; it is not human validation, and neither side is ground truth. The annotator saw the same rows as `human_check.csv` (condition hidden), the judge's verdicts were not shown to it.

Judge label: no if any source (reference, our evidence, true labels) finds the claim unsupported; yes if at least one source supports it and none rejects it; unverifiable otherwise.

## Overall

- 3 categories (yes / no / unverifiable): agreement 55% (22/40), Cohen's kappa 0.31
- yes / no only (items both called yes or no): agreement 90% (n = 21), Cohen's kappa 0.61

| annotator \ judge | yes | no | unverifiable | total |
|---|---|---|---|---|
| **yes** | 17 | 1 | 8 | 26 |
| **no** | 1 | 2 | 8 | 11 |
| **unverifiable** | 0 | 0 | 3 | 3 |
| total | 18 | 3 | 19 | 40 |

## By claim type (judge's assertion types)

| claim type | n | agreement (3 cat.) | kappa (3 cat.) | n yes/no | kappa (yes/no) | confusion (annotator→judge, non-zero) |
|---|---|---|---|---|---|---|
| no assertion | 19 | 0.16 | 0.00 | 0 | n/a | yes→unverifiable 8, no→unverifiable 8, unverifiable→unverifiable 3 |
| attribution | 11 | 0.91 | 0.00 | 11 | 0.00 | yes→yes 10, no→yes 1 |
| finding | 5 | 1.00 | 1.00 | 5 | 1.00 | yes→yes 4, no→no 1 |
| diagnosis | 4 | 1.00 | 1.00 | 4 | 1.00 | yes→yes 3, no→no 1 |
| attribution+diagnosis | 1 | 0.00 | 0.00 | 1 | 0.00 | yes→no 1 |

### no assertion

| annotator \ judge | yes | no | unverifiable | total |
|---|---|---|---|---|
| **yes** | 0 | 0 | 8 | 8 |
| **no** | 0 | 0 | 8 | 8 |
| **unverifiable** | 0 | 0 | 3 | 3 |
| total | 0 | 0 | 19 | 19 |

### attribution

| annotator \ judge | yes | no | unverifiable | total |
|---|---|---|---|---|
| **yes** | 10 | 0 | 0 | 10 |
| **no** | 1 | 0 | 0 | 1 |
| **unverifiable** | 0 | 0 | 0 | 0 |
| total | 11 | 0 | 0 | 11 |

### finding

| annotator \ judge | yes | no | unverifiable | total |
|---|---|---|---|---|
| **yes** | 4 | 0 | 0 | 4 |
| **no** | 0 | 1 | 0 | 1 |
| **unverifiable** | 0 | 0 | 0 | 0 |
| total | 4 | 1 | 0 | 5 |

### diagnosis

| annotator \ judge | yes | no | unverifiable | total |
|---|---|---|---|---|
| **yes** | 3 | 0 | 0 | 3 |
| **no** | 0 | 1 | 0 | 1 |
| **unverifiable** | 0 | 0 | 0 | 0 |
| total | 3 | 1 | 0 | 4 |

### attribution+diagnosis

| annotator \ judge | yes | no | unverifiable | total |
|---|---|---|---|---|
| **yes** | 0 | 1 | 0 | 1 |
| **no** | 0 | 0 | 0 | 0 |
| **unverifiable** | 0 | 0 | 0 | 0 |
| total | 0 | 1 | 0 | 1 |

## By condition

| condition | n | agreement (3 cat.) | kappa (3 cat.) |
|---|---|---|---|
| A | 3 | 1.00 | n/a |
| B | 11 | 0.45 | 0.16 |
| C2 | 9 | 0.67 | 0.36 |
| D | 8 | 0.12 | 0.10 |
| E | 9 | 0.78 | 0.55 |

## Every disagreement (18 of 40)

- **item 1** (record 4825, condition E, type no assertion): annotator **yes**, judge **unverifiable**
  - claim: "elevation threshold 0.20 mV) UNCERTAIN"
  - sentence: "Lead V2: ST(J+60) +0.301 mV (elevated; elevation threshold 0.20 mV) UNCERTAIN; R 0.85 mV, Q/S 1.60 mV UNCERTAIN; T wave upright UNCERTAIN."
  - annotator note: V2 ref ST +0.25 >= printed threshold 0.20 -> elevated. (Stated value 0.301 is 0.051 above ref.)
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 2** (record 11644, condition C2, type no assertion): annotator **yes**, judge **unverifiable**
  - claim: "elevation threshold 0.15 mV)"
  - sentence: "Lead V2: ST(J+60) +0.137 mV (within thresholds; elevation threshold 0.15 mV); R 0.26 mV, Q/S 0.72 mV; T wave upright."
  - annotator note: V2 ref ST +0.10 < 0.15 -> within threshold, as claimed.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 9** (record 14923, condition D, type no assertion): annotator **yes**, judge **unverifiable**
  - claim: "The contrast class (MI) has a low probability (0.08), and the model did not score MI above the threshold"
  - sentence: "The contrast class (MI) has a low probability (0.08), and the model did not score MI above the threshold."
  - annotator note: MI 0.08 and not called positive.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 11** (record 1169, condition B, type no assertion): annotator **no**, judge **unverifiable**
  - claim: "Towards NORM over STTC: QRS complex in aVR, V1"
  - sentence: "Towards NORM over STTC: QRS complex in aVR, V1; T wave in V5, V3, aVR."
  - annotator note: Wrong class pair: claim says NORM/STTC, row pair is NORM/MI.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 12** (record 5117, condition D, type no assertion): annotator **no**, judge **unverifiable**
  - claim: "ST segment in V2"
  - sentence: "Towards MI over NORM: QRS complex in V1, aVF; ST segment in V2."
  - annotator note: Wrong class pair: claim says MI/NORM, row pair is NORM/CD.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 17** (record 3669, condition B, type no assertion): annotator **yes**, judge **unverifiable**
  - claim: "Lead aVL: ST(J+60) +0.015 mV, R 0.54 mV, Q/S 0.08 mV"
  - sentence: "Lead aVL: ST(J+60) +0.015 mV, R 0.54 mV, Q/S 0.08 mV; T wave flat UNCERTAIN."
  - annotator note: aVL ST +0.015 vs ref -0.00 (within 0.05). R/S parts unverifiable -> partly unverifiable.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 19** (record 3948, condition B, type no assertion): annotator **yes**, judge **unverifiable**
  - claim: "T wave upright"
  - sentence: "Lead V5: ST(J+60) +0.105 mV (elevated; elevation threshold 0.20 mV); R 1.88 mV, Q/S 0.10 mV; T wave upright."
  - annotator note: V5 ref T upright. (Same sentence also calls +0.105 'elevated' with threshold 0.20, which is self-contradictory, but that is not the judged fragment.)
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 20** (record 7374, condition C2, type no assertion): annotator **yes**, judge **unverifiable**
  - claim: "Lead V2: ST(J+60) +0.082 mV, R 0.19 mV, Q/S 乱 0.57 mV"
  - sentence: "Lead V2: ST(J+60) +0.082 mV, R 0.19 mV, Q/S 乱 0.57 mV; T wave upright UNCERTAIN."
  - annotator note: V2 ST +0.082 vs ref +0.07 (within 0.05). R/S unverifiable -> partly unverifiable. Output contains a garbled character.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 21** (record 2767, condition D, type no assertion): annotator **no**, judge **unverifiable**
  - claim: "undelineated samples in V5"
  - sentence: "Towards NORM over MI: QRS complex in V2, II; undelineated samples in V5."
  - annotator note: Wrong class pair: claim says NORM/MI, row pair is CD/NORM.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 23** (record 13899, condition D, type no assertion): annotator **no**, judge **unverifiable**
  - claim: "Towards HYP over STTC: QRS complex in V4, V5, V3"
  - sentence: "Towards HYP over STTC: QRS complex in V4, V5, V3; TP segment (baseline between beats) in V1."
  - annotator note: Pair STTC/HYP ok, towards HYP needs negative: V4 -0.007 ok, V5 +0.008 wrong sign, V3 QRS not in top-12.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 26** (record 19256, condition B, type no assertion): annotator **yes**, judge **unverifiable**
  - claim: "T wave upright"
  - sentence: "Lead V3: ST(J+60) -0.063 mV, R 1.48 mV, Q/S 1.44 mV; T wave upright."
  - annotator note: V3 ref T upright.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 28** (record 13122, condition C2, type no assertion): annotator **no**, judge **unverifiable**
  - claim: "ST segment in III"
  - sentence: "Towards CD over HYP: QRS complex in V2, III, V6; ST segment in III."
  - annotator note: Wrong class pair: claim says CD/HYP, row pair is HYP/STTC.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 29** (record 10130, condition E, type attribution+diagnosis): annotator **yes**, judge **no**
  - claim: "Weak Evidence: There is only one cell (V3, TP segment) supporting CD over NORM, and the total net ΔIG share is +0.025, which is relatively small"
  - sentence: "**Weak Evidence**: There is only one cell (V3, TP segment) supporting CD over NORM, and the total net ΔIG share is +0.025, which is relatively small."
  - annotator note: Pair CD/NORM ok; only V3 TP (+0.046) is a positive cell >= 0.01. Total not shown -> partly unverifiable.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'unsupported', 'truth': 'unsupported', 'our_evidence': 'unsupported', 'any_checked': 'yes'}; attribution : {'evidence': 'supported'}; note: V3 TP +0.046 | diagnosis NORM: {'evidence': 'unsupported', 'truth': 'unsupported'}; evidence_note: NORM not called positive; truth_note: true labels ['CD'] | diagnosis CD: {'evidence': 'supported', 'truth': 'supported'}; evidence_note: CD called positive; truth_note: true labels ['CD']
- **item 30** (record 8406, condition D, type no assertion): annotator **no**, judge **unverifiable**
  - claim: "Towards MI over STTC: QRS complex in V1, V2, I, V3, V6"
  - sentence: "Towards MI over STTC: QRS complex in V1, V2, I, V3, V6."
  - annotator note: Wrong class pair: claim says MI/STTC, row pair is HYP/STTC.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 32** (record 9613, condition B, type attribution): annotator **no**, judge **yes**
  - claim: "The lead V3 and lead II, QRS complexes provided strong evidence (signed share +0.039 and +0.019 respectively) pushing the model towards HYP over STTC"
  - sentence: "The lead V3 and lead II, QRS complexes provided strong evidence (signed share +0.039 and +0.019 respectively) pushing the model towards HYP over STTC."
  - annotator note: Signs ok, but V3 QRS is +0.022, not +0.039 (+0.039 is aVR QRS). II +0.019 matches.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'supported', 'truth': 'n/a', 'our_evidence': 'supported', 'any_checked': 'yes'}; attribution : {'evidence': 'supported'}; note: II QRS +0.019; V3 QRS +0.022
- **item 37** (record 21555, condition B, type no assertion): annotator **yes**, judge **unverifiable**
  - claim: "Lead V2 showed ST(J+60) +0.208 mV (elevated"
  - sentence: "Lead V2 showed ST(J+60) +0.208 mV (elevated; elevation threshold 0.15 mV) and R 0.33 mV, Q/S 2.16 mV; T wave upright."
  - annotator note: V2 ref ST +0.19 >= printed 0.15; stated +0.208 within 0.05.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 39** (record 4278, condition D, type no assertion): annotator **no**, judge **unverifiable**
  - claim: "Towards MI over NORM: QRS complex in III, aVL, V5, V4"
  - sentence: "Towards MI over NORM: QRS complex in III, aVL, V5, V4."
  - annotator note: Wrong class pair: claim says MI/NORM, row pair is HYP/NORM.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
- **item 40** (record 4153, condition D, type no assertion): annotator **no**, judge **unverifiable**
  - claim: "Towards NORM over MI: QRS complex in aVR, V6, V5, II"
  - sentence: "Towards NORM over MI: QRS complex in aVR, V6, V5, II; PR segment in aVF, II."
  - annotator note: Pair NORM/MI ok, towards NORM needs positive: aVR, V6, II ok, but V5 QRS is -0.012.
  - judge: {'reference': 'n/a', 'ours': 'n/a', 'evidence': 'n/a', 'truth': 'n/a', 'our_evidence': 'n/a', 'any_checked': 'no'} (no assertion extracted)
