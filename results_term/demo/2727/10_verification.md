# Verification report (ecg_id 2727: MI over HYP)

Substantive claims: 12 (pass 2, warn 0, fail 10); meta claims (about the references or the report; not counted): 1; untagged clinical sentences: 10
Summary framing (record-level): ok (called positive: MI, HYP, STTC)

Failures per check: tag_completeness 10, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | kind | status | claim | tags | check results |
|---|---|---|---|---|---|
| 1 | substantive | fail | Called positive at the validation-tuned thresholds: MI (0.67), HYP (0.64), STTC (0.58). |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | substantive | fail | The attribution evidence (ΔIG) explains why MI scored above HYP. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | substantive | fail | Both MI and HYP are called positive; the evidence describes what made MI score higher than HYP, not why HYP was rejected. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | substantive | fail | The attribution evidence (ΔIG) pushed the model towards MI over HYP in lead III, QRS complex, and lead aVF, QRS complex. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | substantive | fail | In lead V5, QRS complex, it pushed the model towards HYP over MI. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | substantive | fail | Lead V5, QRS complex, showed a negative T wave (T wave inverted). |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | meta | (not counted) | [C1] (similarity 0.99) training record 4638; true labels: NORM; model predicted NORM (0.91) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). | C1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | substantive | fail | Towards NORM over MI: QRS complex in V2, aVR. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | substantive | fail | Towards MI over NORM: QRS complex in V5. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | substantive | pass | Total net evidence positive." |  | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | substantive | pass | The total net ΔIG is -0.012, and 2 cell(s) support MI [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | substantive | fail | The regions listed mainly argue for HYP, not for MI. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | substantive | fail | The contrast class HYP has a low probability (0.64). |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
