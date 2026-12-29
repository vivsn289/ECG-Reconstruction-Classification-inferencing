# Independent judge, record 2727

| # | claim | vs PTB-XL+ | vs our evidence | vs true labels | overall | why |
|---|---|---|---|---|---|---|
| 1 | Called positive at the validation-tuned thresholds: MI (0.67), HYP (0.64), STTC (0.58) | n/a | supported | n/a | supported | diagnosis MI: {'evidence': 'supported'}; evidence_note: p(MI)=0.67 vs stated 0.67; MI called positive<br>diagnosis STTC: {'evidence': 'supported'}; evidence_note: p(STTC)=0.58 vs stated 0.58; STTC called positive<br>diagnosis HYP: {'evidence': 'supported'}; evidence_note: p(HYP)=0.64 vs stated 0.64; HYP called positive |
| 2 | The attribution evidence (ΔIG) pushed the model towards MI over HYP in lead III, QRS complex, and lead aVF, QRS complex | n/a | supported | n/a | supported | attribution : {'evidence': 'supported'}; note: III QRS +0.020; aVF QRS +0.019 |
| 3 | In lead V5, QRS complex, it pushed the model towards HYP over MI | n/a | supported | n/a | supported | attribution : {'evidence': 'supported'}; note: V5 QRS -0.028 |
| 4 | Lead V5, QRS complex, showed a negative T wave (T wave inverted) | unsupported | unsupported | n/a | **unsupported** | finding t_inversion: {'ref': 'unsupported', 'ours': 'unsupported'}; ref_note: t_inversion present in none of ['V5']; ours_note: t_inversion present in none of ['V5'] |
| 5 | Towards NORM over MI: QRS complex in V2, aVR | n/a | n/a | n/a | unverifiable |  |
| 6 | Towards MI over NORM: QRS complex in V5 | n/a | n/a | n/a | unverifiable |  |
| 7 | The total net ΔIG is -0.012, and 2 cell(s) support MI | n/a | supported | supported | supported | diagnosis MI: {'evidence': 'supported', 'truth': 'supported'}; evidence_note: MI called positive; truth_note: true labels ['MI'] |
| 8 | The contrast class HYP has a low probability (0.64) | n/a | n/a | n/a | unverifiable |  |

General claims (not scored):

- The attribution evidence (ΔIG) explains why MI scored above HYP
- Both MI and HYP are called positive
- the evidence describes what made MI score higher than HYP, not why HYP was rejected
- (similarity 0.99) training record 4638
- true labels: NORM
- model predicted NORM (0.91) contrasted with MI
- attribution summary: "NORM (normal ECG) versus MI (myocardial infarction)
- Total net evidence positive."
- The regions listed mainly argue for HYP, not for MI
