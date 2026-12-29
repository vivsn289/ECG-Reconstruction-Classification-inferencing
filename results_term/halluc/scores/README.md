# scores
What this is: Detailed scores for the hallucination test, from a rule-based judge.
Open first: results.md
What it shows: Wrong waveform statements: 68.4% without evidence, 18.9% with it. On 40 sampled statements the judge agreed with an AI annotator 55% of the time. No human checked the labels.
Files:
- metrics.json: all numbers as data.
- scored_claims.json: every statement and the judge's verdict.
- llm_annotator_agreement.md: comparison with the AI annotator.
- human_check.csv: the 40 sampled statements. The planned human check was done by an AI.
- human_check_key.csv: the judge's answers for those 40.
