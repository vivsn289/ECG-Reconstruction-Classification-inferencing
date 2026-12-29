# halluc
What this is: The final test of whether giving the language model evidence stops it from inventing findings. It uses 60 test ECGs.
Open first: RESULTS.md
What it shows: Wrong waveform statements fell from 68.4% (13 of 19) to 18.9% (18 of 95). The number of wrong statements per report did not fall.
Files:
- PROTOCOL_HALLUC.md: the plan. DEVIATIONS.md: every change made after it.
- A/: no evidence. B/: with evidence. C/ and C2/: B after two kinds of filter.
- D/: B without measured values. E/: B without similar cases.
- contexts/: the evidence for each ECG. records.json and select_run/: how ECGs were picked.
- scores/: detailed scores. LLM labels - Claude.csv: labels from an AI, not a human.
