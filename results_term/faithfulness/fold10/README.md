# fold10
What this is: The final test of the explanations, run once on 300 test ECGs.
Open first: REPORT.md
What it shows: The explanation beats ranking by wave size in 87% (removing regions) and 88% (restoring regions) of ECGs. Highlight strength mostly follows wave size. The direction of the evidence is specific to the trained model.
Files:
- curves.png: how fast the decision changes. sanity.png: the test with random weights.
- enrichment_types.png and enrichment_cells.png: which waves and leads get the most weight.
- POSTHOC_NOTES.md: comments written after seeing the results.
- summary.json, records.json, subset.json: the numbers and the ECG list as data.
- raw.npz: raw attribution values. Not stored in git.
