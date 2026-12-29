# eval
What this is: The classifier's scores on the validation fold (9) and the test fold (10). The test fold was scored once.
Open first: fold10_summary.md
What it shows: On the test fold the macro-AUROC is 0.917 (average over the five groups; 1 is perfect). The best published single model reaches 0.930.
Files:
- fold10_summary.md and fold10_summary.json: all three seeds together.
- *_metrics.json: scores for one seed on one fold.
- *.npz: the raw model outputs, for recomputing. Not stored in git.
- logs_fold10_*.txt: the text printed during the test.
