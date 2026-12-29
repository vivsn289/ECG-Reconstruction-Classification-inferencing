# Trained models

The classifier was trained three times with different random seeds: 42, 43 and 44. A seed sets the random starting point. Three runs show how much the scores depend on chance.

Each folder (bce_full_seed42/, bce_full_seed43/, bce_full_seed44/) holds:
- best.pt: the model from the training pass that scored best on the validation fold. Use this one.
- last.pt: the model from the last training pass.
- calibration.json: the settings that turn raw scores into trustworthy probabilities, plus the decision threshold for each group. It works only with the best.pt next to it.

Seed 42 is used for the explanations and the reports.

The .pt files are too large for git. They are in the results package, or can be made again by training.

The old model from before this project is not included. Its data split mixed training and test data, so none of its numbers are used.
