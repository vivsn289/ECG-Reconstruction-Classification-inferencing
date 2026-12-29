# calibration
What this is: Calibration adjusts the model's probabilities so that they match how often it is right. It was fitted on the validation fold (fold 9), once per seed.
Open first: bce_full_seed42/calibration_report.md
What it shows: For seed 42, the average calibration error (0 is perfect) fell from 0.0949 to 0.0205 on validation ECGs held out from the fit.
Files:
- bce_full_seed42/, bce_full_seed43/, bce_full_seed44/: one report per seed.
- reliability_fold9.png (in each): stated probability against actual rate.
- reliability_fold10.png (seed 42 only): the same plot on the test fold.
