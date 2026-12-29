# train
What this is: Training records for the classifier, trained three times with different random seeds (42, 43, 44).
Open first: bce_full_fold9_table.md
What it shows: On the validation fold the average macro-AUROC is 0.925 (how well it tells the groups apart; 1 is perfect). The three seeds differ very little.
Files:
- bce_full_loss_curves.png: how the training error fell over time.
- bce_full_seed42/, bce_full_seed43/, bce_full_seed44/: scores after each pass over the data, and settings.
- logs/: the text printed during training.
- bce_full_fold9_summary.json: the table as data.
