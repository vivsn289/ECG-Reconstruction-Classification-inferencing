# segments
What this is: Checks of the automatic P, QRS and T boundaries against the PTB-XL+ reference, on validation ECGs.
Open first: delineation_by_class.md
What it shows: In normal ECGs the typical error is 12 to 16 ms. The end of the T wave is much harder in abnormal ECGs (101 ms for MI).
Files:
- delineation_by_class.md: error for each diagnostic group (300 ECGs).
- delineation_quality.md: how often the method works, over 19,230 ECGs.
- reference_check*.md: the first run, the corrected run, and a repeat on new ECGs.
- region_label_change.md: how region names changed from the old method.
- examples_fold9.png: example ECGs with the boundaries drawn.
