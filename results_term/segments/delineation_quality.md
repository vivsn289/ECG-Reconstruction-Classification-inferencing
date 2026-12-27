# Delineation quality, folds 1-9

NeuroKit2 dwt on lead II, 100 Hz source, rules VERSION 3 (src_ecg_1d/segments/delineation.py). 19230 records, 282 s (15 ms/record, 4 workers).

## Overall and by superclass (multi-label records count in each of their classes)

| group | n | ok | partial | failed |
|---|---|---|---|---|
| all | 19230 | 88.8% | 10.9% | 0.2% |
| NORM | 8551 | 97.3% | 2.7% | 0.0% |
| MI | 4919 | 81.2% | 18.1% | 0.7% |
| STTC | 4714 | 80.3% | 19.6% | 0.1% |
| CD | 4402 | 78.6% | 20.6% | 0.8% |
| HYP | 2387 | 79.3% | 20.4% | 0.2% |

## By PTB-XL signal-quality annotation (column non-empty = present)

| group | n | ok | partial | failed |
|---|---|---|---|---|
| static_noise present | 2899 | 92.4% | 7.3% | 0.3% |
| static_noise absent | 16331 | 88.2% | 11.6% | 0.2% |
| baseline_drift present | 1348 | 91.0% | 8.9% | 0.1% |
| baseline_drift absent | 17882 | 88.7% | 11.1% | 0.2% |
| burst_noise present | 542 | 86.7% | 12.5% | 0.7% |
| burst_noise absent | 18688 | 88.9% | 10.9% | 0.2% |
| electrodes_problems present | 26 | 88.5% | 11.5% | 0.0% |
| electrodes_problems absent | 19204 | 88.8% | 10.9% | 0.2% |
| any of the four present | 4399 | 91.2% | 8.5% | 0.3% |
| none present | 14831 | 88.1% | 11.6% | 0.2% |

## Reasons

partial: {'T onset and T peak missing': 1202, 'QRS onset missing': 1073, 'QRS offset missing': 436}

failed: {'only  R peaks': 33, 'neurokit error': 9, 'median RR  ms': 3}

## Mean fallback rate per beat (records not failed)

- qrs_on_from_r: 5.1%
- qrs_off_from_r: 2.9%
- t_on_from_j80: 12.7%
- t_off_fallback: 6.9%
- no_p: 2.5%
- no_t_anchor: 7.2%

## Mean share of the record per label (ok records)

- TP/baseline: 40.3%
- P: 11.9%
- PR: 6.3%
- QRS: 12.9%
- ST: 14.5%
- T: 14.2%

Examples: [['ok, NORM', 12268], ['ok, NORM', 15706], ['partial', 16593], ['partial', 20661], ['MI', 17823], ['CD', 20706]] -> examples_fold9.png
