# IG_STEPS from completeness on fold 9

50 random fold-9 records (seed 0), 2 IG passes each (predicted and runner-up, calibrated ranking), channel-mean baseline, cuda. Rule: smallest steps with per-pass relative completeness gap median < 0.05 and 90th percentile < 0.1.

| steps | pass gap median | pass gap p90 | pass gap max | ΔIG gap median | ΔIG gap p90 | s / record (2 passes) | meets rule |
|---|---|---|---|---|---|---|---|
| 64 | 8.85% | 80.40% | 777.9% | 6.91% | 40.66% | 0.03 | False |
| 128 | 2.99% | 16.67% | 177.0% | 2.22% | 9.32% | 0.05 | False |
| 256 | 1.63% | 8.82% | 85.8% | 1.36% | 5.07% | 0.11 | True |
| 512 | 0.70% | 4.69% | 49.3% | 0.63% | 4.12% | 0.22 | True |

**Chosen IG_STEPS = 256**
