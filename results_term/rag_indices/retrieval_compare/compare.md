# Case retrieval: class-named summaries (before) vs evidence-only text (after)

200 fold-9 queries (the 45 rag_dev_v3 records + 155 random fold-9 records, seed 0); top-5 cases per query.

| | before (`data/indices/case`, text v1) | after (`data/indices/case_v2`, text v2) |
|---|---|---|
| cases in index | 17084 | 17084 |
| top-5 similarity, min | 0.900 | 0.941 |
| top-5 similarity, p5 | 0.984 | 0.975 |
| top-5 similarity, p25 | 0.992 | 0.984 |
| top-5 similarity, p50 | 0.996 | 0.988 |
| top-5 similarity, p75 | 0.998 | 0.992 |
| top-5 similarity, p95 | 0.999 | 0.996 |
| top-5 similarity, max | 1.000 | 0.999 |
| top-1 similarity, median | 0.997 | 0.991 |
| top-5 similarity (5th case), median | 0.995 | 0.987 |
| spread top-1 − top-5, median | 0.002 | 0.003 |
| retrieved cases with the query's predicted class | 98.6% | 52.8% |
| ... expected by chance (index base rate) | 29.4% | 29.4% |
| retrieved cases with the query's contrast class | 98.6% | 41.8% |
| retrieved cases whose true labels include the query's predicted class | 87.0% | 56.0% |

## Record 2727 (true MI; predicted MI, contrast HYP)

Case query after: "Attribution evidence. Supporting cells: QRS complex in III (+0.02); QRS complex in aVF (+0.02). Opposing cells: QRS complex in V5 (-0.03). Net share -0.01; 2 supporting and 1 opposing cells; delineation ok. Measured features: QRS duration 74 ms; Sokolow-Lyon voltage 4.2 mV; Cornell voltage 2.1 mV; T-wave inversion in aVL; flat T wave in I, V1."

| rank | before: case (true labels; pred) | sim | after: case (true labels; pred) | sim |
|---|---|---|---|---|
| 1 | 13520 (HYP, MI; MI) | 0.988 | 4638 (NORM; NORM) | 0.990 |
| 2 | 17050 (HYP, MI; MI) | 0.988 | 3670 (NORM; NORM) | 0.990 |
| 3 | 8428 (HYP, MI, STTC; MI) | 0.987 | 2859 (CD, MI; CD) | 0.989 |
| 4 | 9595 (MI; MI) | 0.987 | 8308 (HYP; HYP) | 0.989 |
| 5 | 7157 (HYP, MI, STTC; MI) | 0.987 | 6193 (NORM; NORM) | 0.988 |

