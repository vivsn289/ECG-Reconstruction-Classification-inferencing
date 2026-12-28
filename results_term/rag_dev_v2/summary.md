# RAG dev run (fold 9, seed 0, gemini gemini-3.6-flash version 3.6-flash-07-2026)

| ecg_id | true | pred | contrast | total net | n supporting | flags | claims | pass/warn/fail | fails by check (1/2/3/4) | in/out (thinking) tokens | cost USD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 21837 | NORM | NORM | MI (confusable) | +0.111 | 7 | low_probability_contrast,confusable_contrast | 20 | 17/1/2 | 0/0/2/0 | 3987/641 (2408) | 0.0000 |
| 2727 | MI | MI | HYP (runner_up) | -0.012 | 2 | negative_total | 17 | 16/1/0 | 0/0/0/0 | 3675/561 (1985) | 0.0000 |
| 3433 | STTC | STTC | CD (runner_up) | -0.031 | 3 | negative_total | 18 | 16/0/2 | 0/0/1/1 | 3893/650 (2080) | 0.0000 |
| 17165 | CD,MI | CD | HYP (runner_up) | +0.045 | 3 | - | 16 | 14/0/2 | 0/0/2/0 | 3723/528 (2440) | 0.0000 |
| 7856 | HYP,STTC | HYP | STTC (runner_up) | +0.198 | 9 | - | 18 | 17/0/1 | 0/0/1/0 | 3705/694 (2271) | 0.0000 |

Mean cost per record: $0.0000 (cached calls report their original cost).

Case index: `data/indices/case` (17084 training cases, folds [1, 2, 3, 4, 5, 6, 7, 8]), built from commit `d8542f95cb99c67f1433ba4d1fb5ab538c6e8fb6` (dirty tree: False).
Embedding model: `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (sentence-transformers 5.6.0, transformers 5.14.1). Details: `case_index_provenance.json`.
