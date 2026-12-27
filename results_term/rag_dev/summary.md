# RAG dev run (fold 9, seed 0, gemini gemini-3.6-flash version 3.6-flash-07-2026)

| ecg_id | true | pred | contrast | total net | n supporting | flags | claims | pass/warn/fail | fails by check (1/2/3/4) | in/out (thinking) tokens | cost USD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 21837 | NORM | NORM | MI (confusable) | +0.111 | 7 | low_probability_contrast,confusable_contrast | 15 | 14/1/0 | 0/0/0/0 | 3956/630 (2075) | 0.0000 (cached) |
| 2727 | MI | MI | HYP (runner_up) | -0.012 | 2 | negative_total | 14 | 14/0/0 | 0/0/0/0 | 3685/502 (1532) | 0.0000 (cached) |
| 3433 | STTC | STTC | CD (runner_up) | -0.031 | 3 | negative_total | 18 | 17/1/0 | 0/0/0/0 | 3844/573 (2632) | 0.0000 (cached) |
| 17165 | CD,MI | CD | HYP (runner_up) | +0.045 | 3 | - | 16 | 16/0/0 | 0/0/0/0 | 3684/555 (2625) | 0.0000 (cached) |
| 7856 | HYP,STTC | HYP | STTC (runner_up) | +0.198 | 9 | - | 19 | 17/2/0 | 0/0/0/0 | 3777/668 (1985) | 0.0000 (cached) |

Mean cost per record: $0.0000 (cached calls report their original cost).

Case index: `data/indices/case_limit50` (50 training cases).
