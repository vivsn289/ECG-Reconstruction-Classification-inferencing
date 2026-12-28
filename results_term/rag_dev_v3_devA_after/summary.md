# RAG dev run (fold 9, seed 0, gemini gemini-3.6-flash version 3.6-flash-07-2026)

| set | ecg_id | true | pred | called positive | contrast | total net | n supporting | flags | case sim (top 5) | cases with same pred | substantive claims | meta claims | pass/warn/fail | fails by check (1/2/3/4) | summary framing | in/out (thinking) tokens | cached |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | 11505 | HYP,STTC | STTC | STTC,HYP | HYP (runner_up) | -0.076 | 2 | negative_total | 0.98-0.99 | 2/5 | 18 | 0 | 16/2/0 | 0/0/0/0 | ok | 4245/631 (2637) | yes |
| - | 12168 | CD | CD | MI,CD | MI (runner_up) | +0.037 | 3 | - | 0.99-0.99 | 1/5 | 14 | 0 | 14/0/0 | 0/0/0/0 | ok | 4116/592 (2715) | yes |
| - | 16858 | CD,MI | MI | MI,STTC | STTC (runner_up) | +0.083 | 5 | partial_delineation | 0.99-0.99 | 0/5 | 22 | 0 | 19/3/0 | 0/0/0/0 | ok | 4391/769 (3410) | yes |
| - | 17294 | STTC | NORM | - | MI (runner_up) | +0.023 | 5 | - | 0.98-0.99 | 3/5 | 16 | 0 | 12/2/2 | 1/0/1/0 | ok | 4296/699 (4020) | yes |
| - | 19232 | CD,HYP | CD | CD,HYP | HYP (runner_up) | +0.051 | 3 | - | 0.98-0.99 | 2/5 | 23 | 0 | 20/3/0 | 0/0/0/0 | ok | 4117/749 (2445) | yes |
| - | 19599 | STTC | STTC | STTC | MI (runner_up) | -0.017 | 5 | negative_total | 0.98-0.99 | 3/5 | 26 | 0 | 26/0/0 | 0/0/0/0 | ok | 4372/758 (3566) | yes |
| - | 4166 | MI | MI | MI | NORM (runner_up) | -0.004 | 3 | negative_total,partial_delineation | 0.98-0.98 | 4/5 | 22 | 0 | 20/2/0 | 0/0/0/0 | ok | 4370/1036 (3071) | yes |
| - | 4223 | CD | CD | CD | NORM (runner_up) | +0.016 | 6 | - | 0.99-0.99 | 2/5 | 22 | 0 | 22/0/0 | 0/0/0/0 | ok | 4250/637 (3456) | yes |
| - | 6365 | NORM | NORM | NORM | MI (confusable) | +0.124 | 4 | low_probability_contrast,confusable_contrast | 0.99-1.00 | 5/5 | 20 | 0 | 20/0/0 | 0/0/0/0 | ok | 4224/643 (3233) | yes |
| - | 7023 | MI,STTC | MI | MI,STTC | STTC (runner_up) | +0.061 | 4 | - | 0.97-0.98 | 1/5 | 16 | 0 | 15/1/0 | 0/0/0/0 | ok | 4139/727 (2503) | yes |
| - | 7205 | NORM | NORM | NORM | MI (runner_up) | +0.046 | 4 | - | 0.99-0.99 | 5/5 | 17 | 0 | 15/2/0 | 0/0/0/0 | ok | 4113/638 (2994) | yes |
| - | 7653 | MI | STTC | MI,STTC,HYP | HYP (runner_up) | -0.131 | 3 | negative_total | 0.98-0.98 | 3/5 | 24 | 0 | 24/0/0 | 0/0/0/0 | ok | 4397/983 (3830) | yes |
| - | 889 | NORM | MI | MI | NORM (runner_up) | -0.014 | 5 | negative_total | 0.98-0.98 | 2/5 | 25 | 0 | 25/0/0 | 0/0/0/0 | ok | 4418/905 (3384) | yes |
| - | 946 | CD | CD | CD | NORM (confusable) | +0.058 | 3 | low_probability_contrast,confusable_contrast | 0.98-0.99 | 4/5 | 19 | 0 | 16/3/0 | 0/0/0/0 | ok | 3980/767 (2639) | yes |
| - | 9658 | NORM | NORM | NORM | MI (runner_up) | +0.051 | 5 | - | 0.99-0.99 | 5/5 | 21 | 0 | 21/0/0 | 0/0/0/0 | ok | 4228/631 (3045) | yes |
| - | 9718 | STTC | STTC | STTC | NORM (runner_up) | -0.032 | 3 | negative_total | 0.98-0.98 | 1/5 | 20 | 0 | 18/1/1 | 1/0/0/0 | ok | 4181/643 (3350) | yes |

LLM calls in this run: 0 new, 16 from the response cache. Calls logged for Pacific date 2026-12-28: 21 (data/cache/llm/calls.jsonl; the API does not report the remaining quota).
Set -: 16 records, substantive claims 325 (pass 303 / warn 19 / fail 3), meta claims 0, summary framing ok 16/16.

Case index: `data/indices/case_v2` (17084 training cases, folds [1, 2, 3, 4, 5, 6, 7, 8]), built from commit `9157c4803c296e9844667d7a69a26a8de7181687` (dirty tree: False).
Embedding model: `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (sentence-transformers 5.6.0, transformers 5.14.1). Details: `case_index_provenance.json`.
