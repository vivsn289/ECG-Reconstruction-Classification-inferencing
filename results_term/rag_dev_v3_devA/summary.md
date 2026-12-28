# RAG dev run (fold 9, seed 0, gemini gemini-3.6-flash version 3.6-flash-07-2026)

| set | ecg_id | true | pred | called positive | contrast | total net | n supporting | flags | case sim (top 5) | cases with same pred | substantive claims | meta claims | pass/warn/fail | fails by check (1/2/3/4) | summary framing | in/out (thinking) tokens | cached |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 9658 | NORM | NORM | NORM | MI (runner_up) | +0.051 | 5 | - | 0.99-0.99 | 5/5 | 21 | 0 | 21/0/0 | 0/0/0/0 | ok | 4228/631 (3045) | no |
| A | 6365 | NORM | NORM | NORM | MI (confusable) | +0.124 | 4 | low_probability_contrast,confusable_contrast | 0.99-1.00 | 5/5 | 20 | 0 | 20/0/0 | 0/0/0/0 | ok | 4224/643 (3233) | no |
| A | 7205 | NORM | NORM | NORM | MI (runner_up) | +0.046 | 4 | - | 0.99-0.99 | 5/5 | 17 | 0 | 13/3/1 | 0/0/1/1 | ok | 4113/638 (2994) | no |
| A | 17294 | STTC | NORM | - | MI (runner_up) | +0.023 | 5 | - | 0.98-0.99 | 3/5 | 16 | 0 | 9/4/3 | 1/0/2/0 | ok | 4296/699 (4020) | no |
| A | 4166 | MI | MI | MI | NORM (runner_up) | -0.004 | 3 | negative_total,partial_delineation | 0.98-0.98 | 4/5 | 24 | 0 | 22/2/0 | 0/0/0/0 | ok | 4370/1036 (3071) | no |
| A | 889 | NORM | MI | MI | NORM (runner_up) | -0.014 | 5 | negative_total | 0.98-0.98 | 2/5 | 27 | 0 | 24/0/3 | 2/0/1/0 | ok | 4418/905 (3384) | no |
| A | 7023 | MI,STTC | MI | MI,STTC | STTC (runner_up) | +0.061 | 4 | - | 0.97-0.98 | 1/5 | 16 | 0 | 11/3/2 | 0/0/1/1 | ok | 4139/727 (2503) | no |
| A | 16858 | CD,MI | MI | MI,STTC | STTC (runner_up) | +0.083 | 5 | partial_delineation | 0.99-0.99 | 0/5 | 22 | 0 | 19/3/0 | 0/0/0/0 | ok | 4391/769 (3410) | no |
| A | 7653 | MI | STTC | MI,STTC,HYP | HYP (runner_up) | -0.131 | 3 | negative_total | 0.98-0.98 | 3/5 | 24 | 0 | 22/1/1 | 0/0/1/0 | ok | 4397/983 (3830) | no |
| A | 11505 | HYP,STTC | STTC | STTC,HYP | HYP (runner_up) | -0.076 | 2 | negative_total | 0.98-0.99 | 2/5 | 18 | 0 | 15/2/1 | 0/0/1/0 | ok | 4245/631 (2637) | no |
| A | 9718 | STTC | STTC | STTC | NORM (runner_up) | -0.032 | 3 | negative_total | 0.98-0.98 | 1/5 | 20 | 0 | 18/1/1 | 1/0/0/0 | ok | 4181/643 (3350) | no |
| A | 19599 | STTC | STTC | STTC | MI (runner_up) | -0.017 | 5 | negative_total | 0.98-0.99 | 3/5 | 26 | 0 | 24/0/2 | 0/0/2/0 | ok | 4372/758 (3566) | no |
| A | 19232 | CD,HYP | CD | CD,HYP | HYP (runner_up) | +0.051 | 3 | - | 0.98-0.99 | 2/5 | 23 | 0 | 20/3/0 | 0/0/0/0 | ok | 4117/749 (2445) | no |
| A | 12168 | CD | CD | MI,CD | MI (runner_up) | +0.037 | 3 | - | 0.99-0.99 | 1/5 | 14 | 0 | 12/1/1 | 0/0/1/0 | ok | 4116/592 (2715) | no |
| A | 4223 | CD | CD | CD | NORM (runner_up) | +0.016 | 6 | - | 0.99-0.99 | 2/5 | 22 | 0 | 21/0/1 | 0/0/1/0 | ok | 4250/637 (3456) | no |
| A | 946 | CD | CD | CD | NORM (confusable) | +0.058 | 3 | low_probability_contrast,confusable_contrast | 0.98-0.99 | 4/5 | 19 | 0 | 15/3/1 | 0/0/1/0 | ok | 3980/767 (2639) | no |

LLM calls in this run: 16 new, 0 from the response cache. Calls logged for Pacific date 2026-12-28: 21 (data/cache/llm/calls.jsonl; the API does not report the remaining quota).
Set A: 16 records, substantive claims 329 (pass 286 / warn 26 / fail 17), meta claims 0, summary framing ok 16/16.

Case index: `data/indices/case_v2` (17084 training cases, folds [1, 2, 3, 4, 5, 6, 7, 8]), built from commit `9157c4803c296e9844667d7a69a26a8de7181687` (dirty tree: False).
Embedding model: `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (sentence-transformers 5.6.0, transformers 5.14.1). Details: `case_index_provenance.json`.

429 responses seen: [{'daily': True, 'quota_ids': ['GenerateRequestsPerDayPerProjectPerModel-FreeTier'], 'quota_values': ['20'], 'retry_delay_s': 76126.0}]

**STOPPED: daily quota exhausted for gemini-3.6-flash (quota ids ['GenerateRequestsPerDayPerProjectPerModel-FreeTier'], values ['20']); it resets at midnight Pacific time. Rerun the same command after the reset to resume.**
