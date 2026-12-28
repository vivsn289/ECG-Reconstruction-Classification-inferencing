# rag_dev_v2: rerun of rag_dev with the full case index (fold 9, seed 0)

Command (clean tree, commit `8d64460`):
`python -m scripts.run_rag_dev --seed 0 --name rag_dev_v2`

Only the case index changed from `results_term/rag_dev/` (`7af2071`, 50-case
`data/indices/case_limit50`). Model, calibration, LLM settings, prompt
template and verifier code are unchanged. The record selection rule and seed
are unchanged, so the five records are the same five as in rag_dev.

## Case index

| | |
|---|---|
| directory | `data/indices/case` (not in git) |
| cases | 17,084 (build_meta, case_metadata.json and FAISS `ntotal` agree; 0 skipped) |
| folds | 1–8 only (strat_fold) |
| built from | commit `d8542f95cb99c67f1433ba4d1fb5ab538c6e8fb6`, clean tree, 2026-12-28 08:52, `build_case_index --seed 0`, 2318 s |
| classifier | `checkpoints/term/bce_full_seed42/best.pt` sha256 `974b2904…`, calibration sha256 `1b3c7d68…` |
| FAISS file sha256 | `95fd1469f2f2bb8f6267a3019d900674a90298e37f6397eeed1c3af785a6e24b` |
| build provenance | `results_term/rag_indices/case/run_config.json` |

## Embedding model

`sentence-transformers/all-MiniLM-L6-v2`, Hugging Face revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384-d; sentence-transformers
5.6.0, transformers 5.14.1, faiss 1.14.3.

The build at `d8542f9` did not yet record the revision. It is inferred: the
local HF cache holds exactly one snapshot of the model (this revision,
downloaded 2026-07-16; `refs/main` unchanged since then). From `8d64460` on,
the revision is pinned (`configs.config_1d.EMBEDDING_MODEL_REVISION`), and the
loaded revision is recorded at query time (`case_index_provenance.json`) and
in future builds (`build_meta.json["embedder"]`).

## What changed versus rag_dev

Retrieval: the top-5 similar cases now come from 17,084 cases instead of 50.
Cosine similarities rose from 0.56–0.93 to 0.97–1.00 (NORM 21837: 1.000 for
all five). Most retrieved cases share the predicted class. The prompts
changed, so all five LLM calls were fresh (no cache hits).

Verification: 89 claims, 80 pass / 2 warn / 7 fail (rag_dev: 82 claims,
78 / 4 / 0). Reading the 7 failures by hand, all 7 are verifier false
positives, not errors in the explanation:

| record | claim (short) | check | why it is a false positive |
|---|---|---|---|
| 17165, 21837 | "Sokolow-Lyon / Cornell criteria … not met [M1]" | 3 | negation after the noun ("are not met") not detected; read as asserting LVH voltage |
| 17165 | "normal QRS duration …; wide QRS boundaries can be underestimated [M1]" | 3 | a methodological caveat read as asserting a prolonged QRS |
| 21837 | "Lead II delineation boundaries may underestimate wide QRS [M1]" | 3 | method statement (delineation is on lead II) read as a lead-II finding; borderline |
| 3433 | "QRS in Lead I pushed towards STTC [E2]" | 4 | E2 is lead I QRS +0.034 (correct); the verifier lost the lead and checked QRS over all leads (−0.023) |
| 3433 | "evidence towards STTC over CD is weak and mixed, net ΔIG negative (−0.031) [E0]" | 3 | direction extractor reads "towards STTC" as a support claim despite the stated negative net |
| 7856 | "No individual cells … push towards STTC over HYP [E0]" | 3 | negated direction claim read as an assertion |

These are fold-9 development findings; any verifier fix made because of them
must be judged afterwards on records it was not tuned on.
