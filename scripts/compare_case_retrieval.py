# scripts/compare_case_retrieval.py
#
# Case retrieval before vs after the evidence-only case text (step 4 of
# rag_dev_v3), on fold-9 queries (FOLD 9 ONLY):
#   before  data/indices/case     text v1: class-named summaries (record_evidence_query) for cases and query
#   after   data/indices/case_v2  text v2: evidence-only text (retrieval/case_text.py) for cases and query
# Records: the 45 rag_dev_v3 records (results_term/rag_dev_v3/sets.json) plus
# a numpy default_rng(seed) sample of other fold-9 records (default 155, 200 in all).
# Per index: the distribution of the top-5 cosine similarities, the spread
# top-1 − top-5, and how often the retrieved cases share the query's predicted
# class / contrast class / have the query's predicted class among their true
# labels; plus the full top-5 lists for --show records (default 2727).
#
#   python -m scripts.compare_case_retrieval --seed 0
# Output: results_term/rag_indices/retrieval_compare/{compare.md, compare.json, run_config.json}

import argparse
import json
import os
import sys

import numpy as np
import torch

from configs.config_1d import DATA_ROOT, INDEX_DIR, MODEL_CHECKPOINT, NUM_CLASSES, SAMPLING_RATE
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.rag_pipeline import analyse_record
from src_ecg_1d.retrieval.case_index import CaseIndex
from src_ecg_1d.retrieval.embedder import Embedder
from src_ecg_1d.training.calibration import load_calibration_for_checkpoint
from src_ecg_1d.utils.checkpoints import load_model_checkpoint
from src_ecg_1d.utils.run_logging import require_clean_tree, save_run_config


def q(v, p):
    return float(np.percentile(v, p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-extra", type=int, default=155)
    ap.add_argument("--before", default=os.path.join(INDEX_DIR, "case"))
    ap.add_argument("--after", default=os.path.join(INDEX_DIR, "case_v2"))
    ap.add_argument("--sets", default=os.path.join("results_term", "rag_dev_v3", "sets.json"))
    ap.add_argument("--show", type=int, nargs="*", default=[2727])
    ap.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    git = require_clean_tree(args.allow_dirty, "compare_case_retrieval")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
    model.to(device).eval()
    cal = load_calibration_for_checkpoint(args.checkpoint)
    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    recs = {int(r["ecg_id"]): r for r in loader.get_records() if r["strat_fold"] == 9}
    sj = json.load(open(args.sets))
    ids = list(dict.fromkeys(sj["original_5"] + sj["A"] + sj["B"]))
    rest = sorted(set(recs) - set(ids))
    rng = np.random.default_rng(args.seed)
    ids += [rest[i] for i in sorted(rng.choice(len(rest), args.n_extra, replace=False))]
    if any(recs[i]["strat_fold"] != 9 for i in ids):
        sys.exit("fold 9 only")

    emb = Embedder()
    idx = {}
    for name, d in (("before", args.before), ("after", args.after)):
        ci = CaseIndex(emb)
        ci.load(d)
        meta = json.load(open(os.path.join(d, "build_meta.json")))
        idx[name] = (ci, meta.get("text_version", 1), d, len(ci.entries))

    per = {"before": [], "after": []}
    shown = {}
    for eid in ids:
        a = analyse_record(model, cal, loader, recs[eid], device)
        ev = a.evidence
        for name, (ci, tv, d, n) in idx.items():
            res = ci.query(a.case_query if tv >= 2 else a.query, top_k=5)
            sims = [r.similarity_score for r in res]
            per[name].append({
                "ecg_id": eid, "pred": ev.pred_class, "sims": sims,
                "same_pred": float(np.mean([r.entry.pred_class == ev.pred_class for r in res])),
                "same_contrast": float(np.mean([r.entry.contrast_class == ev.contrast_class for r in res])),
                "pred_in_true": float(np.mean([ev.pred_class in r.entry.true_labels for r in res]))})
            if eid in args.show:
                shown.setdefault(eid, {"pred": ev.pred_class, "contrast": ev.contrast_class,
                                       "true": a.true_labels, "case_query": a.case_query, "query": a.query})[name] = [
                    {"id": r.entry.record_id, "sim": round(r.similarity_score, 4), "true": r.entry.true_labels,
                     "pred": r.entry.pred_class, "contrast": r.entry.contrast_class} for r in res]

    # base rate: share of training cases with each predicted class
    base = {}
    for name, (ci, *_ ) in idx.items():
        preds = [e.pred_class for e in ci.entries]
        base[name] = {c: preds.count(c) / len(preds) for c in set(preds)}
    summ = {}
    for name, rows in per.items():
        S = np.array([r["sims"] for r in rows])
        summ[name] = {"index": idx[name][2], "text_version": idx[name][1], "n_cases": idx[name][3], "n_queries": len(rows),
                      "top1": {p: q(S[:, 0], p) for p in (5, 50, 95)}, "top5": {p: q(S[:, 4], p) for p in (5, 50, 95)},
                      "all_top5": {p: q(S, p) for p in (0, 5, 25, 50, 75, 95, 100)},
                      "spread_top1_minus_top5_median": float(np.median(S[:, 0] - S[:, 4])),
                      "same_pred": float(np.mean([r["same_pred"] for r in rows])),
                      "same_contrast": float(np.mean([r["same_contrast"] for r in rows])),
                      "pred_in_true": float(np.mean([r["pred_in_true"] for r in rows])),
                      "same_pred_chance": float(np.mean([base[name].get(r["pred"], 0) for r in rows]))}
    out = os.path.join("results_term", "rag_indices", "retrieval_compare")
    os.makedirs(out, exist_ok=True)
    json.dump({"summary": summ, "shown": shown, "per_query": per, "ecg_ids": ids}, open(os.path.join(out, "compare.json"), "w"),
              indent=1)
    save_run_config(out, vars(args), {"git_at_start": git})
    b, a = summ["before"], summ["after"]
    L = ["# Case retrieval: class-named summaries (before) vs evidence-only text (after)", "",
         f"{len(ids)} fold-9 queries (the 45 rag_dev_v3 records + {args.n_extra} random fold-9 records, seed "
         f"{args.seed}); top-5 cases per query.", "",
         "| | before (`" + b["index"] + "`, text v1) | after (`" + a["index"] + "`, text v2) |", "|---|---|---|",
         f"| cases in index | {b['n_cases']} | {a['n_cases']} |"]
    for p in (0, 5, 25, 50, 75, 95, 100):
        L.append(f"| top-5 similarity, {'min' if p == 0 else 'max' if p == 100 else f'p{p}'} | {b['all_top5'][p]:.3f} | "
                 f"{a['all_top5'][p]:.3f} |")
    L += [f"| top-1 similarity, median | {b['top1'][50]:.3f} | {a['top1'][50]:.3f} |",
          f"| top-5 similarity (5th case), median | {b['top5'][50]:.3f} | {a['top5'][50]:.3f} |",
          f"| spread top-1 − top-5, median | {b['spread_top1_minus_top5_median']:.3f} | "
          f"{a['spread_top1_minus_top5_median']:.3f} |",
          f"| retrieved cases with the query's predicted class | {100 * b['same_pred']:.1f}% | {100 * a['same_pred']:.1f}% |",
          f"| ... expected by chance (index base rate) | {100 * b['same_pred_chance']:.1f}% | "
          f"{100 * a['same_pred_chance']:.1f}% |",
          f"| retrieved cases with the query's contrast class | {100 * b['same_contrast']:.1f}% | "
          f"{100 * a['same_contrast']:.1f}% |",
          f"| retrieved cases whose true labels include the query's predicted class | {100 * b['pred_in_true']:.1f}% | "
          f"{100 * a['pred_in_true']:.1f}% |", ""]
    for eid, s in shown.items():
        L += [f"## Record {eid} (true {', '.join(s['true'])}; predicted {s['pred']}, contrast {s['contrast']})", "",
              f"Case query after: \"{s['case_query']}\"", "",
              "| rank | before: case (true labels; pred) | sim | after: case (true labels; pred) | sim |", "|---|---|---|---|---|"]
        for k in range(5):
            x, y = s["before"][k], s["after"][k]
            L.append(f"| {k + 1} | {x['id']} ({', '.join(x['true'])}; {x['pred']}) | {x['sim']:.3f} | "
                     f"{y['id']} ({', '.join(y['true'])}; {y['pred']}) | {y['sim']:.3f} |")
        L.append("")
    open(os.path.join(out, "compare.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
