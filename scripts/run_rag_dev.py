# scripts/run_rag_dev.py
#
# End-to-end RAG development run (Layers 1-5) on a few FOLD-9 records.
#
# Record selection (fixed rule, --seed): fold-9 records with delineation
# quality "ok", shuffled with numpy default_rng(seed); for each predicted
# class (calibrated top-1) the first record in that order, except that the
# STTC record must have a NEGATIVE total net ΔIG (the flat-baseline case).
# --ecg-ids overrides the selection (fold-9 ids only). --sets FILE --which
# original A B runs named record sets from scripts/select_rag_sets.py
# (results_term/rag_dev_v3/sets.json); each record keeps its set label.
#
# Per record, results_term/<name>/<ecg_id>_<pred>/:
#   prompt.md            system + user prompt exactly as sent
#   raw_output.md        the LLM's text
#   claims.json          parsed claims (text, tags, offsets)
#   verification.json    4 checks per claim + aggregate
#   verification.md      readable verification report
#   evidence.json        RecordEvidence (all cells), measured features, query, retrieval hits
#   llm.json             model, stop reason, usage, cost, request id, cache hit
# plus run_config.json (git commit + dirty flag, config, pinned model) and summary.md.
#
# Fold 10 is refused: this is a development script.
#
# Quotas: if the provider's daily quota runs out, the run stops cleanly
# (exit code 3) after writing summary.md for the records done so far. Rerun
# the same command after the reset: finished calls come from the response
# cache (data/cache/llm/) and the run continues where it stopped.
#
#   python -m scripts.run_rag_dev --seed 0                 # 5 records, one per predicted class
#   python -m scripts.run_rag_dev --seed 0 --dry-run       # prompts only, no API call
#   python -m scripts.run_rag_dev --seed 0 --no-features   # without Block 3

import argparse
import dataclasses
import json
import os
import sys
from enum import Enum

import numpy as np
import torch

from configs.config_1d import (
    CLASS_NAMES, DATA_ROOT, INDEX_DIR, LLM_MODEL, LLM_MODEL_VERSION, LLM_PROVIDER, MODEL_CHECKPOINT, NUM_CLASSES,
    SAMPLING_RATE,
)
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.generation.generator import ExplanationGenerator
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.rag_pipeline import analyse_record, explain_record, thresholds_dict
from src_ecg_1d.retrieval.retriever import Retriever
from src_ecg_1d.segments.delineation import record_delineation
from src_ecg_1d.training.calibration import calibration_path_for, load_calibration_for_checkpoint
from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint
from src_ecg_1d.utils.run_logging import require_clean_tree, save_run_config
from src_ecg_1d.verification.report import CheckStatus
from src_ecg_1d.verification.verifier import Verifier


def _default(o):
    if isinstance(o, Enum):
        return o.value
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default, ensure_ascii=False)


def select_records(model, cal, loader, recs, device, seed, analyse):
    """One fold-9 record per predicted class (rule in the module docstring)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(recs))
    chosen, tried = {}, 0
    for i in order:
        r = recs[i]
        if record_delineation(r).quality != "ok":
            continue
        x = torch.tensor(loader.load_ecg(r["record_path"])[None], dtype=torch.float32, device=device)
        with torch.no_grad():
            probs = cal.probs(model(x)[0].float().cpu().numpy()[None])[0]
        c = CLASS_NAMES[int(np.argmax(probs))]
        if c in chosen:
            continue
        if c == "STTC":
            tried += 1
            a = analyse(r)
            if a.evidence.total_net_share >= 0:
                continue
        chosen[c] = r
        if len(chosen) == NUM_CLASSES:
            break
    return [chosen[c] for c in CLASS_NAMES if c in chosen]


def case_index_provenance(retriever) -> dict:
    """What the case index is and where it came from: case count (checked
    three ways), build metadata, the git commit it was built from (from the
    builder's run_config under results_term/rag_indices/), and the embedding
    model actually loaded for queries."""
    case_dir = retriever.case_dir
    meta_path = os.path.join(case_dir, "build_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else None
    build_cfg_path = os.path.join("results_term", "rag_indices", os.path.basename(os.path.normpath(case_dir)),
                                  "run_config.json")
    build_cfg = json.load(open(build_cfg_path)) if os.path.exists(build_cfg_path) else None
    n_meta, n_faiss = len(retriever.case_index.entries), int(retriever.case_index.index.ntotal)
    if meta is not None and not (meta["n_entries"] == n_meta == n_faiss):
        sys.exit(f"case index inconsistent: build_meta {meta['n_entries']}, metadata {n_meta}, faiss {n_faiss}")
    if meta is not None and set(meta["folds"]) - set(range(1, 9)):
        sys.exit(f"case index contains non-training folds: {meta['folds']}")
    return {
        "case_dir": case_dir, "n_cases": n_meta, "n_cases_faiss": n_faiss,
        "n_cases_build_meta": meta["n_entries"] if meta else None,
        "folds": meta["folds"] if meta else None,
        "built_from_commit": build_cfg["git"]["commit"] if build_cfg else None,
        "built_from_dirty_tree": build_cfg["git"]["dirty"] if build_cfg else None,
        "build_command": build_cfg["command"] if build_cfg else None,
        "build_created": build_cfg["created"] if build_cfg else None,
        "build_run_config": build_cfg_path if build_cfg else None,
        "build_meta": meta,
        "text_version": retriever.case_text_version,
        "faiss_sha256": file_sha256(os.path.join(case_dir, "case_index.faiss")),
        "embedder_at_query_time": retriever.embedder.provenance(),
    }


def report_md(rep, ev) -> str:
    m = rep.aggregate_metrics
    sf = m.get("summary_framing") or {}
    L = [f"# Verification report (ecg_id {ev.ecg_id}: {ev.pred_class} over {ev.contrast_class})", "",
         f"Substantive claims: {m['total_claims']} (pass {m['passed']}, warn {m['warned']}, fail {m['failed']}); "
         f"meta claims (about the references or the report; not counted): {m.get('n_meta', 0)}; "
         f"untagged clinical sentences: {m['untagged_sentence_count']}",
         f"Summary framing (record-level): {'ok' if sf.get('ok') else 'PROBLEMS: ' + '; '.join(sf.get('problems', []))}"
         f" (called positive: {', '.join(sf.get('positive', [])) or 'none'})", "",
         "Failures per check: " + ", ".join(f"{k} {v}" for k, v in m["check_failure_counts"].items()),
         "Warnings per check: " + ", ".join(f"{k} {v}" for k, v in m["check_warning_counts"].items()), "",
         "| # | kind | status | claim | tags | check results |", "|---|---|---|---|---|---|"]
    for i, cv in enumerate(rep.claim_verifications, 1):
        res = "<br>".join(f"{r.check_name}: **{r.status.value}**" + (f" ({r.message})" if r.status != CheckStatus.PASS
                                                                     else "") for r in cv.check_results)
        txt = cv.claim.claim_text.replace("|", "\\|")
        status = "(not counted)" if cv.claim.kind == "meta" else cv.overall_status.value
        L.append(f"| {i} | {cv.claim.kind} | {status} | {txt} | {', '.join(cv.claim.tag_ids)} | {res} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=9)
    ap.add_argument("--ecg-ids", type=int, nargs="*", default=None)
    ap.add_argument("--sets", default=None, help="sets.json from scripts.select_rag_sets")
    ap.add_argument("--which", nargs="*", default=["original", "A", "B"], help="sets to run (original, A, B)")
    ap.add_argument("--name", default="rag_dev", help="results_term/<name>/")
    ap.add_argument("--no-features", action="store_true", help="omit Block 3 (measured features)")
    ap.add_argument("--dry-run", action="store_true", help="build and save prompts; no LLM call")
    ap.add_argument("--no-cache", action="store_true", help="ignore the LLM response cache")
    ap.add_argument("--case-dir", default=None, help="case index directory (default data/indices/<config CASE_INDEX_NAME>, i.e. case_v2)")
    ap.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    ap.add_argument("--allow-dirty", action="store_true", help="development only; never report these numbers")
    args = ap.parse_args(argv)
    if args.fold != 9:
        sys.exit("run_rag_dev is a development script: fold 9 only (fold 10 is reserved for the final evaluation).")
    git = require_clean_tree(args.allow_dirty, "run_rag_dev")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
    model.to(device).eval()
    cal = load_calibration_for_checkpoint(args.checkpoint)
    thr = thresholds_dict(cal)
    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    recs = [r for r in loader.get_records() if r["strat_fold"] == 9]

    cache = {}

    def analyse(r):
        if r["ecg_id"] not in cache:
            cache[r["ecg_id"]] = analyse_record(model, cal, loader, r, device)
        return cache[r["ecg_id"]]

    set_of = {}
    if args.sets:
        sj = json.load(open(args.sets))
        args.ecg_ids = []
        for w in args.which:
            ids = sj["original_5"] if w == "original" else sj[w]
            for i in ids:
                set_of[int(i)] = w
            args.ecg_ids += [int(i) for i in ids]
    if args.ecg_ids:
        by_id = {int(r["ecg_id"]): r for r in recs}
        missing = [i for i in args.ecg_ids if i not in by_id]
        if missing:
            sys.exit(f"not fold-9 records: {missing}")
        chosen = [by_id[i] for i in args.ecg_ids]
    else:
        chosen = select_records(model, cal, loader, recs, device, args.seed, analyse)

    retriever = Retriever(INDEX_DIR, case_dir=args.case_dir)
    llm = None
    if not args.dry_run:
        from src_ecg_1d.generation.llm_client import build_llm_client
        llm = build_llm_client(use_cache=not args.no_cache)
    gen = ExplanationGenerator(llm)
    verifier = Verifier(embedder=retriever.embedder)

    out_root = os.path.join("results_term", args.name)
    os.makedirs(out_root, exist_ok=True)
    case_prov = case_index_provenance(retriever)
    dump(case_prov, os.path.join(out_root, "case_index_provenance.json"))
    save_run_config(out_root, vars(args), {
        "llm_provider": LLM_PROVIDER, "llm_model": LLM_MODEL, "llm_model_version": LLM_MODEL_VERSION,
        "llm_settings": llm.settings() if llm else None,
        "sdk_versions": {m: getattr(__import__(m, fromlist=["__version__"]), "__version__", None)
                         for m in ("google.genai", "anthropic")},
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "calibration_sha256": file_sha256(calibration_path_for(args.checkpoint)),
        "case_index_dir": retriever.case_dir, "case_index_size": len(retriever.case_index.entries),
        "textbook_passages": len(retriever.textbook_index.passages), "git_at_start": git,
        "case_index": {k: v for k, v in case_prov.items() if k != "build_meta"}})

    from src_ecg_1d.generation.llm_client import DailyQuotaExceeded
    rows, stopped = [], None
    for r in chosen:
        a = analyse(r)
        ev = a.evidence
        d = os.path.join(out_root, f"{a.ecg_id}_{ev.pred_class}")
        os.makedirs(d, exist_ok=True)
        try:
            res = explain_record(a, retriever, gen, verifier, thr, use_features=not args.no_features,
                                 call_llm=not args.dry_run)
        except DailyQuotaExceeded as e:
            stopped = str(e)
            print(f"[STOP] {e}\n       {len(rows)}/{len(chosen)} records done; rerun the same command after the "
                  f"reset to resume from the cache.")
            break
        sp = res["prompt"]
        with open(os.path.join(d, "prompt.md"), "w") as f:
            f.write(f"<!-- {LLM_PROVIDER} {LLM_MODEL} version {LLM_MODEL_VERSION}; settings "
                    f"{json.dumps(llm.settings()) if llm else '(dry run)'} -->\n\n"
                    f"# SYSTEM\n\n{sp.system_prompt}\n\n# USER\n\n{sp.user_prompt}\n")
        rr = res["retrieval"]
        dump({"ecg_id": a.ecg_id, "true_labels": a.true_labels, "evidence": ev.to_dict(),
              "features": a.features.to_dict() if a.features else None, "query": a.query,
              "case_query": rr.case_query_text,
              "textbook": [{"id": t.passage.passage_id, "sim": t.similarity_score} for t in rr.textbook_results],
              "cases": [{"id": c.entry.record_id, "sim": c.similarity_score, "true": c.entry.true_labels,
                         "pred": c.entry.pred_class, "contrast": c.entry.contrast_class}
                        for c in rr.case_results]}, os.path.join(d, "evidence.json"))
        sims = [c.similarity_score for c in rr.case_results]
        row = {"set": set_of.get(a.ecg_id, "-"), "ecg_id": a.ecg_id, "true": ",".join(a.true_labels),
               "pred": ev.pred_class, "positive": ",".join(ev.positive_labels),
               "case_sim": f"{min(sims):.2f}-{max(sims):.2f}" if sims else "-",
               "case_pred_match": sum(c.entry.pred_class == ev.pred_class for c in rr.case_results),
               "contrast": f"{ev.contrast_class} ({ev.contrast_source})", "net": ev.total_net_share,
               "n_sup": ev.n_supporting, "flags": ",".join(ev.flags), "dir": d}
        if not args.dry_run:
            g, rep = res["generation"], res["report"]
            open(os.path.join(d, "raw_output.md"), "w").write(
                f"<!-- {g.llm.provider} {g.llm.model} (version {g.llm.model_version}), "
                f"settings {json.dumps(g.llm.settings)} -->\n\n{g.raw_response}\n")
            dump([dataclasses.asdict(c) for c in g.parsed_response.claims], os.path.join(d, "claims.json"))
            dump({"claims": [{"claim": dataclasses.asdict(cv.claim), "overall": cv.overall_status.value,
                              "checks": [dataclasses.asdict(x) for x in cv.check_results]}
                             for cv in rep.claim_verifications],
                  "untagged_sentences": rep.untagged_sentences, "aggregate": rep.aggregate_metrics},
                 os.path.join(d, "verification.json"))
            open(os.path.join(d, "verification.md"), "w").write(report_md(rep, ev))
            dump(dataclasses.asdict(g.llm), os.path.join(d, "llm.json"))
            m = rep.aggregate_metrics
            row.update(n_meta=m["n_meta"], framing_ok=(m["summary_framing"] or {}).get("ok"),
                       claims=m["total_claims"], passed=m["passed"], warned=m["warned"], failed=m["failed"],
                       fail_by_check=m["check_failure_counts"], cost=g.llm.cost_usd, cached=g.llm.cached,
                       in_tok=g.llm.usage.get("input_tokens"), out_tok=g.llm.usage.get("output_tokens"),
                       think_tok=g.llm.usage.get("thinking_tokens"), seconds=g.llm.seconds)
        rows.append(row)
        print(f"[{a.ecg_id}] {ev.pred_class} vs {ev.contrast_class} net {ev.total_net_share:+.3f} "
              f"flags {ev.flags} -> {d}" + (f"  claims {row.get('claims')} fail {row.get('failed')} "
                                            f"${row.get('cost', 0):.4f}" if not args.dry_run else ""))

    L = [f"# RAG dev run (fold 9, seed {args.seed}, {LLM_PROVIDER} {LLM_MODEL} version {LLM_MODEL_VERSION}"
         f"{', no features' if args.no_features else ''}{', DRY RUN' if args.dry_run else ''})", "",
         "| set | ecg_id | true | pred | called positive | contrast | total net | n supporting | flags | "
         "case sim (top 5) | cases with same pred | substantive claims | meta claims | pass/warn/fail | "
         "fails by check (1/2/3/4) | summary framing | in/out (thinking) tokens | cached |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in rows:
        fb = w.get("fail_by_check")
        cells = [w["set"], w["ecg_id"], w["true"], w["pred"], w["positive"] or "-", w["contrast"], f"{w['net']:+.3f}",
                 w["n_sup"], w["flags"] or "-", w["case_sim"], f"{w['case_pred_match']}/5",
                 w.get("claims", "-"), w.get("n_meta", "-"),
                 f"{w.get('passed', '-')}/{w.get('warned', '-')}/{w.get('failed', '-')}",
                 "/".join(str(v) for v in fb.values()) if fb else "-",
                 {True: "ok", False: "**problems**"}.get(w.get("framing_ok"), "-"),
                 f"{w.get('in_tok', '-')}/{w.get('out_tok', '-')} ({w.get('think_tok', '-')})",
                 ("yes" if w.get("cached") else "no") if "cost" in w else "-"]
        L.append("| " + " | ".join(str(c) for c in cells) + " |")
    if rows and "cost" in rows[0]:
        import datetime
        from zoneinfo import ZoneInfo
        from src_ecg_1d.generation.llm_client import calls_on
        today = datetime.datetime.now(datetime.timezone.utc).astimezone(ZoneInfo("America/Los_Angeles")).date()
        n_new = sum(1 for w in rows if not w.get("cached"))
        L += ["", f"LLM calls in this run: {n_new} new, {len(rows) - n_new} from the response cache. Calls logged for "
                  f"Pacific date {today}: {calls_on(today.isoformat())} (data/cache/llm/calls.jsonl; the API does not "
                  f"report the remaining quota)."]
        for st in dict.fromkeys(w["set"] for w in rows):
            g = [w for w in rows if w["set"] == st]
            L.append(f"Set {st}: {len(g)} records, substantive claims {sum(w['claims'] for w in g)} "
                     f"(pass {sum(w['passed'] for w in g)} / warn {sum(w['warned'] for w in g)} / fail "
                     f"{sum(w['failed'] for w in g)}), meta claims {sum(w['n_meta'] for w in g)}, summary framing ok "
                     f"{sum(bool(w['framing_ok']) for w in g)}/{len(g)}.")
    e = case_prov["embedder_at_query_time"]
    L += ["", f"Case index: `{retriever.case_dir}` ({case_prov['n_cases']} training cases, folds "
              f"{case_prov['folds']}), built from commit `{case_prov['built_from_commit']}` "
              f"(dirty tree: {case_prov['built_from_dirty_tree']}).",
          f"Embedding model: `{e['model']}` revision `{e['revision_loaded']}` "
          f"(sentence-transformers {e['sentence_transformers']}, transformers {e['transformers']}). "
          "Details: `case_index_provenance.json`."]
    if llm is not None and llm.quota_events:
        L += ["", f"429 responses seen: {llm.quota_events}"]
    if stopped:
        L += ["", f"**STOPPED: {stopped}. Rerun the same command after the reset to resume.**"]
    open(os.path.join(out_root, "summary.md"), "w").write("\n".join(L) + "\n")
    dump(rows, os.path.join(out_root, "summary.json"))
    print("\n".join(L))
    if stopped:
        sys.exit(3)


if __name__ == "__main__":
    main()
