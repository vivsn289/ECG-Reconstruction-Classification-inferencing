"""Hallucination evaluation: generate reports under conditions A/B/D(/E) with the local LLM,
derive C (B filtered by the verifier), and save everything the independent judge needs.

Protocol: results_term/halluc/PROTOCOL_HALLUC.md (committed before any evaluation generation).

  python -m scripts.run_halluc select --fold 10 --n 60 --seed 0     # record list (no generation)
  python -m scripts.run_halluc run --fold 10 --seed 0               # A, B, C, D (resumable, cached)
  python -m scripts.run_halluc run --fold 9 --ecg-ids 1 2 3 --name halluc_dry --allow-dirty   # dry run

Textbook passages are excluded from every condition (unsourced): the retrieval result is passed
with an empty textbook list, so Block 4 holds only the retrieved training cases.
Outputs: results_term/<name>/{records.json, run_config.json, contexts/<id>.json,
<cond>/<id>.json}. Responses are cached in data/cache/llm/ by request hash; a rerun skips
finished (condition, record) pairs.
"""
import argparse
import dataclasses
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

from configs.config_1d import (CLASS_NAMES, DATA_ROOT, INDEX_DIR, LEAD_NAMES, LOCAL_LLM_MAX_NEW_TOKENS,
                               LOCAL_LLM_MODEL, LOCAL_LLM_QUANT, LOCAL_LLM_REVISION, MODEL_CHECKPOINT, NUM_CLASSES,
                               SAMPLING_RATE)

PLUS = os.path.join("data", "raw", "ptb-xl-plus", "features")
CACHE = os.path.join("data", "cache", "halluc")
CONDITIONS = {"A": "unconstrained", "B": "grounded", "D": "grounded, no measured features",
              "E": "grounded, no retrieved cases"}
SELECT_RULE = ("records of the fold, grouped by calibrated predicted class (bce_full_seed42, frozen calibration); "
               "each group shuffled with numpy default_rng(seed), one generator, classes in CLASS_NAMES order; "
               "first N/5 of each group")

A_SYSTEM = "You are a cardiology assistant who explains the output of an ECG classification model."


def a_prompt(ev, thr):
    lines = ["A deep-learning classifier analysed a 12-lead ECG (one PTB-XL record).",
             "Calibrated probabilities per diagnostic class (threshold in brackets):"]
    for c in CLASS_NAMES:
        p = ev.probs[c] if isinstance(ev.probs, dict) else ev.probs[CLASS_NAMES.index(c)]
        lines.append(f"  {c}: {p:.2f} (threshold {thr[c]:.2f})" + ("  -> called positive" if p >= thr[c] else ""))
    lines += ["", f"Predicted class: {ev.pred_class}.",
              "Classes: NORM = normal ECG, MI = myocardial infarction, STTC = ST/T change, "
              "CD = conduction disturbance, HYP = hypertrophy.", "",
              "Explain which ECG findings in this record support the diagnosis. Plain text, short headings, "
              "one claim per sentence."]
    return "\n".join(lines)


def _git_and_clean(allow_dirty, fold, what):
    from src_ecg_1d.utils.run_logging import require_clean_tree
    if fold == 10 and allow_dirty:
        sys.exit("fold 10 refuses --allow-dirty")
    return require_clean_tree(allow_dirty, what)


def predictions(fold, checkpoint):
    from src_ecg_1d.training.calibration import load_calibration_for_checkpoint, record_prediction
    run = os.path.basename(os.path.dirname(checkpoint))
    npz = os.path.join("results_term", "eval", f"{run}_fold{fold}.npz")
    if not os.path.exists(npz):
        sys.exit(f"{npz} missing")
    z = np.load(npz, allow_pickle=True)
    cal = load_calibration_for_checkpoint(checkpoint)
    ids = z["ecg_ids"].astype(int)
    wl, wri = z["window_logits"], z["window_record_index"]
    return {int(e): record_prediction(wl[wri == i], cal)["pred_class_name"] for i, e in enumerate(ids)}, npz


def cmd_select(args):
    from src_ecg_1d.utils.checkpoints import file_sha256
    from src_ecg_1d.utils.run_logging import save_run_config
    git = _git_and_clean(args.allow_dirty, args.fold, "run_halluc select")
    if args.n % len(CLASS_NAMES):
        sys.exit("N must be a multiple of 5 (equal per predicted class)")
    pred, npz = predictions(args.fold, args.checkpoint)
    rng = np.random.default_rng(args.seed)
    per, out, by = args.n // len(CLASS_NAMES), [], {}
    for c in CLASS_NAMES:
        pool = sorted(e for e, p in pred.items() if p == c)
        order = [pool[i] for i in rng.permutation(len(pool))]
        if len(order) < per:
            sys.exit(f"only {len(order)} records predicted {c}")
        by[c] = {"ids": order[:per], "pool": len(pool)}
        out += order[:per]
    d = os.path.join("results_term", args.name)
    os.makedirs(d, exist_ok=True)
    json.dump({"fold": args.fold, "seed": args.seed, "n": args.n, "rule": SELECT_RULE, "ecg_ids": out,
               "by_predicted_class": by, "predictions_from": npz, "predictions_sha256": file_sha256(npz)},
              open(os.path.join(d, "records.json"), "w"), indent=1)
    save_run_config(os.path.join(d, "select_run"), vars(args), {"git_at_start": git})
    print(json.dumps(by))


# ---------------------------------------------------------------- reference context
def reference_tables(ids):
    s = pd.read_csv(os.path.join(PLUS, "12sl_features.csv")).set_index("ecg_id")
    u = pd.read_csv(os.path.join(PLUS, "unig_features.csv")).set_index("ecg_id")
    return s.loc[s.index.intersection(ids)], u.loc[u.index.intersection(ids)]


def _f(v):
    return None if v is None or v != v else float(v)


def ref_context(eid, s, u, sex):
    """PTB-XL+ reference: Uni-G ST at J+60 (interpolated J..J+80), Uni-G T+/T- (T polarity) and Q
    waves, 12SL QRS duration and R/S amplitudes (voltage criteria)."""
    from src_ecg_1d.evaluation.hallucination import CORNELL_MV, Q_DUR_MS, Q_REL_AMP, SOKOLOW_MV, t_category
    if eid not in s.index or eid not in u.index:
        return {"available": False, "leads": {}}
    a, b = s.loc[eid], u.loc[eid]
    leads, rs = {}, {}
    for L in LEAD_NAMES:
        stj, st80 = _f(b.get(f"ST_Amp_{L}")), _f(b.get(f"ST_Amp80ms_{L}"))
        r_u = _f(b.get(f"R_Amp_{L}"))
        q_amp, q_dur = _f(b.get(f"Q_Amp_{L}")), _f(b.get(f"Q_Dur_{L}"))
        q_path = None
        if q_dur is not None or q_amp is not None:
            q_path = bool((q_dur or 0) >= Q_DUR_MS or (q_amp is not None and r_u and abs(q_amp) >= Q_REL_AMP * r_u
                                                       and abs(q_amp) > 0))
        leads[L] = {"st_j60": None if stj is None or st80 is None else stj + 0.75 * (st80 - stj),
                    "t_cat": t_category(_f(b.get(f"T+_Amp_{L}")), _f(b.get(f"T-_Amp_{L}"))),
                    "q_path": q_path, "q_dur": q_dur, "q_amp": q_amp}
        rs[L] = (_f(a.get(f"Max_R_Amp_{L}")), _f(a.get(f"Max_S_Amp_{L}")))
    mv = lambda x: None if x is None else x / 1000.0
    sok = cor = None
    if None not in (rs["V1"][1], rs["V5"][0], rs["V6"][0]):
        sok = mv(rs["V1"][1]) + max(mv(rs["V5"][0]), mv(rs["V6"][0]))
    if None not in (rs["aVL"][0], rs["V3"][1]):
        cor = mv(rs["aVL"][0]) + mv(rs["V3"][1])
    thr = CORNELL_MV.get(sex) if sex else None
    return {"available": True, "qrs_ms": _f(a.get("QRS_Dur_Global")), "sokolow_mv": sok, "cornell_mv": cor,
            "sokolow_met": None if sok is None else sok >= SOKOLOW_MV,
            "cornell_met": None if cor is None or thr is None else cor >= thr, "leads": leads}


def ours_context(f):
    if f is None:
        return {"leads": {}}
    return {"qrs_ms": f.qrs_duration_ms, "sokolow_met": f.sokolow_lyon_met, "cornell_met": f.cornell_met,
            "leads": {lf.lead: {"st_j60": lf.st_j60_mv, "t_cat": lf.t_polarity, "q_path": None} for lf in f.leads}}


# ---------------------------------------------------------------- run
def cmd_run(args):
    from src_ecg_1d.data.loaders import PTBXLECGLoader
    from src_ecg_1d.generation.generator import ExplanationGenerator, GenerationResult
    from src_ecg_1d.generation.llm_client import LocalHFClient
    from src_ecg_1d.generation.parser import parse_llm_response
    from src_ecg_1d.models.ecg_model import ECGClassifier1D
    from src_ecg_1d.rag_pipeline import analyse_record, thresholds_dict
    from src_ecg_1d.retrieval.retriever import Retriever
    from src_ecg_1d.training.calibration import calibration_path_for, load_calibration_for_checkpoint
    from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint
    from src_ecg_1d.utils.run_logging import save_run_config
    from src_ecg_1d.verification.report import CheckStatus
    from src_ecg_1d.verification.verifier import Verifier

    git = _git_and_clean(args.allow_dirty, args.fold, "run_halluc run")
    out = os.path.join("results_term", args.name)
    if args.ecg_ids:
        if args.fold == 10:
            sys.exit("fold 10 uses the committed records.json only")
        ids = args.ecg_ids
    else:
        rj = json.load(open(os.path.join(out, "records.json")))
        if rj["fold"] != args.fold:
            sys.exit(f"records.json is fold {rj['fold']}, not {args.fold}")
        ids = rj["ecg_ids"]
    if args.limit:
        ids = ids[:args.limit]
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
    model.to(device).eval()
    cal = load_calibration_for_checkpoint(args.checkpoint)
    thr = thresholds_dict(cal)
    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    by_id = {int(r["ecg_id"]): r for r in loader.get_records() if r["strat_fold"] == args.fold}
    missing = [i for i in ids if i not in by_id]
    if missing:
        sys.exit(f"not fold-{args.fold} records: {missing}")
    retriever = Retriever(INDEX_DIR)
    retriever_embedder = retriever.embedder
    llm = LocalHFClient()
    gen = ExplanationGenerator(llm)
    verifier = Verifier(embedder=retriever_embedder)
    os.makedirs(os.path.join(out, "contexts"), exist_ok=True)
    for c in args.conditions + (["C", "C2"] if "B" in args.conditions else []):
        os.makedirs(os.path.join(out, c), exist_ok=True)
    save_run_config(out, vars(args), {
        "git_at_start": git, "llm": llm.settings(), "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "bitsandbytes": getattr(__import__("bitsandbytes"), "__version__", None) if LOCAL_LLM_QUANT == "4bit" else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "calibration_sha256": file_sha256(calibration_path_for(args.checkpoint)),
        "case_index_dir": retriever.case_dir, "textbook": "excluded from every condition"})
    s12, ug = reference_tables(ids)
    an_dir = os.path.join(CACHE, "analysis")
    os.makedirs(an_dir, exist_ok=True)
    t_start = time.perf_counter()
    for k, eid in enumerate(ids):
        rec = by_id[eid]
        ap = os.path.join(an_dir, f"{eid}.pkl")
        if os.path.exists(ap):
            a = pickle.load(open(ap, "rb"))
        else:
            a = analyse_record(model, cal, loader, rec, device)
            pickle.dump(a, open(ap + ".tmp", "wb"))
            os.replace(ap + ".tmp", ap)
        ev = a.evidence
        rr_full = retriever.retrieve(a.query, case_query_text=a.case_query)
        rr = dataclasses.replace(rr_full, textbook_results=[])
        rr_nocase = dataclasses.replace(rr, case_results=[])
        probs = {c: float(ev.probs[c]) if isinstance(ev.probs, dict) else float(ev.probs[i])
                 for i, c in enumerate(CLASS_NAMES)}
        ctx = {"ecg_id": eid, "true_labels": a.true_labels, "sex": rec.get("sex"), "age": rec.get("age"),
               "probs": probs, "positive": [c for c in CLASS_NAMES if probs[c] >= thr[c]], "pred": ev.pred_class,
               "contrast": ev.contrast_class, "flags": list(ev.flags), "total_net_share": ev.total_net_share,
               "cells": [{"lead": c.lead, "segment": c.segment, "share": c.signed_share} for c in ev.cells],
               "ref": ref_context(eid, s12, ug, rec.get("sex")), "ours": ours_context(a.features),
               "cases": [{"id": r.entry.record_id, "sim": r.similarity_score, "labels": r.entry.true_labels}
                         for r in rr.case_results]}
        for cond in args.conditions:
            path = os.path.join(out, cond, f"{eid}.json")
            if os.path.exists(path):
                continue
            if cond == "A":
                system, user, reg = A_SYSTEM, a_prompt(ev, thr), {}
            else:
                sp = gen.build_prompt(ev, rr_nocase if cond == "E" else rr, thr, a.features, use_features=(cond != "D"))
                system, user, reg = sp.system_prompt, sp.user_prompt, sp.tag_registry
            r = llm.generate(system, user)
            rec_out = {"ecg_id": eid, "condition": cond, "text": r.text, "seconds": r.seconds, "cached": r.cached,
                       "stop_reason": r.stop_reason, "usage": r.usage, "request_hash": r.request_hash,
                       "valid_tags": sorted(reg), "system_prompt": system, "user_prompt": user}
            if cond == "B":
                g = GenerationResult(sp, r.text, parse_llm_response(r.text, reg), r)
                rep = verifier.verify(g, ev)
                vc = [{"text": v.claim.claim_text, "position": list(v.claim.position), "kind": v.claim.kind,
                       "overall": v.overall_status.value} for v in rep.claim_verifications]
                content = ("semantic_consistency", "attribution_crosscheck")
                for v, x in zip(rep.claim_verifications, vc):
                    x["checks"] = {cr.check_name: cr.status.value for cr in v.check_results}
                    x["content_fail"] = any(cr.status == CheckStatus.FAIL for cr in v.check_results
                                            if cr.check_name in content)

                def filtered(drop):
                    kept = r.text
                    for v, x in sorted(zip(rep.claim_verifications, vc), key=lambda p: -p[0].claim.position[0]):
                        if drop(v, x):
                            a0, b0 = v.claim.position
                            kept = kept[:a0] + kept[b0:]
                    return kept
                # C: every claim the verifier FAILS is removed; C2 (secondary): only claims failing a
                # CONTENT check (semantic consistency, attribution cross-check), tag checks ignored
                for name, drop, src in (("C", lambda v, x: v.overall_status == CheckStatus.FAIL,
                                         "B filtered by the verifier (all 4 checks)"),
                                        ("C2", lambda v, x: x["content_fail"],
                                         "B filtered by the verifier's content checks only (3, 4)")):
                    rm = [x for v, x in zip(rep.claim_verifications, vc) if drop(v, x)]
                    json.dump({**rec_out, "condition": name, "text": filtered(drop), "source": src, "removed": rm,
                               "n_verifier_claims": len(vc)},
                              open(os.path.join(out, name, f"{eid}.json"), "w"), indent=1)
                rec_out["verifier"] = vc
            json.dump(rec_out, open(path + ".tmp", "w"), indent=1)
            os.replace(path + ".tmp", path)
            print(f"[{k + 1}/{len(ids)}] {eid} {cond} {r.seconds:.1f}s {r.usage.get('output_tokens')} tok "
                  f"{r.stop_reason}{' (cached)' if r.cached else ''}  elapsed {time.perf_counter() - t_start:.0f}s",
                  flush=True)
        json.dump(ctx, open(os.path.join(out, "contexts", f"{eid}.json"), "w"), indent=1, default=float)
    print(f"DONE {len(ids)} records in {time.perf_counter() - t_start:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "run"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--name", default="halluc")
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "D"])
    ap.add_argument("--ecg-ids", type=int, nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    {"select": cmd_select, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
