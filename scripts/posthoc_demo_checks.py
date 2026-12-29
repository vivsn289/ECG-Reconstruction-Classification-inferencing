"""EXPLORATORY post-hoc checks on saved outputs (no model run; nothing frozen is read for tuning or changed).

  python -m scripts.posthoc_demo_checks --fold 10 --seed 0

Prompted by the record-2727 walkthrough (results_term/demo/2727), after all fold-10 results were known.
1. Rank flips: records whose raw-logit order of predicted vs contrast class is the reverse of the calibrated order.
   Saved window logits + the frozen calibration, record_prediction() and choose_contrast().
2. Wrong-class-pair attribution statements in hallucination conditions B and E (E = B without retrieved cases).
   Statement = a sentence saying "X over Y" for two different classes; wrong = {X, Y} is not the record's
   {predicted, contrast}. Compared with the five case summaries in that record's own saved prompt:
     verbatim       the statement (from "Towards X over Y:" if it has that form, else the whole sentence), lower-cased
                    with punctuation removed, is a substring of a summary;
     near-verbatim  not verbatim, but its best-aligned stretch of a summary has difflib ratio >= 0.90.
   Chance control: the same matching against the summaries of the next record in the study (--seed is unused: nothing
   is random; it is kept for the project's script convention).
Writes results_term/posthoc_demo/{results.md, results.json, run_config.json}.
"""
import argparse
import difflib
import json
import os
import re
from collections import Counter

import numpy as np

from configs.config_1d import CLASS_NAMES, MODEL_CHECKPOINT
from src_ecg_1d.contrastive.evidence import choose_contrast
from src_ecg_1d.training.calibration import load_calibration_for_checkpoint, record_prediction
from src_ecg_1d.utils.checkpoints import file_sha256
from src_ecg_1d.utils.run_logging import require_clean_tree, save_run_config

OUT = os.path.join("results_term", "posthoc_demo")
HALLUC = os.path.join("results_term", "halluc")
NEAR = 0.90
NAMES = {"NORM": r"NORM|normal ECG", "MI": r"MI|myocardial infarction", "STTC": r"STTC|ST/T changes?",
         "CD": r"CD|conduction disturbances?", "HYP": r"HYP|hypertrophy"}
ANY = "(" + "|".join(NAMES.values()) + ")"
PAIR = re.compile(rf"\b{ANY}\b(?:\s*\([^)]*\))?\s+over\s+(?:the\s+)?{ANY}\b", re.I)
CASE_WORDS = re.compile(r"training record|similar case|retrieved case|\[C\d|\bC\d\b|attribution summary", re.I)


def canon(s):
    return next(k for k, v in NAMES.items() if re.fullmatch(v, s, re.I))


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9/ ]", " ", s.lower()).split())


def rank_flips(npz, checkpoint):
    z = np.load(npz, allow_pickle=True)
    cal = load_calibration_for_checkpoint(checkpoint)
    wl, wri = z["window_logits"], z["window_record_index"]
    rows = []
    for i, e in enumerate(z["ecg_ids"].astype(int)):
        w = wl[wri == i]
        rp = record_prediction(w, cal)
        p, (c, src) = rp["pred_class"], choose_contrast(rp["probs"], rp["pred_class"], rp["runner_up_class"])
        raw = w.mean(axis=0)
        rows.append({"ecg_id": int(e), "pred": CLASS_NAMES[p], "contrast": CLASS_NAMES[c], "source": src,
                     "flip": bool(raw[p] < raw[c])})
    return rows


def statements(text):
    for line in text.split("\n"):
        for s in re.split(r"(?<=[.!?])\s+", line):
            m = PAIR.search(s)
            if m and canon(m[1]) != canon(m[2]):
                t = re.search(r"\btowards?\s+$", s[:m.start()], re.I)
                body = s[t.start():] if t and s[m.end():m.end() + 1] == ":" else s
                yield {"line": line, "statement": body.strip(), "pair": [canon(m[1]), canon(m[2])]}


def match(st, summaries):
    a, best = norm(st), 0.0
    for b in map(norm, summaries):
        if a in b:
            return "verbatim", 1.0
        for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()[:-1]:
            lo = max(0, blk.b - blk.a)
            best = max(best, difflib.SequenceMatcher(None, a, b[lo:lo + len(a)], autojunk=False).ratio())
    return ("near-verbatim" if best >= NEAR else "no match"), best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True, choices=[10])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    git = require_clean_tree(False, "posthoc_demo_checks")
    run = os.path.basename(os.path.dirname(MODEL_CHECKPOINT))
    npz = os.path.join("results_term", "eval", f"{run}_fold{args.fold}.npz")
    rows = rank_flips(npz, MODEL_CHECKPOINT)
    by_id = {r["ecg_id"]: r for r in rows}

    load = lambda d, e: json.load(open(os.path.join(HALLUC, d, f"{e}.json")))
    ids = json.load(open(os.path.join(HALLUC, "records.json")))["ecg_ids"]
    ctx = {e: load("contexts", e) for e in ids}
    for e in ids:           # the pair recomputed here must be the pair the study used
        assert (by_id[e]["pred"], by_id[e]["contrast"]) == (ctx[e]["pred"], ctx[e]["contrast"]), e
    reports = {c: {e: load(c, e) for e in ids} for c in "BE"}
    summ = {e: re.findall(r'attribution summary: "(.*?)"\n', reports["B"][e]["user_prompt"] + "\n") for e in ids}
    assert all(len(s) == 5 for s in summ.values())
    assert not any("attribution summary:" in reports["E"][e]["user_prompt"] for e in ids)
    res = {}
    for c in "BE":
        total, wrong = 0, []
        for k, e in enumerate(ids):
            for st in statements(reports[c][e]["text"]):
                total += 1
                if set(st["pair"]) == {ctx[e]["pred"], ctx[e]["contrast"]}:
                    continue
                kind, ratio = match(st["statement"], summ[e])
                ctrl, _ = match(st["statement"], summ[ids[(k + 1) % len(ids)]])
                wrong.append({"ecg_id": e, "record_pair": [ctx[e]["pred"], ctx[e]["contrast"]], **st, "match": kind,
                              "ratio": ratio, "control_match": ctrl, "says_case": bool(CASE_WORDS.search(st["line"]))})
        res[c] = {"statements": total, "wrong": wrong}

    n, nf = len(rows), sum(r["flip"] for r in rows)
    pct = lambda a, b: f"{a}/{b} ({100 * a / b:.1f}%)" if b else "0/0"
    grp = lambda key, v: [r["flip"] for r in rows if r[key] == v]
    B = res["B"]["wrong"]
    cnt, ctl = Counter(w["match"] for w in B), Counter(w["control_match"] for w in B)
    lines = {c: len({(w["ecg_id"], w["line"]) for w in res[c]["wrong"]}) for c in "BE"}
    recs = {c: len({w["ecg_id"] for w in res[c]["wrong"]}) for c in "BE"}
    copied = [w for w in B if w["match"] != "no match"]
    L = ["# Post-hoc checks after the record-2727 walkthrough (EXPLORATORY)", "",
         "Not pre-registered: thought of after the fold-10 results were known. Computed from saved outputs only; no model was "
         "run and nothing frozen changed. Do not use these numbers to choose or tune anything.", "",
         f"## 1. Raw-logit order against calibrated order (fold {args.fold}, `{run}`)", "",
         f"**{pct(nf, n)}** records have the predicted class BELOW the contrast class in raw logits, the reverse of the "
         "calibrated order. ΔIG decomposes raw logits (relative to a flat baseline), while the prompt says the predicted class "
         "scored higher; in these records that is true only after calibration.", "",
         "| group | reversed |", "|---|---|",
         *[f"| contrast = {s.replace('_', '-')} | {pct(sum(grp('source', s)), len(grp('source', s)))} |" for s in ("runner_up", "confusable")],
         *[f"| predicted {c} | {pct(sum(grp('pred', c)), len(grp('pred', c)))} |" for c in CLASS_NAMES],
         f"| the {len(ids)} hallucination-study records | {pct(sum(by_id[e]['flip'] for e in ids), len(ids))} |", "",
         "## 2. Wrong-class-pair attribution statements (hallucination study, 60 records)", "",
         "| | B (with retrieved cases) | E (no retrieved cases) |", "|---|---|---|",
         f"| \"X over Y\" statements | {res['B']['statements']} | {res['E']['statements']} |",
         f"| **wrong class pair** | **{len(B)}** | **{len(res['E']['wrong'])}** |",
         f"| lines containing one | {lines['B']} | {lines['E']} |", f"| records affected | {recs['B']}/60 | {recs['E']}/60 |", "",
         f"Of B's {len(B)} wrong-pair statements, compared with that record's five retrieved case summaries:", "",
         "| match | own cases | control: another record's cases |", "|---|---|---|",
         *[f"| {k} | {pct(cnt[k], len(B))} | {pct(ctl[k], len(B))} |" for k in ("verbatim", "near-verbatim", "no match")], "",
         f"{sum(w['says_case'] for w in copied)} of the {len(copied)} copied statements sit on a line that itself mentions a training record or case, "
         "so the report presents them as belonging to a retrieved case rather than to this record.", "",
         f"Statement, wrong pair, verbatim and near-verbatim (ratio >= {NEAR}) are defined in `scripts/posthoc_demo_checks.py`.", "",
         "Statements with no match:", "", *([f"- **{w['ecg_id']}** ({' vs '.join(w['record_pair'])}; best ratio {w['ratio']:.2f}): {w['statement']}"
                                             for w in B if w["match"] == "no match"] or ["- (none)"])]
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    json.dump({"exploratory": True, "rank_flips": {"n": n, "flipped": nf, "ecg_ids": [r["ecg_id"] for r in rows if r["flip"]]},
               "wrong_pair": res}, open(os.path.join(OUT, "results.json"), "w"), indent=1, ensure_ascii=False)
    save_run_config(OUT, vars(args), {"git_at_start": git, "exploratory": True, "script_sha256": file_sha256(__file__),
                                      "logits_from": npz, "logits_sha256": file_sha256(npz)})
    print("\n".join(L))


if __name__ == "__main__":
    main()
