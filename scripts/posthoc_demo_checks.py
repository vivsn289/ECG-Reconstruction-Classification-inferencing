"""EXPLORATORY post-hoc checks on saved outputs (no model run; nothing frozen is read for tuning or changed).

  python -m scripts.posthoc_demo_checks --fold 10 --seed 0

Prompted by the record-2727 walkthrough (results_term/demo/2727), after all fold-10 results were known.
1. Rank flips: records whose raw-logit order of predicted vs contrast class is the reverse of the calibrated order.
   Saved window logits + the frozen calibration, record_prediction() and choose_contrast().
2. Wrong-class-pair attribution statements in hallucination conditions B, D (B without measured features)
   and E (B without retrieved cases).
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
    reports = {c: {e: load(c, e) for e in ids} for c in "BDE"}
    summ, summ_d = ({e: re.findall(r'attribution summary: "(.*?)"\n', reports[c][e]["user_prompt"] + "\n") for e in ids}
                    for c in "BD")
    assert summ == summ_d            # B and D were given the same cases
    assert all(len(s) == 5 for s in summ.values())
    assert not any("attribution summary:" in reports["E"][e]["user_prompt"] for e in ids)
    res = {}
    for c in "BDE":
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
    W = {c: res[c]["wrong"] for c in "BDE"}
    cnt = {c: Counter(w["match"] for w in W[c]) for c in "BD"}
    ctl = {c: Counter(w["control_match"] for w in W[c]) for c in "BD"}
    lines = {c: len({(w["ecg_id"], w["line"]) for w in res[c]["wrong"]}) for c in "BDE"}
    recs = {c: len({w["ecg_id"] for w in res[c]["wrong"]}) for c in "BDE"}
    copied = {c: [w for w in W[c] if w["match"] != "no match"] for c in "BD"}
    cols = lambda f: " | ".join(str(f(c)) for c in "BDE")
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
         "| | B (grounded) | D (B without features) | E (B without retrieved cases) |", "|---|---|---|---|",
         f"| \"X over Y\" statements | {cols(lambda c: res[c]['statements'])} |",
         f"| **wrong class pair** | {cols(lambda c: f'**{len(W[c])}**')} |",
         f"| lines containing one | {cols(lambda c: lines[c])} |",
         f"| records affected | {cols(lambda c: f'{recs[c]}/{len(ids)}')} |", "",
         "Wrong-pair statements compared with that record's five retrieved case summaries:", "",
         "| match | B, own cases | B, control: another record's cases | D, own cases | D, control |", "|---|---|---|---|---|",
         *[f"| {k} | " + " | ".join(pct(t[c][k], len(W[c])) for c in "BD" for t in (cnt, ctl)) + " |"
           for k in ("verbatim", "near-verbatim", "no match")],
         "| **copied (verbatim or near)** | " + " | ".join(
             pct(len(W[c]) - t[c]["no match"], len(W[c])) for c in "BD" for t in (cnt, ctl)) + " |", "",
         "Copied statements on a line that itself mentions a training record or case: " + "; ".join(
             f"{c} {sum(w['says_case'] for w in copied[c])}/{len(copied[c])}" for c in "BD") + ".", "",
         f"Statement, wrong pair, verbatim and near-verbatim (ratio >= {NEAR}) are defined in `scripts/posthoc_demo_checks.py`.", "",
         "Statements with no match:", "",
         *[f"- {c} **{w['ecg_id']}** ({' vs '.join(w['record_pair'])}; best ratio {w['ratio']:.2f}): {w['statement']}"
           for c in "BD" for w in W[c] if w["match"] == "no match"]]
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    json.dump({"exploratory": True, "rank_flips": {"n": n, "flipped": nf, "ecg_ids": [r["ecg_id"] for r in rows if r["flip"]]},
               "wrong_pair": res}, open(os.path.join(OUT, "results.json"), "w"), indent=1, ensure_ascii=False)
    save_run_config(OUT, vars(args), {"git_at_start": git, "exploratory": True, "script_sha256": file_sha256(__file__),
                                      "logits_from": npz, "logits_sha256": file_sha256(npz)})
    print("\n".join(L))


if __name__ == "__main__":
    main()
