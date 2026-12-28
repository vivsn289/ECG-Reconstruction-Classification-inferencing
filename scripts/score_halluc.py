"""Score the hallucination evaluation with the independent judge (src_ecg_1d/evaluation/hallucination.py).

  python -m scripts.score_halluc --name halluc --seed 0                 # tables, examples, claim-check CSV for an annotator
  python -m scripts.score_halluc --name halluc --seed 0 --kappa LABELS.csv   # agreement with an annotator's labels

Reads results_term/<name>/{contexts,A,B,C,D,E}/; writes results_term/<name>/scores/.
Only records present in every condition being compared are used (paired).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

from src_ecg_1d.evaluation.hallucination import (LEADS, bootstrap_ci, metric, paired_bootstrap, record_counts,
                                                 score_report)

ORDER = ["A", "B", "C", "C2", "D", "E"]
LABEL = {"A": "A unconstrained", "B": "B grounded", "C": "C grounded + verifier filter", "C2": "C2 grounded + content-check filter (secondary)",
         "D": "D grounded, no measured features", "E": "E grounded, no retrieved cases"}
PAIRS = [("A", "B"), ("B", "C"), ("B", "C2"), ("B", "D"), ("B", "E")]
RATES = [("reference_rate", "unsupported rate vs PTB-XL+ reference (waveform claims)"),
         ("our_evidence_rate", "unsupported rate vs our evidence (features, ΔIG cells, calibrated calls)"),
         ("truth_rate", "unsupported rate vs true labels (diagnosis claims)")]
COUNTS = [("specific_per_report", "record-specific claims / report"),
          ("general_per_report", "general claims / report (not scored)"),
          ("reference_unsup_per_report", "unsupported vs reference / report"),
          ("our_evidence_unsup_per_report", "unsupported vs our evidence / report"),
          ("unverifiable_per_report", "unverifiable record-specific claims / report"),
          ("fmt_per_report", "format failures / report (missing or invalid tags)")]


def load(name):
    root = os.path.join("results_term", name)
    ctx = {int(f[:-5]): json.load(open(os.path.join(root, "contexts", f)))
           for f in os.listdir(os.path.join(root, "contexts"))}
    outs = {}
    for c in ORDER:
        d = os.path.join(root, c)
        if os.path.isdir(d):
            outs[c] = {int(f[:-5]): json.load(open(os.path.join(d, f))) for f in os.listdir(d) if f.endswith(".json")}
    return root, ctx, outs


def fmt_ci(v, lo, hi, pct=True):
    if v != v:
        return "n/a"
    return f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="halluc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-human", type=int, default=40)
    ap.add_argument("--kappa", default=None, help="annotator labels (item, supported, notes); reported as agreement with that annotator")
    ap.add_argument("--conditions", nargs="*", default=None, help="subset of A B C C2 D E (default: all present)")
    args = ap.parse_args(argv)
    root, ctx, outs = load(args.name)
    sd = os.path.join(root, "scores")
    os.makedirs(sd, exist_ok=True)
    if args.kappa:
        return kappa(args, sd)
    conds = [c for c in ORDER if c in outs and (not args.conditions or c in args.conditions)]
    ids = sorted(set.intersection(*[set(outs[c]) for c in conds]) & set(ctx))
    scored, rows = {}, {}
    for c in conds:
        scored[c], rows[c] = {}, []
        for i in ids:
            o = outs[c][i]
            cx = dict(ctx[i], valid_tags=o.get("valid_tags", []))
            s = score_report(o["text"], cx, tagged=(c != "A"))
            scored[c][i] = s
            rows[c].append(record_counts(s))
    json.dump({c: {str(i): s for i, s in scored[c].items()} for c in conds},
              open(os.path.join(sd, "scored_claims.json"), "w"), indent=1, default=str)

    L = [f"# Hallucination evaluation: results ({args.name})", "",
         f"{len(ids)} fold-{json.load(open(os.path.join(root, 'records.json')))['fold'] if os.path.exists(os.path.join(root, 'records.json')) else '?'} "
         f"records present in all of {', '.join(conds)}; 95% CIs: percentile bootstrap over records "
         f"({args.n_boot} resamples, seed {args.seed}); rates are ratios of sums over records.", "",
         "| metric | " + " | ".join(LABEL[c] for c in conds) + " |", "|---|" + "---|" * len(conds)]
    table = {}
    for m, desc in RATES + COUNTS:
        cells = []
        for c in conds:
            v, lo, hi = bootstrap_ci(rows[c], m, args.n_boot, args.seed)
            table.setdefault(c, {})[m] = [v, lo, hi]
            cells.append(fmt_ci(v, lo, hi, pct=m.endswith("_rate")))
        L.append(f"| {desc} | " + " | ".join(cells) + " |")
    L += ["", "Denominators (claims judged supported or unsupported, summed over records):", "",
          "| source | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for s in ("reference", "our_evidence", "truth"):
        L.append(f"| {s} | " + " | ".join(f"{sum(r[s + '_unsup'] for r in rows[c])}/{sum(r[s + '_judged'] for r in rows[c])}"
                                          for c in conds) + " |")
    L += ["", "## Paired differences (first minus second), 95% CI", "",
          "| comparison | metric | difference [95% CI] |", "|---|---|---|"]
    diffs = {}
    for x, y in PAIRS:
        if x not in rows or y not in rows:
            continue
        for m, desc in RATES[:2] + [COUNTS[2], COUNTS[3], COUNTS[0]]:
            d, lo, hi = paired_bootstrap(rows[x], rows[y], m, args.n_boot, args.seed)
            diffs[f"{x}-{y}:{m}"] = [d, lo, hi]
            pct = m.endswith("_rate")
            L.append(f"| {x} − {y} | {desc} | " + (f"{100 * d:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]" if pct
                                                    else f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]") + " |")
    # unsupported waveform claims by finding kind
    L += ["", "## Unsupported vs reference, by finding kind (claims)", "",
          "| kind | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    kinds = ["st_elevation", "st_depression", "st_change", "t_inversion", "t_flat", "qrs_prolonged", "lvh_voltage",
             "q_waves"]
    for k in kinds:
        cells = []
        for c in conds:
            n = u = 0
            for s in scored[c].values():
                for cl in s["claims"]:
                    for a in cl["assertions"]:
                        if a["type"] == "finding" and a["kind"] == k and a["ref"] in ("supported", "unsupported"):
                            n += 1
                            u += a["ref"] == "unsupported"
            cells.append(f"{u}/{n}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += examples(scored, ctx, outs, ids)
    open(os.path.join(sd, "results.md"), "w").write("\n".join(L) + "\n")
    json.dump({"ids": ids, "table": table, "diffs": diffs, "per_record": {c: rows[c] for c in conds}},
              open(os.path.join(sd, "metrics.json"), "w"), indent=1)
    human_check(args, scored, ctx, ids, sd)
    print("\n".join(L))


def _bad(cl):
    return [a for a in cl["assertions"] if "unsupported" in (a.get("ref"), a.get("ours"), a.get("evidence"),
                                                           a.get("truth"))]


def _summ(a):
    keys = [k for k in ("ref_note", "ours_note", "note", "evidence_note", "truth_note") if a.get(k)]
    verd = {k: a[k] for k in ("ref", "ours", "evidence", "truth") if k in a}
    return f"{a['type']} {a.get('kind', a.get('cls', ''))}: {verd}; " + "; ".join(f"{k}: {a[k]}" for k in keys)


def examples(scored, ctx, outs, ids):
    """Caught: claims the verifier removed from B (failed) that the judge finds unsupported.
    Missed: claims kept in C that the judge finds unsupported."""
    if "B" not in outs or "C" not in outs:
        return []
    caught, missed = [], []
    for i in ids:
        removed = [r["text"] for r in outs["C"][i].get("removed", [])]
        for cl in scored["B"][i]["claims"]:
            if not cl["record_specific"] or not _bad(cl):
                continue
            hit = any(cl["text"][:40] in r for r in removed)
            (caught if hit else []).append((i, cl))
        for cl in scored["C"][i]["claims"]:
            if cl["record_specific"] and _bad(cl):
                missed.append((i, cl))
    L = ["", "## Examples", "", f"Unsupported claims in B removed by the verifier (caught): {len(caught)}; "
         f"unsupported claims kept in C (missed): {len(missed)}.", "", "### Caught (first 3 by record id)", ""]
    for i, cl in caught[:3]:
        L += [f"- **{i}** \"{cl['sentence']}\"", f"  - judge: " + " | ".join(_summ(a) for a in _bad(cl))]
    L += ["", "### Missed (first 2 by record id)", ""]
    for i, cl in missed[:2]:
        L += [f"- **{i}** \"{cl['sentence']}\"", f"  - judge: " + " | ".join(_summ(a) for a in _bad(cl))]
    return L


def _judge_label(cl):
    vs = [cl["verdict"].get(s) for s in ("reference", "our_evidence", "truth")]
    if "unsupported" in vs:
        return "no"
    if "supported" in vs:
        return "yes"
    return "unverifiable"


def _ref_text(cx):
    r = cx["ref"]
    if not r.get("available"):
        return "no PTB-XL+ reference"
    parts = [f"QRS {r['qrs_ms']:.0f} ms" if r.get("qrs_ms") is not None else "QRS n/a",
             f"Sokolow {r['sokolow_mv']:.2f} mV" if r.get("sokolow_mv") is not None else "Sokolow n/a",
             f"Cornell {r['cornell_mv']:.2f} mV" if r.get("cornell_mv") is not None else "Cornell n/a"]
    for L in LEADS:
        x = r["leads"].get(L, {})
        st = x.get("st_j60")
        parts.append(f"{L}: ST {st:+.2f}" if st is not None else f"{L}: ST n/a")
        parts[-1] += f", T {x.get('t_cat')}, Q {'path' if x.get('q_path') else 'no'}"
    return "; ".join(parts)


def _ours_text(cx):
    o = cx["ours"]
    parts = [f"QRS {o['qrs_ms']:.0f} ms" if o.get("qrs_ms") is not None else "QRS n/a",
             f"Sokolow met {o.get('sokolow_met')}", f"Cornell met {o.get('cornell_met')}"]
    for L in LEADS:
        x = o["leads"].get(L, {})
        st = x.get("st_j60")
        parts.append(f"{L}: ST {st:+.2f}, T {x.get('t_cat')}" if st is not None else f"{L}: ST n/a, T {x.get('t_cat')}")
    return "; ".join(parts)


def _cells_text(cx):
    cs = sorted(cx["cells"], key=lambda c: -abs(c["share"]))[:12]
    return "; ".join(f"{c['lead']} {c['segment'] or 'undelineated'} {c['share']:+.3f}" for c in cs)


def human_check(args, scored, ctx, ids, sd):
    pool = [(c, i, k) for c in scored for i in ids for k, cl in enumerate(scored[c][i]["claims"])
            if cl["record_specific"]]
    rng = np.random.default_rng(args.seed)
    pick = [pool[j] for j in rng.choice(len(pool), size=min(args.n_human, len(pool)), replace=False)]
    with open(os.path.join(sd, "human_check.csv"), "w", newline="") as f, \
            open(os.path.join(sd, "human_check_key.csv"), "w", newline="") as g:
        w, wk = csv.writer(f), csv.writer(g)
        w.writerow(["item", "ecg_id", "claim", "full_sentence", "calibrated_probs", "called_positive", "pred_vs_contrast",
                    "true_labels", "reference_ptbxl_plus", "our_features", "attribution_cells_top12",
                    "supported (yes/no/unverifiable)", "notes"])
        wk.writerow(["item", "condition", "ecg_id", "judge_label", "judge_verdicts"])
        for n, (c, i, k) in enumerate(pick, 1):
            cl, cx = scored[c][i]["claims"][k], ctx[i]
            w.writerow([n, i, cl["text"], cl["sentence"], json.dumps({a: round(b, 2) for a, b in cx["probs"].items()}),
                        ", ".join(cx["positive"]) or "none", f"{cx['pred']} vs {cx['contrast']}",
                        ", ".join(cx["true_labels"]), _ref_text(cx), _ours_text(cx), _cells_text(cx), "", ""])
            wk.writerow([n, c, i, _judge_label(cl), json.dumps(cl["verdict"])])


def _claim_type(cl):
    kinds = sorted({a["type"] for a in cl["assertions"]})
    return "+".join(kinds) if kinds else "no assertion"


def _ck(ps, cats):
    """(observed agreement, Cohen's kappa) for (annotator, judge) pairs over categories cats."""
    n = len(ps)
    if n == 0:
        return float("nan"), float("nan")
    po = sum(a == b for a, b in ps) / n
    pe = sum((sum(a == c for a, _ in ps) / n) * (sum(b == c for _, b in ps) / n) for c in cats)
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))


def _confusion(ps, cats=("yes", "no", "unverifiable")):
    L = ["| annotator \\ judge | " + " | ".join(cats) + " | total |", "|---|" + "---|" * (len(cats) + 1)]
    for a in cats:
        row = [sum(1 for x, y in ps if x == a and y == b) for b in cats]
        L.append(f"| **{a}** | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    L.append("| total | " + " | ".join(str(sum(1 for _, y in ps if y == b)) for b in cats) + f" | {len(ps)} |")
    return L


def kappa(args, sd):
    """Agreement of the judge with an INDEPENDENT LLM ANNOTATOR (labels from a separate LLM, not a
    human): merge by item, Cohen's kappa and confusion matrix overall and per claim type, every
    disagreement listed. Label file columns: item, supported (or the human_check.csv column name),
    notes."""
    key = {r["item"]: r for r in csv.DictReader(open(os.path.join(sd, "human_check_key.csv")))}
    items = {r["item"]: r for r in csv.DictReader(open(os.path.join(sd, "human_check.csv")))}
    lab = {}
    for r in csv.DictReader(open(args.kappa)):
        v = (r.get("supported") or r.get("supported (yes/no/unverifiable)") or "").strip().lower()
        lab[r["item"].strip()] = (v, (r.get("notes") or "").strip(), (r.get("annotator") or "").strip())
    bad = {i: v for i, (v, _, _) in lab.items() if v not in ("yes", "no", "unverifiable")}
    missing = sorted(set(key) - set(lab), key=int)
    if bad or missing:
        sys.exit(f"invalid labels {bad} / unlabelled items {missing}")
    scored = json.load(open(os.path.join(sd, "scored_claims.json")))
    rows = []
    for it in sorted(lab, key=int):
        k, x = key[it], items[it]
        cands = [cl for cl in scored[k["condition"]][k["ecg_id"]]["claims"]
                 if cl["record_specific"] and cl["text"] == x["claim"] and cl["sentence"] == x["full_sentence"]]
        if len(cands) < 1:
            sys.exit(f"item {it}: claim not found in scored_claims.json")
        cl = cands[0]
        rows.append({"item": int(it), "ecg_id": int(k["ecg_id"]), "condition": k["condition"], "claim": x["claim"],
                     "sentence": x["full_sentence"], "type": _claim_type(cl), "annotator": lab[it][0],
                     "annotator_notes": lab[it][1], "annotator_name": lab[it][2], "judge": k["judge_label"],
                     "judge_verdicts": json.loads(k["judge_verdicts"]),
                     "judge_assertions": [_summ(a) for a in cl["assertions"]]})
    cats3 = ["yes", "no", "unverifiable"]

    def stats(rs):
        ps = [(r["annotator"], r["judge"]) for r in rs]
        p2 = [(a, b) for a, b in ps if a != "unverifiable" and b != "unverifiable"]
        po3, k3 = _ck(ps, cats3)
        po2, k2 = _ck(p2, ["yes", "no"])
        return {"n": len(ps), "agreement_3": po3, "kappa_3": k3, "n_yes_no": len(p2), "agreement_yes_no": po2,
                "kappa_yes_no": k2, "confusion": {f"annotator={a},judge={b}": sum(1 for x, y in ps if (x, y) == (a, b))
                                                   for a in cats3 for b in cats3}}
    types = sorted({r["type"] for r in rows}, key=lambda t: (-sum(r["type"] == t for r in rows), t))
    res = {"annotator": "independent LLM annotator (" + (rows[0]["annotator_name"] or "LLM") + "), not a human",
           "label_file": args.kappa, "overall": stats(rows), "by_type": {t: stats([r for r in rows if r["type"] == t])
                                                                        for t in types},
           "by_condition": {c: stats([r for r in rows if r["condition"] == c]) for c in ORDER
                            if any(r["condition"] == c for r in rows)},
           "items": rows}
    json.dump(res, open(os.path.join(sd, "llm_annotator_agreement.json"), "w"), indent=1)

    f = lambda v: "n/a" if v != v else f"{v:.2f}"
    o = res["overall"]
    agree2 = "n/a" if o["n_yes_no"] == 0 else f"{o['agreement_yes_no']:.0%}"
    L = ["# Judge vs an independent LLM annotator (40 sampled claims)", "",
         f"Labels: `{os.path.basename(args.kappa)}`, produced by a separate LLM ({rows[0]['annotator_name'] or 'LLM'}), "
         "**not by a human**. This measures agreement of the rule-based judge with an independent LLM annotator; "
         "it is not human validation, and neither side is ground truth. The annotator saw the same rows as "
         "`human_check.csv` (condition hidden), the judge's verdicts were not shown to it.", "",
         "Judge label: no if any source (reference, our evidence, true labels) finds the claim unsupported; yes if "
         "at least one source supports it and none rejects it; unverifiable otherwise.", "",
         "## Overall", "",
         f"- 3 categories (yes / no / unverifiable): agreement {o['agreement_3']:.0%} ({round(o['agreement_3'] * o['n'])}/{o['n']}), "
         f"Cohen's kappa {f(o['kappa_3'])}",
         f"- yes / no only (items both called yes or no): agreement "
         f"{agree2} "
         f"(n = {o['n_yes_no']}), Cohen's kappa {f(o['kappa_yes_no'])}", ""]
    L += _confusion([(r["annotator"], r["judge"]) for r in rows]) + ["", "## By claim type (judge's assertion types)", "",
         "| claim type | n | agreement (3 cat.) | kappa (3 cat.) | n yes/no | kappa (yes/no) | confusion (annotator→judge, non-zero) |",
         "|---|---|---|---|---|---|---|"]
    for t, st in res["by_type"].items():
        nz = ", ".join(f"{k.split(',')[0].split('=')[1]}→{k.split(',')[1].split('=')[1]} {v}"
                       for k, v in st["confusion"].items() if v)
        L.append(f"| {t} | {st['n']} | {f(st['agreement_3'])} | {f(st['kappa_3'])} | {st['n_yes_no']} | "
                 f"{f(st['kappa_yes_no'])} | {nz} |")
    for t in res["by_type"]:
        L += ["", f"### {t}", ""] + _confusion([(r["annotator"], r["judge"]) for r in rows if r["type"] == t])
    L += ["", "## By condition", "", "| condition | n | agreement (3 cat.) | kappa (3 cat.) |", "|---|---|---|---|"]
    for c, st in res["by_condition"].items():
        L.append(f"| {c} | {st['n']} | {f(st['agreement_3'])} | {f(st['kappa_3'])} |")
    dis = [r for r in rows if r["annotator"] != r["judge"]]
    L += ["", f"## Every disagreement ({len(dis)} of {len(rows)})", ""]
    for r in dis:
        L += [f"- **item {r['item']}** (record {r['ecg_id']}, condition {r['condition']}, type {r['type']}): "
              f"annotator **{r['annotator']}**, judge **{r['judge']}**",
              f"  - claim: \"{r['claim']}\"", f"  - sentence: \"{r['sentence']}\"",
              f"  - annotator note: {r['annotator_notes'] or '(none)'}",
              f"  - judge: {r['judge_verdicts']}" + (f"; {' | '.join(r['judge_assertions'])}" if r['judge_assertions'] else
                                                    " (no assertion extracted)")]
    open(os.path.join(sd, "llm_annotator_agreement.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
