# scripts/exploratory_signed_evidence.py
#
# EXPLORATORY, POST-HOC analysis (not part of the pre-registered protocol in
# results_term/faithfulness/PROTOCOL.md, which is unchanged). Design and
# expectations: results_term/faithfulness/EXPLORATORY.md.
#
# Question: |ΔIG| per cell tracks amplitude and survives model randomization,
# but SIGNED ΔIG decorrelates immediately. Is there class-specific evidence in
# the sign when records are grouped by contrast pair (predicted, runner-up)?
#
# Net evidence share of segment type t in a record:
#     share_t = Σ_leads ΔIG(lead, t) / Σ_cells |ΔIG|
# (positive = the segment supports the predicted class over the contrast class).
#
#   compute  (fold 9 only): ΔIG = IG(pred) − IG(runner-up) and IG(pred) −
#            IG(confusable) for every fold-9 record with delineation ok/partial,
#            same settings as the faithfulness run (channel-mean baseline,
#            IG_STEPS, cells of faithfulness.cell_mask). Saves cell sums.
#   analyze --fold 9 : tables from the fold-9 cell sums.
#   analyze --fold 10: tables from the SAVED fold-10 faithfulness outputs
#            (results_term/faithfulness/fold10/raw.npz); no model is loaded.
#
#   python -m scripts.exploratory_signed_evidence compute --seed 0
#   python -m scripts.exploratory_signed_evidence analyze --fold 9 --seed 0
#   python -m scripts.exploratory_signed_evidence analyze --fold 10 --seed 0

import argparse
import json
import os
import sys
import time

import numpy as np

from configs.config_1d import CLASS_NAMES, DATA_ROOT, IG_STEPS, LEAD_NAMES, MODEL_CHECKPOINT, NUM_CLASSES, SAMPLING_RATE
from src_ecg_1d.evaluation import faithfulness as F
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

OUT = os.path.join("results_term", "faithfulness", "exploratory")
FOLD10_DIR = os.path.join("results_term", "faithfulness", "fold10")
LABEL = "EXPLORATORY, POST-HOC (not pre-registered; PROTOCOL.md unchanged)"
MIN_PAIR = {9: 30, 10: 15}
N_BOOT = 2000
TYPES = F.CELL_TYPES                                   # TP/baseline, P, PR, QRS, ST, T, unknown
QRS, ST = TYPES.index("QRS"), TYPES.index("ST")
PRECORDIAL = [LEAD_NAMES.index(l) for l in ("V1", "V2", "V3", "V4", "V5", "V6")]
COLS = TYPES + ["precordial QRS"]
WIDE_QRS_MS = 120.0

# Clinical priors, written BEFORE any fold-10 share was computed (EXPLORATORY.md §3).
# (pred, contrast, segment column) -> expected: net share > 0 AND above the class-balanced pooled mean.
PRIORS = [("CD", "NORM", "QRS"), ("NORM", "CD", "QRS"),
          ("NORM", "STTC", "ST"), ("NORM", "STTC", "T"), ("STTC", "NORM", "ST"), ("STTC", "NORM", "T"),
          ("MI", "NORM", "ST"), ("MI", "NORM", "QRS"), ("NORM", "MI", "ST"), ("NORM", "MI", "QRS"),
          ("HYP", "NORM", "precordial QRS"), ("NORM", "HYP", "precordial QRS"),
          ("CD", "MI", "QRS"), ("CD", "STTC", "QRS"), ("CD", "HYP", "QRS"),
          ("HYP", "STTC", "precordial QRS"), ("HYP", "CD", "precordial QRS"),
          ("MI", "STTC", "QRS")]


# ----------------------------------------------------------------------
# compute (fold 9 only)
# ----------------------------------------------------------------------

def compute(args):
    import torch
    from src_ecg_1d.data.loaders import PTBXLECGLoader
    from src_ecg_1d.explainability.integrated_gradients import integrated_gradients_batch
    from src_ecg_1d.models.ecg_model import ECGClassifier1D
    from src_ecg_1d.segments.delineation import record_delineation
    from src_ecg_1d.training.calibration import load_calibration_for_checkpoint
    from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint

    git = require_clean_tree(args.allow_dirty, "exploratory signed-evidence compute (fold 9)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
    model.to(device).eval()
    cal = load_calibration_for_checkpoint(args.checkpoint)
    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    recs = [r for r in loader.get_records() if r["strat_fold"] == 9]          # fold 9 ONLY
    dels = [record_delineation(r) for r in recs]
    keep = [i for i, d in enumerate(dels) if d.quality != "failed"]
    n_failed = len(dels) - len(keep)
    if args.limit:
        keep = keep[:args.limit]
    recs, dels = [recs[i] for i in keep], [dels[i] for i in keep]
    X = np.stack([loader.load_ecg(r["record_path"]) for r in recs])
    logits = F.forward_logits(model, torch.tensor(X, device=device)).cpu().numpy().astype(np.float64)
    probs = cal.probs(logits)
    order = np.argsort(-probs, 1, kind="mergesort")
    pred, ru = order[:, 0], order[:, 1]
    conf_map = {CLASS_NAMES.index(k): CLASS_NAMES.index(v) for k, v in F.CONFUSABLE.items()}
    conf = np.array([conf_map[int(c)] for c in pred])
    n = len(recs)
    out = {k: np.zeros((n, 12, F.N_TYPES), np.float32) for k in ("signed_dig", "abs_dig", "signed_conf", "abs_conf")}
    t0 = time.perf_counter()
    for c0 in range(0, n, args.chunk):
        idx = list(range(c0, min(n, c0 + args.chunk)))
        xs, bs, tg, key = [], [], [], []
        for i in idx:
            b = F.channel_mean(X[i])
            for name, c in (("pred", pred[i]), ("ru", ru[i])) + ((("conf", conf[i]),) if conf[i] != ru[i] else ()):
                xs.append(X[i]); bs.append(b); tg.append(int(c)); key.append((i, name))
        ig = integrated_gradients_batch(model, torch.tensor(np.stack(xs), device=device), tg,
                                        torch.tensor(np.stack(bs), device=device), IG_STEPS, args.ig_batch).cpu().numpy()
        maps = {}
        for (i, name), a in zip(key, ig):
            maps.setdefault(i, {})[name] = a
        for i in idx:
            m = maps[i]
            cm = F.cell_mask(dels[i].mask, dels[i].boundaries)
            dig = m["pred"] - m["ru"]
            dc = m["pred"] - m.get("conf", m["ru"])
            out["signed_dig"][i], out["abs_dig"][i] = F.cell_sums(dig, cm), F.cell_sums(np.abs(dig), cm)
            out["signed_conf"][i], out["abs_conf"][i] = F.cell_sums(dc, cm), F.cell_sums(np.abs(dc), cm)
        el = time.perf_counter() - t0
        print(f"  {idx[-1] + 1}/{n} records, {el:.0f} s, ETA {(n - idx[-1] - 1) * el / (idx[-1] + 1):.0f} s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "fold9_cells.npz"), ecg_ids=np.array([int(r["ecg_id"]) for r in recs]),
                        pred=pred, ru=ru, conf=conf, probs=probs, quality=np.array([d.quality for d in dels]), **out)
    meta = {"label": LABEL, "fold": 9, "n_records": n, "excluded_failed": n_failed,
            "seconds": time.perf_counter() - t0, "ig_steps": IG_STEPS, "checkpoint": args.checkpoint,
            "checkpoint_sha256": file_sha256(args.checkpoint), "git": git, "args": vars(args),
            "command": " ".join(sys.argv), "config_1d": config_snapshot()}
    json.dump(meta, open(os.path.join(OUT, "fold9_compute.json"), "w"), indent=2)
    print(f"saved {n} fold-9 records -> {OUT}/fold9_cells.npz")


# ----------------------------------------------------------------------
# load cell sums
# ----------------------------------------------------------------------

def load_fold(fold):
    if fold == 9:
        z = np.load(os.path.join(OUT, "fold9_cells.npz"))
        return {"ecg_ids": z["ecg_ids"], "pred": z["pred"], "ru": z["ru"], "conf": z["conf"],
                "p_ru": z["probs"][np.arange(len(z["pred"])), z["ru"]], "quality": z["quality"],
                "signed_dig": z["signed_dig"], "abs_dig": z["abs_dig"],
                "signed_conf": z["signed_conf"], "abs_conf": z["abs_conf"]}
    # fold 10: saved outputs of the single faithfulness run; no model involved
    meta = json.load(open(os.path.join(FOLD10_DIR, "records.json")))
    z = np.load(os.path.join(FOLD10_DIR, "raw.npz"))
    recs = meta["records"]
    assert [r["ecg_id"] for r in recs] == z["ecg_ids"].tolist()
    ci = CLASS_NAMES.index
    pred = np.array([ci(r["pred"]) for r in recs]); ru = np.array([ci(r["runner_up"]) for r in recs])
    return {"ecg_ids": z["ecg_ids"], "pred": pred, "ru": ru, "conf": np.array([ci(r["confusable"]) for r in recs]),
            "p_ru": np.array([r["probs"][ci(r["runner_up"])] for r in recs]),
            "quality": np.array([r["quality"] for r in recs]),
            "signed_dig": z["cells_signed/dig"], "abs_dig": z["cells_abs/dig"],
            "signed_conf": z["cells_signed/dig_conf"], "abs_conf": z["cells_abs/dig_conf"]}


# ----------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------

def net_shares(signed, absval):
    """(n, 12, 7) -> per-type shares (n, 8: 7 types + precordial QRS) and per-lead-per-type shares (n, 12, 7)."""
    tot = absval.astype(np.float64).sum((1, 2))
    tot = np.where(tot > 0, tot, np.nan)
    cell = signed.astype(np.float64) / tot[:, None, None]
    types = cell.sum(1)
    prec = cell[:, PRECORDIAL, QRS].sum(1)
    return np.concatenate([types, prec[:, None]], 1), cell


def boot_mean(v, rng, n_boot=N_BOOT):
    v = v[~np.isnan(v).any(1)] if v.ndim == 2 else v[~np.isnan(v)]
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    b = v[idx].mean(1)
    return v.mean(0), np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)


def pooled_reference(shares, pred):
    """Class-balanced pooled mean: mean of the 5 predicted-class means (same design in both folds)."""
    return np.nanmean(np.stack([np.nanmean(shares[pred == c], 0) for c in range(NUM_CLASSES) if (pred == c).any()]), 0)


def pair_tables(d, variant, min_n, seed):
    signed, absval = d[f"signed_{variant}"], d[f"abs_{variant}"]
    contrast = d["ru"] if variant == "dig" else d["conf"]
    sel_all = np.ones(len(d["pred"]), bool) if variant == "dig" else d["p_ru"] < 0.1
    shares, cell = net_shares(signed, absval)
    pooled = pooled_reference(shares[sel_all], d["pred"][sel_all])
    rng = np.random.default_rng(seed)
    pairs = {}
    for a in range(NUM_CLASSES):
        for b in range(NUM_CLASSES):
            sel = sel_all & (d["pred"] == a) & (contrast == b)
            if a == b or sel.sum() < min_n:
                continue
            m, lo, hi = boot_mean(shares[sel], rng)
            spec = shares[sel] - pooled
            sm, slo, shi = boot_mean(spec, rng)
            best = int(np.argmax(m[:F.N_TYPES]))
            lead_mean = np.nanmean(cell[sel][:, :, best], 0)
            top = np.argsort(-lead_mean)[:3]
            pairs[f"{CLASS_NAMES[a]} vs {CLASS_NAMES[b]}"] = {
                "pred": CLASS_NAMES[a], "contrast": CLASS_NAMES[b], "n": int(sel.sum()),
                "mean": dict(zip(COLS, m.tolist())), "lo": dict(zip(COLS, lo.tolist())), "hi": dict(zip(COLS, hi.tolist())),
                "spec_mean": dict(zip(COLS, sm.tolist())), "spec_lo": dict(zip(COLS, slo.tolist())),
                "spec_hi": dict(zip(COLS, shi.tolist())),
                "total_net_share": float(np.nanmean(shares[sel][:, :F.N_TYPES].sum(1))),
                "most_supporting": TYPES[best],
                "top_leads": [{"lead": LEAD_NAMES[l], "share": float(lead_mean[l])} for l in top]}
    return {"variant": variant, "n_records": int(sel_all.sum()), "pooled": dict(zip(COLS, pooled.tolist())), "pairs": pairs}


def verdict(lo, hi, sign=+1):
    if sign * lo > 0 and sign * hi > 0:
        return "holds"
    if sign * lo < 0 and sign * hi < 0:
        return "contradicted"
    return "inconclusive"


def ci(m, lo, hi, k):
    return f"{m[k]:+.3f} [{lo[k]:+.3f}, {hi[k]:+.3f}]"


def tables_md(res, title):
    L = [f"### {title}", "",
         f"{res['n_records']} records; pairs listed in order of size. Net evidence share per segment type = "
         "Σ_leads signed ΔIG / Σ_cells |ΔIG| (positive supports the predicted class). Mean [95% bootstrap CI].", "",
         "| pair (pred vs contrast) | n | " + " | ".join(COLS) + " | total | most supporting: top 3 leads |",
         "|---|---|" + "---|" * len(COLS) + "---|---|"]
    for name, p in sorted(res["pairs"].items(), key=lambda kv: -kv[1]["n"]):
        L.append(f"| {name} | {p['n']} | " + " | ".join(ci(p["mean"], p["lo"], p["hi"], k) for k in COLS) +
                 f" | {p['total_net_share']:+.2f} | {p['most_supporting']}: " +
                 ", ".join(f"{t['lead']} {t['share']:+.3f}" for t in p["top_leads"]) + " |")
    L += ["", "Pair-specific part: pair mean − class-balanced pooled mean (pooled: " +
          ", ".join(f"{k} {v:+.3f}" for k, v in res["pooled"].items()) + "). Positive = the segment supports the "
          "predicted class MORE in this contrast than on average.", "",
          "| pair | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
    for name, p in sorted(res["pairs"].items(), key=lambda kv: -kv[1]["n"]):
        L.append(f"| {name} | " + " | ".join(ci(p["spec_mean"], p["spec_lo"], p["spec_hi"], k) for k in COLS) + " |")
    L.append("")
    return L


def expectations_md(res10, res9, variant):
    """Clinical priors + fold-9 data-driven expectations, judged on fold 10 (rules in EXPLORATORY.md §4)."""
    L, rows = [], []
    for a, b, col in PRIORS:
        name = f"{a} vs {b}"
        p10 = res10["pairs"].get(name)
        if p10 is None:
            rows.append({"source": "prior", "pair": name, "segment": col, "status": "not testable on fold 10 (n < 15)"})
            continue
        rows.append({"source": "prior", "pair": name, "segment": col, "n": p10["n"],
                     "raw": ci(p10["mean"], p10["lo"], p10["hi"], col), "raw_verdict": verdict(p10["lo"][col], p10["hi"][col]),
                     "spec": ci(p10["spec_mean"], p10["spec_lo"], p10["spec_hi"], col),
                     "spec_verdict": verdict(p10["spec_lo"][col], p10["spec_hi"][col])})
    for name, p9 in res9["pairs"].items():
        p10 = res10["pairs"].get(name)
        if p10 is None:
            continue
        for kind, mk, lk, hk in (("raw", "mean", "lo", "hi"), ("spec", "spec_mean", "spec_lo", "spec_hi")):
            for col in COLS:
                if p9[lk][col] > 0 or p9[hk][col] < 0:              # fold-9 CI excludes 0
                    s = 1 if p9[mk][col] > 0 else -1
                    rows.append({"source": f"fold-9 {kind}", "pair": name, "segment": col, "n": p10["n"],
                                 "fold9": ci(p9[mk], p9[lk], p9[hk], col), "expected_sign": "+" if s > 0 else "−",
                                 "fold10": ci(p10[mk], p10[lk], p10[hk], col),
                                 "verdict": verdict(p10[lk][col], p10[hk][col], s)})
    return rows


def analyze(args):
    git = require_clean_tree(args.allow_dirty, f"exploratory signed-evidence analysis fold {args.fold}")
    d = load_fold(args.fold)
    min_n = MIN_PAIR[args.fold]
    res = {"label": LABEL, "fold": args.fold, "min_pair_n": min_n,
           "dig": pair_tables(d, "dig", min_n, args.seed), "conf_lowru": pair_tables(d, "conf", min_n, args.seed)}
    # step 6: CD-predicted records, wide vs not-wide QRS by GE 12SL
    import pandas as pd
    sl = pd.read_csv(os.path.join("data", "raw", "ptb-xl-plus", "features", "12sl_features.csv"),
                     usecols=["ecg_id", "QRS_Dur_Global"])
    qrs12 = dict(zip(sl["ecg_id"].astype(int), sl["QRS_Dur_Global"]))
    shares, _ = net_shares(d["signed_dig"], d["abs_dig"])
    abs_sh = d["abs_dig"].astype(np.float64).sum(1) / d["abs_dig"].astype(np.float64).sum((1, 2))[:, None]
    q = np.array([qrs12.get(int(e), np.nan) for e in d["ecg_ids"]])
    rng = np.random.default_rng(args.seed)
    cd = CLASS_NAMES.index("CD")
    wide = {}
    for gname, gsel in (("all CD-predicted", d["pred"] == cd),
                        ("CD vs NORM", (d["pred"] == cd) & (d["ru"] == CLASS_NAMES.index("NORM"))),
                        ("CD vs MI", (d["pred"] == cd) & (d["ru"] == CLASS_NAMES.index("MI")))):
        for wname, wsel in (("12SL QRS > 120 ms", q > WIDE_QRS_MS), ("12SL QRS ≤ 120 ms", q <= WIDE_QRS_MS)):
            sel = gsel & wsel
            if sel.sum() < 5:
                wide[f"{gname} / {wname}"] = {"n": int(sel.sum())}
                continue
            out = {"n": int(sel.sum())}
            for col, j in (("ST", ST), ("QRS", QRS)):
                m, lo, hi = boot_mean(shares[sel][:, j], rng)
                am, alo, ahi = boot_mean(abs_sh[sel][:, j], rng)
                out[col] = {"net": [float(m), float(lo), float(hi)], "abs_share": [float(am), float(alo), float(ahi)]}
            wide[f"{gname} / {wname}"] = out
    res["cd_wide_qrs"] = wide
    if args.fold == 10:
        res9 = json.load(open(os.path.join(OUT, "fold9_pairs.json")))
        res["expectations"] = expectations_md(res["dig"], res9["dig"], "dig")
        res["expectations_conf"] = expectations_md(res["conf_lowru"], res9["conf_lowru"], "conf")
    res.update({"git": git, "args": vars(args), "command": " ".join(sys.argv)})
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"fold{args.fold}_pairs.json"), "w"), indent=1)

    L = [f"# {LABEL}", "", f"## Signed ΔIG net evidence share by contrast pair — fold {args.fold}", "",
         ("All fold-9 records with delineation ok/partial; ΔIG computed for this analysis "
          "(scripts/exploratory_signed_evidence.py compute)." if args.fold == 9 else
          "Fold-10 subset T (300 records) — SAVED attributions of the single faithfulness run "
          "(results_term/faithfulness/fold10/raw.npz); no model was run."),
         f"Pairs with ≥ {min_n} records. Design and expectations: results_term/faithfulness/EXPLORATORY.md.", ""]
    L += tables_md(res["dig"], "ΔIG = IG(pred) − IG(runner-up), all records")
    L += tables_md(res["conf_lowru"], "Confusable variant IG(pred) − IG(confusable), records with runner-up probability < 0.1")
    L += ["### CD-predicted records: wide vs not-wide QRS (GE 12SL QRS_Dur_Global)", "",
          "Net evidence share (signed) and |ΔIG| share of the ST and QRS segment types, mean [95% CI].", "",
          "| group | n | ST net | ST |ΔIG| share | QRS net | QRS |ΔIG| share |", "|---|---|---|---|---|---|"]
    for g, v in wide.items():
        if "ST" not in v:
            L.append(f"| {g} | {v['n']} | – | – | – | – |")
            continue
        f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
        L.append(f"| {g} | {v['n']} | {f(v['ST']['net'])} | {f(v['ST']['abs_share'])} | {f(v['QRS']['net'])} | "
                 f"{f(v['QRS']['abs_share'])} |")
    L.append("")
    if args.fold == 10:
        for key, title in (("expectations", "ΔIG vs runner-up"), ("expectations_conf", "confusable variant, runner-up < 0.1")):
            rows = res[key]
            pri = [r for r in rows if r["source"] == "prior"]
            if pri:
                L += [f"### Clinical priors judged on fold 10 ({title})", "",
                      "| pair | segment | n | net share [CI] | > 0? | pair − pooled [CI] | above pooled? |", "|---|---|---|---|---|---|---|"]
                for r in pri:
                    L.append(f"| {r['pair']} | {r['segment']} | {r.get('n', '–')} | {r.get('raw', '–')} | "
                             f"{r.get('raw_verdict') or r.get('status')} | {r.get('spec', '–')} | {r.get('spec_verdict', '–')} |")
                L.append("")
            dd = [r for r in rows if r["source"].startswith("fold-9")]
            if dd:
                for kind in ("fold-9 raw", "fold-9 spec"):
                    sub = [r for r in dd if r["source"] == kind]
                    cnt = {v: sum(r["verdict"] == v for r in sub) for v in ("holds", "inconclusive", "contradicted")}
                    L += [f"### Fold-9 data-driven expectations judged on fold 10 ({title}; "
                          f"{'net share' if kind.endswith('raw') else 'pair − pooled'})", "",
                          f"{len(sub)} expectations: holds {cnt['holds']}, inconclusive {cnt['inconclusive']}, "
                          f"contradicted {cnt['contradicted']}.", "",
                          "| pair | segment | fold 9 | expected sign | fold 10 (n) | verdict |", "|---|---|---|---|---|---|"]
                    for r in sub:
                        L.append(f"| {r['pair']} | {r['segment']} | {r['fold9']} | {r['expected_sign']} | "
                                 f"{r['fold10']} ({r['n']}) | {r['verdict']} |")
                    L.append("")
    L = [l.replace("|ΔIG|", "\\|ΔIG\\|") if l.startswith("|") else l for l in L]
    open(os.path.join(OUT, f"fold{args.fold}_pairs.md"), "w").write("\n".join(L))
    print("\n".join(L))


def main(argv=None):
    p = argparse.ArgumentParser(description=LABEL)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute", help="fold 9 only")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    c.add_argument("--chunk", type=int, default=16)
    c.add_argument("--ig-batch", type=int, default=256)
    c.add_argument("--limit", type=int, default=None, help="dev only: first N records")
    c.add_argument("--allow-dirty", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--fold", type=int, default=9, choices=(9, 10))
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)
    compute(args) if args.cmd == "compute" else analyze(args)


if __name__ == "__main__":
    main()
