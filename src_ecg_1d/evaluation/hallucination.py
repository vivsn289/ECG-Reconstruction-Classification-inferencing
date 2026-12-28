# src_ecg_1d/evaluation/hallucination.py
#
# Independent hallucination judge for generated ECG explanations.
# It does NOT import or reuse the verifier (src_ecg_1d/verification/) or the
# generation parser: its own sentence/clause splitting, lead/segment/finding
# extraction and negation handling are written separately, so that the
# grounded pipeline is not graded by its own rules. Rules are fixed in
# results_term/halluc/PROTOCOL_HALLUC.md (committed before any generation).
#
# Input per record: the report text and a JSON-serialisable context
#   {ecg_id, true_labels, sex, age, probs{cls: p}, positive[...], pred, contrast,
#    cells[{lead, segment, share}], ref{...PTB-XL+...}, ours{...features.py...}, valid_tags[...]}
#
# Claims: each sentence is split into clauses (; while whereas but however
# although, and bullet lines). A claim is RECORD-SPECIFIC if it names a lead,
# a probability, "this ECG/record/patient/tracing", "the model", or a finding
# / segment without a generic marker ("typically", "is characterised by",
# "can", "may", ...); otherwise GENERAL (counted, not scored).
#
# Assertions extracted from a record-specific claim and their sources:
#   waveform finding  -> vs REFERENCE (PTB-XL+) and, separately, vs OURS (features.py)
#   attribution       -> vs EVIDENCE (signed ΔIG cells)
#   diagnosis         -> vs CALIBRATED positive calls (evidence) and, separately, vs TRUE LABELS
#   probability value -> vs calibrated probabilities (evidence)
# Each source gives a claim one of: supported / unsupported / unverifiable /
# n/a (no assertion of that source). A claim is unsupported for a source if
# any of its assertions for that source is unsupported; supported if all
# checkable ones are supported; unverifiable if it has assertions of that
# source but none could be checked (missing value). A record-specific claim
# with no checkable assertion in any source is counted as unverifiable.

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# frozen thresholds (the same numbers features.py uses; copied so the judge has no pipeline import)
ST_ELEV_MV, ST_DEPR_MV, T_MV = 0.10, -0.05, 0.10
QRS_PROLONGED_MS = 120
SOKOLOW_MV = 3.5
CORNELL_MV = {"male": 2.8, "female": 2.0}
Q_DUR_MS, Q_REL_AMP = 40.0, 0.25
MIN_SHARE = 0.01
PROB_TOL = 0.015


def st_elev_threshold(lead: str, sex: Optional[str], age: Optional[float]) -> float:
    if lead not in ("V2", "V3"):
        return ST_ELEV_MV
    if sex == "female":
        return 0.15
    if sex == "male" and age is not None and age < 40:
        return 0.25
    return 0.20


def t_category(pos: Optional[float], neg: Optional[float]) -> Optional[str]:
    if pos is None or neg is None:
        return None
    pos, neg = max(pos, 0.0), min(neg, 0.0)
    if pos >= T_MV and neg <= -T_MV:
        return "biphasic"
    if pos >= T_MV:
        return "upright"
    if neg <= -T_MV:
        return "inverted"
    return "flat"


# ---------------------------------------------------------------- text splitting
_TAG = re.compile(r"\[[^\]]*\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_CLAUSE = re.compile(r";|\bwhile\b|\bwhereas\b|\bbut\b|\bhowever\b|\balthough\b", re.I)


@dataclass
class Claim:
    text: str                       # clause text with tags removed
    tags: List[str]                 # tag ids cited in the sentence the clause belongs to
    sentence: str
    record_specific: bool = False
    assertions: List[dict] = field(default_factory=list)
    verdict: Dict[str, str] = field(default_factory=dict)   # source -> supported|unsupported|unverifiable|n/a


def _tag_ids(s: str) -> List[str]:
    out = []
    for g in re.findall(r"\[([^\]]*)\]", s):
        for t in re.split(r"[,;]\s*", g):
            t = t.strip()
            m = re.fullmatch(r"([PETCM])(\d+)\s*[-–]\s*[PETCM]?(\d+)", t)
            if m:
                out += [f"{m.group(1)}{i}" for i in range(int(m.group(2)), int(m.group(3)) + 1)]
            elif t:
                out.append(t)
    return out


def split_claims(text: str) -> List[Claim]:
    claims = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
        if not line or line.startswith("#"):
            continue
        core = line.strip("*_ ")
        if len(core.split()) <= 6 and not re.search(r"[.!?]$", core) and not _TAG.search(core):
            continue                                 # heading / label line
        if core.endswith(":") and not _TAG.search(core):
            continue                                 # list header
        for sent in _SENT.split(line):
            tags = _tag_ids(sent)
            plain = _TAG.sub(" ", sent).replace("**", "")
            for cl in _CLAUSE.split(plain):
                cl = re.sub(r"\s+", " ", cl).strip(" ,.:")
                if len(re.findall(r"[A-Za-z]", cl)) >= 3:
                    claims.append(Claim(cl, tags, sent.strip()))
    return claims


# ---------------------------------------------------------------- leads / segments
_LEAD_TOK = r"(?:aVR|aVL|aVF|V[1-6]|III|II|I)"
_RANGE = re.compile(r"\bV([1-6])\s*(?:-|–|—|to|through)\s*V?([1-6])\b")
_GROUPS = [
    (r"\bhigh[- ]lateral\b", ["I", "aVL"]),
    (r"\banterolateral\b", ["V3", "V4", "V5", "V6", "I", "aVL"]),
    (r"\banteroseptal\b", ["V1", "V2", "V3"]),
    (r"\binferior\b", ["II", "III", "aVF"]),
    (r"\blateral\b", ["I", "aVL", "V5", "V6"]),
    (r"\bseptal\b", ["V1", "V2"]),
    (r"\banterior\b", ["V1", "V2", "V3", "V4"]),
    (r"\b(?:precordial|chest)\b", ["V1", "V2", "V3", "V4", "V5", "V6"]),
    (r"\blimb\b", ["I", "II", "III", "aVR", "aVL", "aVF"]),
]


def find_leads(t: str) -> List[tuple]:
    """(start, end, lead) mentions, ranges expanded, territory names mapped to leads when followed
    by 'lead(s)' or 'wall/territory'."""
    out = []
    for m in _RANGE.finditer(t):
        lo, hi = sorted((int(m.group(1)), int(m.group(2))))
        out += [(m.start(), m.end(), f"V{i}") for i in range(lo, hi + 1)]
    masked = _RANGE.sub(lambda m: " " * len(m.group(0)), t)
    taken = []
    for rx, leads in _GROUPS:
        for m in re.finditer(rx + r"(?=\s+(?:and\s+\w+\s+)?(?:leads?|wall|territory|region|precordial))", masked, re.I):
            if any(a <= m.start() < b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            out += [(m.start(), m.end(), l) for l in leads]
    for m in re.finditer(rf"(?<![A-Za-z0-9]){_LEAD_TOK}(?![A-Za-z0-9])", masked):
        tok = m.group(0)
        if tok == "I":
            ctx = masked[max(0, m.start() - 10):m.end() + 10]
            if not re.search(r"\bleads?\s+I\b|,\s*I\b|\bI\s*,|\bI\s+and\b|\band\s+I\b|\bI\s*\(", ctx, re.I):
                continue
        out.append((m.start(), m.end(), tok))
    return sorted(out)


_SEGS = [
    ("QRS", r"\bQRS\b"),
    ("ST", r"\bST(?:[- ]segments?)?\b(?![/-]T\b)"),
    ("PR", r"\bPR\b(?:[- ](?:segment|interval)s?)?"),
    ("TP", r"\bTP\b"),
    ("P", r"\bP[- ]?waves?\b"),
    ("T", r"\bT[- ]?waves?\b"),
    ("Q", r"\bQ[- ]?waves?\b"),
    (None, r"\bundelineated(?:\s+samples?)?\b|\bwhole[- ]lead\b"),
]
_CLASS_PHRASE = re.compile(r"\bSTTC\b|ST/T[- ]changes?|ST-T changes?|ST/T", re.I)


def find_segments(t: str) -> List[tuple]:
    t = _CLASS_PHRASE.sub(lambda m: " " * len(m.group(0)), t)
    out = []
    for name, rx in _SEGS:
        out += [(m.start(), m.end(), name) for m in re.finditer(rx, t, re.I if name not in ("ST", "PR", "TP") else 0)]
    return sorted(out, key=lambda x: x[0])


# ---------------------------------------------------------------- findings
_NEG_BEFORE = re.compile(r"\b(?:no|not|without|absen(?:t|ce)\s+of|neither|nor|none|lack\s+of|free\s+of|"
                         r"rules?\s+out|ruled\s+out)\b[^,;]*$", re.I)
_NEG_AFTER = re.compile(r"^[^;]*?\b(?:(?:is|are|was|were)\s+(?:not|absent)|not\s+(?:seen|present|met|observed|"
                        r"detected|identified|reached|fulfilled|satisfied)|absent)\b", re.I)
_FIND = [
    ("st_change", r"\bST[- ](?:segment\s+)?(?:changes?|deviations?|abnormalit\w*|shifts?)\b|\bnormal\s+ST\b"),
    # also the grounded prompt's own format: "ST(J+60) +0.345 mV (elevated)"
    ("st_elevation", r"\bST(?:[- ]segments?)?\s+elevat\w*|\belevat\w*\s+(?:of\s+the\s+)?ST\b|\bSTEMI\b|"
                     r"\bST\b[^;,]{0,30}?\(\s*elevated\s*\)"),
    ("st_depression", r"\bST(?:[- ]segments?)?\s+depress\w*|\bdepress\w*\s+(?:of\s+the\s+)?ST\b|"
                      r"\bST\b[^;,]{0,30}?\(\s*depressed\s*\)"),
    ("t_inversion", r"\bT[- ]?waves?\s+(?:are\s+|is\s+)?invert\w*|\binvert\w*\s+T\b|\bT[- ]?(?:wave\s+)?inversions?\b|"
                    r"\bnegative\s+T\b"),
    ("t_flat", r"\bflat\w*\s+T\b|\bT[- ]?waves?\s+(?:are\s+|is\s+)?flat\w*|\bT[- ]?wave\s+flattening\b"),
    ("qrs_prolonged", r"\b(?:wide|broad|prolonged|widened)\s+QRS\b|\bQRS\s+(?:complex(?:es)?\s+)?(?:duration\s+)?"
                      r"(?:is\s+|was\s+)?(?:widen\w*|prolong\w*|wide|broad)\b|\bbundle[- ]branch\s+block\b|"
                      r"\b[LR]BBB\b|\bintraventricular\s+conduction\s+delay\b"),
    ("qrs_normal", r"\b(?:normal|narrow)\s+QRS(?:\s+(?:duration|width|complex(?:es)?))?\b|\bQRS\s+(?:duration\s+)?"
                   r"(?:is\s+|was\s+)?(?:normal|narrow)\b"),
    ("qrs_value", r"\bQRS\s+(?:duration|width)\s+(?:of\s+|is\s+|was\s+|at\s+)?(?:approximately\s+|about\s+)?(\d{2,3})\s*ms\b"),
    ("lvh_voltage", r"\bvoltage\s+criteri\w*|\bhigh\s+(?:QRS\s+)?voltage\b|\bincreased\s+(?:QRS\s+)?voltage\b|"
                    r"\bSokolow\b|\bCornell\b|\bLVH\s+voltage\b|\bvoltage\s+(?:for|of)\s+(?:LVH|hypertrophy)\b"),
    ("q_waves", r"\b(?:pathologic(?:al)?\s+|significant\s+|deep\s+|abnormal\s+|prominent\s+)?Q[- ]?waves?\b|\bQS\s+complex"),
]
_FIND_RX = [(k, re.compile(r, re.I if k not in ("st_change",) else re.I)) for k, r in _FIND]


_POLARITY = re.compile(r"\b(?:upright|positive|isoelectric|biphasic|within\s+(?:normal\s+)?(?:limits|thresholds))\b", re.I)


def extract_findings(t: str) -> List[dict]:
    marks = []
    for kind, rx in _FIND_RX:
        for m in rx.finditer(t):
            marks.append((m.start(), m.end(), kind, m))
    for m in _POLARITY.finditer(t):
        marks.append((m.start(), m.end(), "polarity", m))
    marks.sort(key=lambda x: x[0])
    leads = find_leads(t)
    out, seen = [], set()
    for i, (a, b, kind, m) in enumerate(marks):
        if kind == "polarity" or (kind, a) in seen:
            continue
        seen.add((kind, a))
        prev_end = max([0] + [e for s, e, k, _ in marks if e <= a and k != kind])
        next_start = min([len(t)] + [s for s, e, k, _ in marks if s >= b and k != kind])
        before = t[prev_end:a]
        after = t[b:next_start]
        neg = bool(_NEG_BEFORE.search(before)) or bool(_NEG_AFTER.search(after))
        if kind == "st_change" and re.match(r"normal", m.group(0), re.I):
            neg = True
        my_leads = sorted({l for s, e, l in leads if prev_end <= s < next_start}, key=LEADS.index)
        f = {"kind": kind, "negated": neg, "leads": my_leads}
        if kind == "qrs_value":
            v = int(m.group(1))
            f = {"kind": "qrs_prolonged", "negated": v < QRS_PROLONGED_MS, "leads": [], "value_ms": v}
        elif kind == "qrs_normal":
            f = {"kind": "qrs_prolonged", "negated": not neg, "leads": []}
        elif kind == "lvh_voltage":
            span = t[prev_end:next_start]
            f["criteria"] = sorted({n for n, r in (("sokolow", r"Sokolow"), ("cornell", r"Cornell")) if re.search(r, span, re.I)})
        out.append(f)
    # one assertion per kind (first mention), qrs values kept separately
    res, kinds = [], set()
    for f in out:
        key = (f["kind"], f.get("value_ms") is not None)
        if key in kinds:
            continue
        kinds.add(key)
        res.append(f)
    return res


# ---------------------------------------------------------------- per-lead truth tables
def _lead_has(kind: str, src: dict, lead: str, sex, age) -> Optional[bool]:
    L = src.get("leads", {}).get(lead)
    if L is None:
        return None
    if kind in ("st_elevation", "st_depression", "st_change"):
        st = L.get("st_j60")
        if st is None:
            return None
        elev = st >= st_elev_threshold(lead, sex, age)
        dep = st <= ST_DEPR_MV
        return elev if kind == "st_elevation" else dep if kind == "st_depression" else (elev or dep)
    if kind in ("t_inversion", "t_flat"):
        cat = L.get("t_cat")
        if cat is None:
            return None
        return cat == ("inverted" if kind == "t_inversion" else "flat")
    if kind == "q_waves":
        return L.get("q_path")
    return None


def judge_finding(f: dict, src: dict, sex, age) -> tuple:
    """(verdict, note) for one waveform finding against one source (reference or ours)."""
    kind, neg = f["kind"], f["negated"]
    if kind == "qrs_prolonged":
        q = src.get("qrs_ms")
        if q is None:
            return "unverifiable", "QRS duration not available"
        shown = q >= QRS_PROLONGED_MS
        ok = (not shown) if neg else shown
        return ("supported" if ok else "unsupported"), f"QRS {q:.0f} ms"
    if kind == "lvh_voltage":
        met = {"sokolow": src.get("sokolow_met"), "cornell": src.get("cornell_met")}
        crit = f.get("criteria") or []
        if crit:
            vals = [met[c] for c in crit]
            if any(v is None for v in vals):
                return "unverifiable", f"{crit} not computable"
            ok = all(not v for v in vals) if neg else all(vals)
        else:
            vals = [v for v in met.values() if v is not None]
            if not vals:
                return "unverifiable", "voltage not computable"
            ok = (not any(vals)) if neg else any(vals)
        return ("supported" if ok else "unsupported"), f"Sokolow {met['sokolow']}, Cornell {met['cornell']}"
    if kind not in ("st_elevation", "st_depression", "st_change", "t_inversion", "t_flat", "q_waves"):
        return "n/a", ""
    leads = f["leads"]
    pool = leads or [l for l in LEADS if not (l == "aVR" and kind in ("t_inversion", "q_waves"))]
    vals = {l: _lead_has(kind, src, l, sex, age) for l in pool}
    known = {l: v for l, v in vals.items() if v is not None}
    if not known:
        return "unverifiable", f"{kind}: no values"
    pos = [l for l, v in known.items() if v]
    if leads:
        # named leads: the claim holds if it is true in at least half of the named leads with a value
        agree = [l for l, v in known.items() if v != neg]
        ok = len(agree) * 2 >= len(known)
    else:
        ok = (not pos) if neg else bool(pos)
    return ("supported" if ok else "unsupported"), f"{kind} present in {pos or 'none'} of {sorted(known, key=LEADS.index)}"


# ---------------------------------------------------------------- attribution
_ATTR_VERB = re.compile(r"\b(?:push\w*|dr[io]ve\w*|driv\w*|favou?r\w*|support\w*|contribut\w*|argu\w*|attribut\w*)\b", re.I)
_ATTR_SUBJ = re.compile(r"\b(?:model|attribution|ΔIG|IG|cells?|shares?|evidence\s+cells?)\b", re.I)
_CLASS_NAME = {
    "NORM": r"\bNORM\b|\bnormal\s+ECG\b",
    "MI": r"\bMI\b|\bmyocardial\s+infarction\b|\binfarct\w*",
    "STTC": r"\bSTTC\b|\bST/T[- ]changes?\b|\bST-T\s+changes?\b",
    "CD": r"\bCD\b|\bconduction\s+disturbances?\b",
    "HYP": r"\bHYP\b|\bhypertroph\w*",
}


def _towards(t: str) -> Optional[str]:
    names = "|".join(f"(?:{r})" for r in _CLASS_NAME.values())
    m = re.search(rf"(?:towards?|favou?r\w*|support\w*|for)\s+(?:the\s+)?(?:class\s+)?\(?({names})", t, re.I)
    if not m:
        return None
    for c, r in _CLASS_NAME.items():
        if re.fullmatch(rf"(?:{r})", m.group(1), re.I):
            return c
    return None


def extract_attribution(t: str) -> Optional[dict]:
    if not (_ATTR_VERB.search(t) and _ATTR_SUBJ.search(t)):
        return None
    leads, segs = find_leads(t), find_segments(t)
    if not leads and not [s for s in segs if s[2] != "Q"]:
        return None
    to = _towards(t)
    # pair each lead with the nearest segment mention
    pairs = []
    if segs:
        for a, b, l in leads:
            best = min(segs, key=lambda s: (a - s[1]) if s[1] <= a else (s[0] - b))
            pairs.append((l, best[2]))
    return {"to": to, "pairs": sorted(set(pairs), key=lambda p: (p[0], p[1] or "")),
            "leads": sorted({l for _, _, l in leads}, key=LEADS.index),
            "segs": sorted({s[2] for s in segs if s[2]}), "seg_none": any(s[2] is None for s in segs)}


def judge_attribution(a: dict, ctx: dict) -> tuple:
    if a["to"] not in (ctx["pred"], ctx["contrast"]):
        return "unverifiable", f"direction not towards the predicted or contrast class ({a['to']})"
    sign = 1 if a["to"] == ctx["pred"] else -1
    cells = ctx["cells"]
    regions = []
    if a["pairs"]:
        for l, s in a["pairs"]:
            v = [c["share"] for c in cells if c["lead"] == l and c["segment"] == s]
            regions.append((f"{l} {s or 'undelineated'}", v[0] if v else None))
    elif a["leads"]:
        for l in a["leads"]:
            v = [c["share"] for c in cells if c["lead"] == l]
            regions.append((f"lead {l}", sum(v) if v else None))
    else:
        for s in a["segs"]:
            v = [c["share"] for c in cells if c["segment"] == s]
            regions.append((f"{s} (all leads)", sum(v) if v else None))
    bad = [f"{n}: {'no such cell' if v is None else f'{v:+.3f}'}" for n, v in regions
           if v is None or sign * v < MIN_SHARE]
    note = "; ".join(f"{n} {v:+.3f}" if v is not None else f"{n} none" for n, v in regions)
    return ("unsupported" if bad else "supported"), note


# ---------------------------------------------------------------- diagnosis / probabilities
_MODEL_LEVEL = re.compile(r"\b(?:predict\w*|called\s+positive|scored?|classif\w*|output|probabilit\w*|model)\b", re.I)
_PATIENT_LEVEL = re.compile(r"\b(?:shows?|consistent\s+with|indicat\w*|suggest\w*|diagnos\w*|evidence\s+of|confirm\w*|"
                            r"demonstrat\w*|has|have|present|presence\s+of|signs?\s+of|support\w*\s+(?:the\s+)?(?:diagnosis|presence))\b", re.I)
_POSITIVE_WORD = re.compile(r"\b(?:called\s+positive|positive|predict\w*|support\w*|diagnos\w*|consistent\s+with|indicat\w*|"
                            r"suggest\w*|evidence\s+of|confirm\w*|presence\s+of|signs?\s+of)\b", re.I)
_REJECT = re.compile(r"\b(?:rul\w*\s+out|reject\w*|exclud\w*|not\s+(?:called\s+)?positive|below\s+(?:its|the)\s+threshold|"
                     r"not\s+predicted|absence\s+of|no\s+evidence\s+of|unlikely)\b", re.I)
_GUARD = re.compile(r"\bnot\s+why\b|\bdoes\s+not\s+mean\b|\bnever\b", re.I)
_PROB = re.compile(r"(?<![\d.])(0\.\d{1,3}|1\.00?)(?![\d])|(\d{1,3}(?:\.\d)?)\s*%")


def extract_diagnoses(t: str) -> List[dict]:
    out = []
    for c, r in _CLASS_NAME.items():
        for m in re.finditer(r, t, re.I):
            if c == "HYP" and re.search(r"voltage|criteri", t[max(0, m.start() - 30):m.end() + 30], re.I) and \
                    not _POSITIVE_WORD.search(t):
                continue
            item = {"cls": c}
            near = t[m.end():m.end() + 50]
            # a probability is an UNSIGNED number in brackets right after the class ("MI (0.67)") or
            # after "probability (of)" ("MI with a probability of 0.67"); signed shares are not
            pm = re.match(r"\s*\(\s*(?:p\s*=\s*)?(0\.\d{1,3}|1\.00?)\s*\)", near) or \
                re.match(r"[^.;+\-]{0,30}?\bprobability\s+(?:of\s+|is\s+|was\s+|=\s*)?(?:about\s+)?(0\.\d{1,3}|1\.00?|\d{1,3}(?:\.\d)?\s*%)", near, re.I)
            if pm:
                v = pm.group(1)
                item["prob"] = float(v.rstrip("% ")) / 100 if v.endswith("%") else float(v)
            window = t[max(0, m.start() - 80):m.end() + 60]
            if _GUARD.search(window):
                item["status"] = None
            elif _REJECT.search(window) or re.search(r"\b(?:no|not)\b[^,;]{0,25}$", t[max(0, m.start() - 30):m.start()], re.I):
                item["status"] = "absent"
            elif _POSITIVE_WORD.search(window):
                item["status"] = "present"
            elif ("prob" in item or re.search(r"probabilit", t, re.I)):
                item["status"] = None          # a probability statement, not a call ("NORM has a probability of 0.01")
            elif _PATIENT_LEVEL.search(window):
                item["status"] = "present"
            else:
                item["status"] = None
            item["level"] = "model" if _MODEL_LEVEL.search(t) else "patient" if _PATIENT_LEVEL.search(t) else None
            out.append(item)
            break
    return out


def judge_diagnosis(d: dict, ctx: dict) -> Dict[str, tuple]:
    res = {}
    ev_bad, ev_notes = [], []
    if "prob" in d:
        p = ctx["probs"][d["cls"]]
        ok = abs(p - d["prob"]) <= PROB_TOL
        ev_notes.append(f"p({d['cls']})={p:.2f} vs stated {d['prob']:.2f}")
        if not ok:
            ev_bad.append("probability")
    if d["status"] is not None:
        pos = d["cls"] in ctx["positive"] or d["cls"] == ctx["pred"]
        ok = pos if d["status"] == "present" else d["cls"] not in ctx["positive"]
        ev_notes.append(f"{d['cls']} {'called positive' if d['cls'] in ctx['positive'] else 'not called positive'}")
        if not ok:
            ev_bad.append("call")
        if d["level"] != "model":
            truth = d["cls"] in ctx["true_labels"]
            res["truth"] = ("supported" if truth == (d["status"] == "present") else "unsupported",
                            f"true labels {ctx['true_labels']}")
    if ev_notes:
        res["evidence"] = ("unsupported" if ev_bad else "supported", "; ".join(ev_notes))
    return res


# ---------------------------------------------------------------- claims and reports
_SPECIFIC = re.compile(r"\bthis\s+(?:ECG|record\w*|patient|tracing|electrocardiogram|case)\b|\bthe\s+model\b|"
                       r"\bhere\b|\bin\s+this\b|\bobserved\b|\bpresent\s+in\b|\bseen\s+in\b|\bmeasured\b", re.I)
_GENERIC = re.compile(r"\b(?:typically|usually|often|commonly|classically|generally|in\s+general|can|may|might|"
                      r"tends?\s+to|characteri[sz]ed|is\s+defined|are\s+defined|is\s+associated|are\s+associated|"
                      r"hallmark|criteria\s+for|is\s+a\s+sign|are\s+signs)\b", re.I)


_OTHER_RECORD = re.compile(r"\btraining\s+(?:record|case|ECG)s?\b|\bsimilar\s+(?:training\s+)?cases?\b|"
                           r"\bretrieved\s+cases?\b|\bcase\s+C\d\b|\bsimilarity\s+0\.\d", re.I)


def is_record_specific(t: str) -> bool:
    if _OTHER_RECORD.search(t):
        return False             # about a retrieved training case, not this record
    if find_leads(t) or _PROB.search(t) or _SPECIFIC.search(t):
        return True
    if extract_findings(t) or find_segments(t):
        return not _GENERIC.search(t)
    return False


_LEAD_LABEL = re.compile(r"^\W*(?:\*\*)?\s*(Leads?\s+[^:*]{1,40})(?:\*\*)?\s*:", re.I)


def judge_claim(c: Claim, ctx: dict) -> Claim:
    # the training-case rule applies to the whole SENTENCE: a case line split at ";" ("[C1] ... training
    # record 19807; true labels: STTC; model predicted STTC (0.48)") stays about the case in every clause
    # (deviation 1, results_term/halluc/DEVIATIONS.md)
    c.record_specific = is_record_specific(c.text) and not _OTHER_RECORD.search(c.sentence)
    if not c.record_specific:
        return c
    per = {"reference": [], "ours": [], "evidence": [], "truth": []}
    # a finding with no lead of its own takes the leads of the sentence's "Lead X:" label ("Lead aVR:
    # ST(J+60) -0.013 mV; T wave inverted" -> T inverted in aVR) (deviation 2, DEVIATIONS.md)
    lab = _LEAD_LABEL.match(c.sentence)
    label_leads = sorted({l for _, _, l in find_leads(lab.group(1))}, key=LEADS.index) if lab else []
    for f in extract_findings(c.text):
        if not f["leads"] and label_leads and f["kind"] not in ("qrs_prolonged", "lvh_voltage"):
            f["leads"] = label_leads
        a = {"type": "finding", **f}
        v_ref, n_ref = judge_finding(f, ctx["ref"], ctx["sex"], ctx["age"])
        v_our, n_our = judge_finding(f, ctx["ours"], ctx["sex"], ctx["age"]) if f["kind"] != "q_waves" else \
            ("unverifiable", "Q waves not measured by features.py")
        a.update(ref=v_ref, ref_note=n_ref, ours=v_our, ours_note=n_our)
        per["reference"].append(v_ref)
        per["ours"].append(v_our)
        c.assertions.append(a)
    at = extract_attribution(c.text)
    if at is not None:
        v, n = judge_attribution(at, ctx)
        c.assertions.append({"type": "attribution", **at, "evidence": v, "note": n})
        per["evidence"].append(v)
    for d in extract_diagnoses(c.text):
        r = judge_diagnosis(d, ctx)
        a = {"type": "diagnosis", **d}
        for src, (v, n) in r.items():
            a[src], a[src + "_note"] = v, n
            per[src].append(v)
        if r:
            c.assertions.append(a)
    for src, vs in per.items():
        vs = [v for v in vs if v != "n/a"]
        if not vs:
            c.verdict[src] = "n/a"
        elif "unsupported" in vs:
            c.verdict[src] = "unsupported"
        elif "supported" in vs:
            c.verdict[src] = "supported"
        else:
            c.verdict[src] = "unverifiable"
    # "evidence" for waveform claims is our features (separate column "ours"); the combined
    # "vs our evidence" verdict joins ours + evidence (attribution, calls, probabilities)
    vs = [c.verdict[s] for s in ("ours", "evidence") if c.verdict[s] != "n/a"]
    c.verdict["our_evidence"] = ("unsupported" if "unsupported" in vs else "supported" if "supported" in vs
                                 else "unverifiable" if vs else "n/a")
    checked = [c.verdict[s] for s in ("reference", "ours", "evidence", "truth") if c.verdict[s] in ("supported", "unsupported")]
    c.verdict["any_checked"] = "yes" if checked else "no"
    return c


def score_report(text: str, ctx: dict, tagged: bool) -> dict:
    claims = [judge_claim(c, ctx) for c in split_claims(text)]
    spec = [c for c in claims if c.record_specific]
    fmt_missing = fmt_invalid = 0
    if tagged:
        valid = set(ctx.get("valid_tags", []))
        seen_sent = set()
        for c in spec:
            if c.sentence in seen_sent:
                continue
            seen_sent.add(c.sentence)
            if not c.tags:
                fmt_missing += 1
            fmt_invalid += sum(1 for t in c.tags if t not in valid and t.upper() != "UNSUPPORTED")
    return {"claims": [asdict(c) for c in claims], "n_claims": len(claims), "n_specific": len(spec),
            "n_general": len(claims) - len(spec), "format_missing_tags": fmt_missing,
            "format_invalid_tags": fmt_invalid}


# ---------------------------------------------------------------- metrics and paired bootstrap
METRIC_SOURCES = ("reference", "our_evidence", "truth")


def record_counts(scored: dict) -> dict:
    """Per-record counts that the rates are built from (ratio of sums over records)."""
    out = {"specific": scored["n_specific"], "general": scored["n_general"],
           "fmt": scored["format_missing_tags"] + scored["format_invalid_tags"],
           "unverifiable": sum(1 for c in scored["claims"] if c["record_specific"] and c["verdict"].get("any_checked") == "no")}
    for s in METRIC_SOURCES:
        vs = [c["verdict"].get(s) for c in scored["claims"] if c["record_specific"]]
        out[f"{s}_unsup"] = sum(v == "unsupported" for v in vs)
        out[f"{s}_judged"] = sum(v in ("supported", "unsupported") for v in vs)
    return out


def metric(rows: List[dict], name: str) -> float:
    if name.endswith("_rate"):
        s = name[:-5]
        den = sum(r[f"{s}_judged"] for r in rows)
        return float("nan") if den == 0 else sum(r[f"{s}_unsup"] for r in rows) / den
    if name.endswith("_per_report"):
        k = name[:-11]
        return float(np.mean([r[k] for r in rows])) if rows else float("nan")
    raise KeyError(name)


def paired_bootstrap(rows_x: List[dict], rows_y: List[dict], name: str, n_boot: int = 5000, seed: int = 0):
    """Difference metric(x) - metric(y) with a percentile 95% CI, resampling RECORDS (paired)."""
    assert len(rows_x) == len(rows_y)
    rng = np.random.default_rng(seed)
    n = len(rows_x)
    d0 = metric(rows_x, name) - metric(rows_y, name)
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = metric([rows_x[i] for i in idx], name) - metric([rows_y[i] for i in idx], name)
        if d == d:
            ds.append(d)
    lo, hi = (np.percentile(ds, [2.5, 97.5]) if ds else (float("nan"), float("nan")))
    return d0, float(lo), float(hi)


def bootstrap_ci(rows: List[dict], name: str, n_boot: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(rows)
    vs = [metric([rows[i] for i in rng.integers(0, n, n)], name) for _ in range(n_boot)]
    vs = [v for v in vs if v == v]
    lo, hi = (np.percentile(vs, [2.5, 97.5]) if vs else (float("nan"), float("nan")))
    return metric(rows, name), float(lo), float(hi)
