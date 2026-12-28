# Independent hallucination judge (src_ecg_1d/evaluation/hallucination.py): extraction rules
# from results_term/halluc/PROTOCOL_HALLUC.md.
import ast
import pathlib

from src_ecg_1d.evaluation.hallucination import (extract_attribution, extract_diagnoses, extract_findings,
                                                 is_record_specific, judge_finding, split_claims)


def test_judge_does_not_import_the_verifier():
    src = pathlib.Path("src_ecg_1d/evaluation/hallucination.py").read_text()
    mods = [n.module or "" for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names]
    assert not any("verification" in m or "generation" in m for m in mods)


def test_findings_negation_and_leads():
    (f,) = extract_findings("There is no ST elevation in the inferior leads")
    assert f["kind"] == "st_elevation" and f["negated"] and f["leads"] == ["II", "III", "aVF"]
    (f,) = extract_findings("Sokolow-Lyon (2.24 mV) and Cornell (1.40 mV) criteria were not met")
    assert f["negated"] and f["criteria"] == ["cornell", "sokolow"]
    (f,) = extract_findings("T waves are inverted in aVR and aVL, upright in II, III")
    assert f["leads"] == ["aVR", "aVL"]
    (f,) = extract_findings("Lead V1: ST(J+60) +0.345 mV (elevated)")
    assert f["kind"] == "st_elevation" and f["leads"] == ["V1"]


def test_reference_decisions():
    src = {"qrs_ms": 130, "leads": {"V2": {"st_j60": 0.30}, "V3": {"st_j60": 0.05}}}
    assert judge_finding({"kind": "qrs_prolonged", "negated": False, "leads": []}, src, "male", 60)[0] == "supported"
    # named leads: true in at least half of the named leads with a value
    f = {"kind": "st_elevation", "negated": False, "leads": ["V2", "V3"]}
    assert judge_finding(f, src, "male", 60)[0] == "supported"
    f = {"kind": "st_elevation", "negated": True, "leads": []}
    assert judge_finding(f, src, "male", 60)[0] == "unsupported"


def test_attribution_and_diagnosis():
    a = extract_attribution("The QRS complex in lead V2 pushed the model towards MI over NORM")
    assert a["to"] == "MI" and a["pairs"] == [("V2", "QRS")]
    d = extract_diagnoses("Lead V1, QRS complex: pushed the model towards CD over NORM with a signed share of +0.022")
    assert all("prob" not in x for x in d)
    d = {x["cls"]: x for x in extract_diagnoses("Called positive at the validation-tuned thresholds: MI (0.67), HYP (0.64)")}
    assert d["MI"]["prob"] == 0.67 and d["HYP"]["status"] == "present" and d["HYP"]["level"] == "model"


def test_claim_classes():
    assert not is_record_specific("Myocardial infarction is typically characterized by ST elevation and Q waves")
    assert is_record_specific("ST elevation is present in V2")
    assert not is_record_specific("Training record 5903; true labels: NORM; model predicted NORM (0.77)")
    cs = split_claims("### Summary\nCells pushing the model:\n- ST elevation in V2 [M3]; T inversion in V5 [M8].")
    assert [c.text for c in cs] == ["ST elevation in V2", "T inversion in V5"] and cs[0].tags == ["M3", "M8"]


def test_case_line_clauses_are_not_about_this_record():
    from src_ecg_1d.evaluation.hallucination import judge_claim
    ctx = {"probs": {c: 0.1 for c in ["NORM", "MI", "STTC", "CD", "HYP"]}, "positive": [], "pred": "NORM",
           "contrast": "MI", "true_labels": [], "cells": [], "ref": {"leads": {}}, "ours": {"leads": {}},
           "sex": None, "age": None}
    cs = split_claims("[C1] (similarity 0.99) training record 19807; true labels: STTC; model predicted STTC (0.48).")
    assert cs and not any(judge_claim(c, ctx).record_specific for c in cs)


def test_lead_label_carries_to_findings_in_later_clauses():
    from src_ecg_1d.evaluation.hallucination import judge_claim
    ctx = {"probs": {c: 0.1 for c in ["NORM", "MI", "STTC", "CD", "HYP"]}, "positive": [], "pred": "NORM",
           "contrast": "MI", "true_labels": [], "cells": [], "sex": None, "age": None,
           "ref": {"leads": {"aVR": {"t_cat": "inverted"}, "V1": {"t_cat": "upright"}}}, "ours": {"leads": {}}}
    cs = [judge_claim(c, ctx) for c in split_claims("Lead aVR: ST(J+60) -0.013 mV, R 0.05 mV; T wave inverted.")]
    t = [a for c in cs for a in c.assertions if a.get("kind") == "t_inversion"]
    assert t and t[0]["leads"] == ["aVR"] and t[0]["ref"] == "supported"
