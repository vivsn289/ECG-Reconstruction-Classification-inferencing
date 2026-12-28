# tests/test_rag_v3.py
#
# rag_dev_v3 changes (CPU, synthetic, no data, no API): multi-label framing,
# meta claims, the lead-aggregation fix in check 4, evidence-only case text,
# and Block 3 listing only measured features.

import numpy as np
import pytest

from configs.config_1d import CLASS_NAMES, LEAD_NAMES
from tests.test_rag_evidence import QRS, ST, T_, UNK, _RR, make_evidence


def _prompt(ev, features=None, thr=0.5):
    from src_ecg_1d.generation.prompt_builder import PromptBuilder
    pb = PromptBuilder.__new__(PromptBuilder)
    pb.system_prompt = "sys"
    return pb.build(ev, _RR(), {c: thr for c in CLASS_NAMES}, features, True)


def _claim(text):
    from src_ecg_1d.generation.parser import parse_llm_response
    return parse_llm_response(text).claims[0]


def _check3(text, ev, sp):
    from src_ecg_1d.verification.check_semantic_consistency import check_semantic_consistency
    return check_semantic_consistency(_claim(text), sp.tag_registry, ev, None)


# ------------------------------------------------------------ 1. multi-label framing

def both_positive():
    return make_evidence(probs=(0.62, 0.80, 0.20, 0.10, 0.02))      # MI 0.80 and NORM 0.62 both >= 0.5


def test_block1_lists_positives_and_states_both_positive():
    ev = both_positive()
    u = _prompt(ev).user_prompt
    assert "Called POSITIVE at the validation-tuned thresholds" in u and "MI (0.80), NORM (0.62)" in u
    assert "both MI and NORM are called positive; the evidence describes what made MI score higher than NORM, " \
           "not why NORM was rejected." in u
    assert "rather than" not in u.split("## YOUR TASK")[1].split("Rules:")[0]
    one = _prompt(make_evidence()).user_prompt
    assert "both MI and NORM are called positive" not in one


def test_rejecting_a_positive_class_fails():
    ev = both_positive()
    sp = _prompt(ev)
    assert _check3("NORM was ruled out [P1].", ev, sp).status.value == "fail"
    assert _check3("The model predicted MI rather than NORM [P1].", ev, sp).status.value == "fail"
    assert _check3("The decision margin between MI and NORM is small [P1].", ev, sp).status.value == "fail"
    assert _check3("NORM was rejected.", ev, sp).status.value == "fail"                  # untagged too
    ok = ("Both MI and NORM are called positive; the evidence describes what made MI score higher than NORM, "
          "not why NORM was rejected [P1].")
    assert _check3(ok, ev, sp).status.value == "pass"
    assert _check3("The QRS complex in V2 pushed the model towards MI over NORM [E1].", ev, sp).status.value == "pass"
    # NORM not positive: the multi-label rule does not apply
    ev1 = make_evidence()
    assert _check3("NORM was ruled out [P1].", ev1, _prompt(ev1)).status.value == "pass"


def test_summary_framing_record_check():
    from src_ecg_1d.generation.parser import parse_llm_response
    from src_ecg_1d.verification.verifier import summary_framing
    ev = both_positive()
    sp = _prompt(ev)
    good = ("Called positive at the validation-tuned thresholds: MI (0.80), NORM (0.62) [P1]. The attribution "
            "evidence (ΔIG) explains why MI scored above NORM [P1]. Both MI and NORM are called positive; the evidence "
            "describes what made MI score higher than NORM, not why NORM was rejected [P1].")
    assert summary_framing(parse_llm_response(good), sp.tag_registry, ev)["ok"]
    bad = "The model predicted MI over NORM [P1]. The QRS in V2 pushed the model towards MI over NORM [E1]."
    r = summary_framing(parse_llm_response(bad), sp.tag_registry, ev)
    assert not r["ok"] and len(r["problems"]) == 3


# ------------------------------------------------------------ 3. meta claims

def test_meta_claims_are_classified_and_excluded():
    from src_ecg_1d.generation.parser import classify_claim as k
    assert k("Retrieved textbook passages describe general definitions of LBBB [T1, T3].", ["T1", "T3"])[0] == "meta"
    assert k("Similar training cases were predominantly labelled CD [C1, C2].", ["C1", "C2"])[0] == "meta"
    assert k("This explanation is based on attribution evidence.", [])[0] == "meta"
    assert k("Like this record, case C1 had its supporting cells in the V2 QRS complex [C1, E1].",
             ["C1", "E1"])[0] == "substantive"
    assert k("Case C2 shows the same leads (V2, V3) supporting the prediction as this record [C2].",
             ["C2"])[0] == "substantive"
    assert k("The QRS complex in V2 pushed the model towards MI over NORM [E1].", ["E1"])[0] == "substantive"


def test_verifier_counts_only_substantive_claims():
    from types import SimpleNamespace
    from src_ecg_1d.generation.parser import parse_llm_response
    from src_ecg_1d.verification.verifier import Verifier
    ev = make_evidence()
    sp = _prompt(ev)
    text = ("The QRS complex in V2 pushed the model towards MI over NORM [E1]. "
            "Retrieved textbook passages describe general definitions of LBBB [T1].")
    gen = SimpleNamespace(structured_prompt=sp, parsed_response=parse_llm_response(text))
    v = Verifier(embedder=object(), checks=("tag_completeness", "tag_validity", "attribution_crosscheck"))
    m = v.verify(gen, ev).aggregate_metrics
    assert m["total_claims"] == 1 and m["n_meta"] == 1 and m["n_substantive"] == 1


# ------------------------------------------------------------ 5. lead-aggregation bug (check 4)

def _evidence_lead_i():
    """Lead I QRS +0.20 (supporting) while QRS over all leads is negative (V5 QRS -0.40)."""
    from src_ecg_1d.contrastive.evidence import extract_cell_evidence
    cm = np.repeat(np.array([0, QRS, ST, T_, UNK], np.int8), 20)
    d = np.zeros((12, 100))
    d[LEAD_NAMES.index("I"), 20:40] = 0.20 / 20
    d[LEAD_NAMES.index("V5"), 20:40] = -0.40 / 20
    d[LEAD_NAMES.index("V2"), 60:80] = 0.30 / 20
    x = np.random.default_rng(0).normal(size=(12, 100))
    return extract_cell_evidence(d, x, cm, "ok", [0.15, 0.80, 0.20, 0.10, 0.02], pred_class=1, contrast_class=0,
                                 contrast_source="runner_up", runner_up_class=0, positive_labels=["MI"], ecg_id=2)


def test_claim_about_lead_i_is_checked_against_lead_i():
    """rag_dev_v2 record 3433: 'The QRS complex in Lead I pushed ... [E2]' was checked
    against QRS over all leads (wrong sign) because 'Lead I' was not read as a lead."""
    from src_ecg_1d.verification.check_attribution_crosscheck import check_attribution_crosscheck as c4
    from src_ecg_1d.verification.claim_semantics import extract_leads
    assert extract_leads("The QRS complex in Lead I pushed the model") == {"I"}
    ev = _evidence_lead_i()
    sp = _prompt(ev)
    tag = next(t for t, i in sp.tag_registry.items() if i.source_type == "cell" and i.metadata["cell"].lead == "I")
    r = c4(_claim(f"The QRS complex in Lead I pushed the model towards MI over NORM [{tag}]."), sp.tag_registry, ev)
    assert r.status.value == "pass" and list(r.details["regions"]) == ["I QRS"]
    # segment only, but citing lead I's cell: checked against that cell, not all leads
    r = c4(_claim(f"The QRS complex pushed the model towards MI over NORM [{tag}]."), sp.tag_registry, ev)
    assert r.status.value == "pass" and list(r.details["regions"]) == ["I QRS (cited)"]
    # segment only, no cited cell: all leads (negative here)
    r = c4(_claim("The QRS complex pushed the model towards MI over NORM [E0]."), sp.tag_registry, ev)
    assert r.status.value == "fail"


# ------------------------------------------------------------ 4. evidence-only case text

def test_case_text_has_no_class_names():
    from src_ecg_1d.retrieval.case_text import FORBIDDEN, case_evidence_text
    t = case_evidence_text(make_evidence())
    assert "Supporting cells: QRS complex in V2 (+" in t and "T wave in II (-" in t
    assert not FORBIDDEN.search(t) and "Measured features: not available." in t


# ------------------------------------------------------------ 2. Block 3 lists only measured features

def test_block3_omits_unmeasured_values():
    from tests.test_rag_evidence import _features_with_v2_elevation
    f = _features_with_v2_elevation()
    for lf in f.leads:
        if lf.lead == "V1":
            lf.s_amp_mv = None                     # not measurable
    f.sokolow_lyon_mv = f.sokolow_lyon_met = None
    u = _prompt(make_evidence(), f).user_prompt
    assert "n/a" not in u and "Sokolow" not in u.split("[M1]")[1].split("\n")[0]
    v1 = [l for l in u.splitlines() if l.startswith(f"[M{2 + LEAD_NAMES.index('V1')}]")][0]
    assert "Q/S" not in v1 and "R " in v1


# ---------------------------------------------------------------- verifier fixes developed on set A
# (results_term/rag_dev_v3/sets.json, set A) and the rag_dev_v2 debug outputs; never on set B.
def test_negation_after_the_noun_and_per_criterion_voltage():
    from src_ecg_1d.verification.claim_semantics import extract_findings as f
    (x,) = f("Sokolow-Lyon voltage (2.24 mV) and Cornell voltage (1.40 mV) criteria for hypertrophy were not met [M1].")
    assert x.kind == "lvh_voltage" and x.negated and x.criteria == {"sokolow", "cornell"}
    (x,) = f("The Sokolow-Lyon voltage criterion is not met [M1].")
    assert x.negated and x.criteria == {"sokolow"}
    (x,) = f("Voltage criteria for hypertrophy are met [M1].")
    assert not x.negated and x.criteria is None
    # negation does not jump over a different finding
    fs = {g.kind: g for g in f("ST elevation in V2 and Q waves are absent")}
    assert not fs["st_elevation"].negated


def test_finding_leads_are_scoped_by_polarity_words():
    from src_ecg_1d.verification.claim_semantics import extract_findings as f
    (x,) = f("The T wave is inverted in lead aVR [M5] and lead aVL [M6], upright in leads II [M3], III [M4], "
             "V1 [M8], and biphasic (marked UNCERTAIN) in lead I [M2].")
    assert x.kind == "t_inversion" and x.leads == {"aVR", "aVL"}


def test_strength_remarks_and_counts_state_no_direction():
    from src_ecg_1d.verification.claim_semantics import extract_direction as d, strength_remark
    s = "Attribution evidence towards STTC over MI is weak, with only 5 supporting cells and a net share of -0.017 [E0]."
    assert d(s, "STTC", "MI") is None and strength_remark(s, "STTC", "MI")
    assert d("Only 3 cells pushed the model towards STTC over HYP, indicating very weak supporting evidence for "
             "STTC over HYP [E0].", "STTC", "HYP") is None
    assert d("No individual cells reached the threshold to push the model towards STTC over HYP [E0].",
             "HYP", "STTC") is None
    # the strength part is skipped, the region part still states a direction
    assert d("Attribution evidence supporting STTC over HYP is weak and net negative, with the largest cell "
             "contributions pushing the model towards HYP over STTC [E0, E3].", "STTC", "HYP") == "opposes"


def test_listed_cells_keep_their_direction_and_mixed_sentences():
    from src_ecg_1d.verification.claim_semantics import extract_direction as d
    assert d("Supporting cells pushed the model towards MI over STTC in Lead V6, undelineated samples [E1].",
             "MI", "STTC") == "supports"
    assert d("The cells that pushed the model towards MI over NORM were Lead V4, QRS complex [E6].",
             "NORM", "MI") == "opposes"
    assert d("QRS complexes in limb leads pushed the model towards NORM over MI while anterior leads pushed "
             "towards MI [E1, E6].", "NORM", "MI") == "mixed"


def test_segment_binds_the_lead_list_after_it():
    from src_ecg_1d.verification.claim_semantics import extract_cells
    pairs, _, _ = extract_cells("attribution in the QRS complex of leads V1, V5, and I, alongside undelineated "
                                "samples in lead V6")
    assert pairs == {("V1", "QRS"), ("V5", "QRS"), ("I", "QRS"), ("V6", None)}
    pairs, _, _ = extract_cells("Lead aVR, QRS complex [E1], Lead V2, undelineated samples [E5]")
    assert pairs == {("aVR", "QRS"), ("V2", None)}


def test_method_remarks_state_no_finding():
    from src_ecg_1d.verification.claim_semantics import extract_findings as f, extract_leads
    fs = f("Measured features show a normal QRS duration and no hypertrophy voltage criteria [M1]; however, "
           "delineation rules note that wide QRS boundaries can sometimes be underestimated [M1].")
    assert [(x.kind, x.negated) for x in fs] == [("lvh_voltage", True)]
    assert extract_leads("Lead II delineation boundaries may underestimate wide QRS complexes [M1].") == set()
    # a measured value keeps it a finding
    assert [x.kind for x in f("QRS is prolonged at 151 ms, though boundaries may be underestimated [M1].")] \
        == ["qrs_prolonged"]


def test_list_header_line_is_not_a_claim():
    from src_ecg_1d.generation.parser import parse_llm_response
    r = parse_llm_response("Cells pushing the model towards MI over NORM:\n- Lead V2, QRS complex pushed the "
                           "model towards MI over NORM [E1].")
    assert [c.claim_text for c in r.claims] == ["Lead V2, QRS complex pushed the model towards MI over NORM [E1]."]


def test_stated_cell_counts():
    from src_ecg_1d.verification.claim_semantics import cell_counts
    assert cell_counts("only 5 supporting cells and three opposing cells") == [(5, "supporting"), (3, "opposing")]
