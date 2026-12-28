# tests/test_rag_evidence.py
#
# Signed cell evidence, contrast rule, measured features, prompt builder,
# parser and verification checks 3/4 on synthetic inputs (CPU, no data, no API).

import numpy as np
import pytest

from configs.config_1d import CLASS_NAMES, CONFUSABLE_CLASS, LEAD_NAMES

QRS, ST, T_, UNK = 3, 4, 5, 6


def make_evidence(net_negative=False, failed=False, probs=(0.15, 0.80, 0.20, 0.10, 0.02)):
    """12 x 100 ΔIG with known cell sums. Cell mask: 0-19 TP, 20-39 QRS, 40-59 ST, 60-79 T, 80-99 unknown."""
    from src_ecg_1d.contrastive.evidence import extract_cell_evidence
    T = 100
    cm = np.repeat(np.array([0, QRS, ST, T_, UNK], np.int8), 20)
    d = np.zeros((12, T))
    v2, ii, v5 = LEAD_NAMES.index("V2"), LEAD_NAMES.index("II"), LEAD_NAMES.index("V5")
    d[v2, 20:40] = 0.30 / 20          # V2 QRS +0.30
    d[v2, 80:100] = 0.10 / 20         # V2 unknown +0.10
    d[ii, 60:80] = -0.20 / 20         # II T -0.20
    d[v5, 40:60] = -0.05 / 20         # V5 ST -0.05
    d[0, 0:20] = 0.004 / 20           # lead I TP: below the 1% floor
    if net_negative:
        d[ii, 60:80] = -0.60 / 20
    x = np.random.default_rng(0).normal(size=(12, T))
    return extract_cell_evidence(d, x, None if failed else cm, "failed" if failed else "ok", list(probs),
                                 pred_class=1, contrast_class=0, contrast_source="runner_up", runner_up_class=0,
                                 positive_labels=["MI"], ecg_id=1)


def test_confusable_map_matches_preregistered_protocol():
    from src_ecg_1d.evaluation.faithfulness import CONFUSABLE
    assert CONFUSABLE_CLASS == CONFUSABLE


def test_choose_contrast_runner_up_or_confusable():
    from src_ecg_1d.contrastive.evidence import choose_contrast
    p = [0.9, 0.15, 0.05, 0.02, 0.01]
    assert choose_contrast(p, 0, 1) == (1, "runner_up")
    p = [0.9, 0.05, 0.08, 0.02, 0.01]                  # runner-up STTC 0.08 < 0.1 -> confusable of NORM = MI
    assert choose_contrast(p, 0, 2) == (CLASS_NAMES.index("MI"), "confusable")


def test_cell_evidence_signed_shares_and_selection():
    ev = make_evidence()
    tot = 0.30 + 0.10 + 0.20 + 0.05 + 0.004
    assert ev.cell("V2", "QRS").signed_share == pytest.approx(0.30 / tot)
    assert ev.total_net_share == pytest.approx((0.30 + 0.10 - 0.20 - 0.05 + 0.004) / tot)
    assert [c.name() for c in ev.supporting][0] == "V2 QRS"
    unk = ev.supporting[1]
    assert unk.lead == "V2" and unk.segment is None and "undelineated" in unk.region_label
    assert [(c.lead, c.segment) for c in ev.opposing] == [("II", "T"), ("V5", "ST")]
    assert ev.n_supporting == 2 and ev.flags == []          # lead I TP (0.6%) is below the floor
    assert sum(c.abs_share for c in ev.cells) == pytest.approx(1.0)
    assert sum(c.amp_share for c in ev.cells) == pytest.approx(1.0)


def test_negative_total_and_failed_delineation_flags():
    ev = make_evidence(net_negative=True)
    assert ev.total_net_share < 0 and "negative_total" in ev.flags and ev.weak
    evf = make_evidence(failed=True)
    assert evf.granularity == "lead" and "failed_delineation" in evf.flags
    assert all(c.segment is None for c in evf.cells) and len(evf.cells) == 12
    low = make_evidence(probs=(0.05, 0.80, 0.20, 0.10, 0.02))
    assert "low_probability_contrast" in low.flags          # NORM contrast at 0.05


def test_record_query_is_contrast_phrased():
    from src_ecg_1d.contrastive.evidence import record_evidence_query
    q = record_evidence_query(make_evidence())
    assert q.startswith("MI (myocardial infarction) versus NORM")
    assert "Towards MI over NORM: QRS complex in V2" in q and "Towards NORM over MI: T wave in II" in q


# ------------------------------------------------------------ features

def _synthetic_delineation(quality="ok"):
    from src_ecg_1d.segments.delineation import Delineation, FIDUCIALS
    # 4 beats, 100 Hz: p_on, p_off, qrs_on, r, qrs_off, t_on, t_peak, t_off
    rows = []
    for k in range(4):
        o = 50 + 200 * k
        rows.append([o, o + 8, o + 12, o + 16, o + 20, o + 30, o + 40, o + 50])
    b = np.array(rows, float)
    n = len(b)
    flags = {k: np.zeros(n, bool) for k in ("qrs_on_from_r", "qrs_off_from_r", "t_on_from_j80", "t_off_fallback",
                                            "no_p", "no_t_anchor")}
    return Delineation(1, 100, quality, [], np.zeros(1000, np.int8), {}, b, flags, {})


def test_measured_features_on_synthetic_beats():
    from src_ecg_1d.segments.features import measure_features
    d = _synthetic_delineation()
    x = np.zeros((12, 1000))
    v2, v5, v1 = LEAD_NAMES.index("V2"), LEAD_NAMES.index("V5"), LEAD_NAMES.index("V1")
    for b in d.boundaries.astype(int):
        p_off, qrs_on, r, qrs_off, t_on, t_off = b[1], b[2], b[3], b[4], b[5], b[7]
        x[:, p_off:qrs_on] = 0.0                      # PR baseline 0
        x[v2, qrs_off:t_on] = 0.25                    # ST elevated 0.25 mV in V2
        x[v5, qrs_off:t_on] = -0.10                   # ST depressed in V5
        x[v5, r] = 2.0                                # R 2.0 mV in V5
        x[v1, r + 2] = -2.0                           # S 2.0 mV in V1
        x[v5, t_on:t_off] = -0.3                      # inverted T in V5
        x[v2, t_on:t_off] = 0.4                       # upright T in V2
    f = measure_features(x, d, sex="male", age=60)
    lv2, lv5 = f.lead("V2"), f.lead("V5")
    assert lv2.st_j60_mv == pytest.approx(0.25) and lv2.st_status == "elevated"     # >= 0.20 (men >= 40, V2)
    assert lv5.st_status == "depressed" and lv5.t_polarity == "inverted" and lv2.t_polarity == "upright"
    assert lv5.r_amp_mv == pytest.approx(2.0) and f.lead("V1").s_amp_mv == pytest.approx(2.0)
    assert f.sokolow_lyon_mv == pytest.approx(4.0) and f.sokolow_lyon_met
    assert not lv2.uncertain
    f2 = measure_features(x, d, sex="female", age=60)
    assert f2.lead("V2").st_elevation_threshold_mv == 0.15
    assert all(l.uncertain for l in measure_features(x, _synthetic_delineation("partial")).leads)
    assert measure_features(x, _synthetic_delineation("failed")) is None


def _beats_500(qrs_ms=100, n=6, fs=500):
    """12-lead 500 Hz record with triangular QRS complexes and its 100 Hz delineation."""
    from src_ecg_1d.segments.delineation import Delineation
    T = 10 * fs
    rows = []
    for k in range(n):
        o = 50 + 150 * k                               # 100 Hz indices
        half = qrs_ms // 20                            # 100 Hz samples on each side of R
        rows.append([o, o + 8, o + 12, o + 12 + half, o + 12 + 2 * half, o + 30, o + 40, o + 50])
    b = np.array(rows, float)
    flags = {k: np.zeros(n, bool) for k in ("qrs_on_from_r", "qrs_off_from_r", "t_on_from_j80", "t_off_fallback")}
    return Delineation(1, 100, "ok", [], np.zeros(1000, np.int8), {}, b, flags, {}), np.zeros((12, T))


def _tri(x, lead, on, off, peak):
    m = (on + off) // 2
    x[lead, on:m] = np.linspace(0, peak, m - on)
    x[lead, m:off] = np.linspace(peak, 0, off - m)


def test_qs_complex_is_measured_as_s_depth_and_qrs_duration_from_all_leads():
    """Record 2727 bug: a QS complex in V1 was read as S = 0 (S was searched only after
    the R maximum). The deepest negative deflection counts (as in 12SL Max_S)."""
    from src_ecg_1d.segments.features import measure_features
    d, xh = _beats_500(qrs_ms=100)
    for b in d.boundaries.astype(int) * 5:
        on, off = b[2], b[4]
        for l in range(12):
            _tri(xh, l, on, off, 1.0)                  # upright QRS in every lead (100 ms)
        _tri(xh, LEAD_NAMES.index("V1"), on, off, -0.6)   # V1: QS, 0.6 mV deep
        xh[LEAD_NAMES.index("V1"), off - 3:off] += 0.02   # small positive notch at the end
        _tri(xh, LEAD_NAMES.index("V5"), on, off, 3.0)
    f = measure_features(np.zeros((12, 1000)), d, "male", 64, x_hr=xh)
    assert f.signal_fs == 500
    assert f.lead("V1").s_amp_mv == pytest.approx(0.6, abs=0.02)
    assert f.sokolow_lyon_mv == pytest.approx(3.6, abs=0.05) and f.sokolow_lyon_met
    # 20 ms smoothing widens a QRS with abrupt (non-tapering) edges by up to ~20 ms; on real
    # fold-9 records the median bias is -4 to -6 ms (results_term/features/validation.md)
    assert 90 <= f.qrs_duration_ms <= 120


def test_cut_off_wave_is_not_measurable_not_zero():
    from src_ecg_1d.segments.features import _extreme
    sig = np.r_[np.zeros(10), -np.linspace(0, 1, 10), -np.ones(3) * 1.2]
    assert _extreme(sig, 10, 20, "neg") is None            # still descending past the window end
    assert _extreme(sig, 0, 23, "neg") == pytest.approx(1.2)
    assert _extreme(np.zeros(20), 5, 15, "neg") == 0.0       # no negative deflection: a measured 0


# ------------------------------------------------------------ prompt / parser / checks

class _RR:
    query_text, textbook_results, case_results = "q", [], []


def _features_with_v2_elevation():
    from src_ecg_1d.segments.features import measure_features
    d = _synthetic_delineation()
    x = np.zeros((12, 1000))
    for b in d.boundaries.astype(int):
        x[LEAD_NAMES.index("V2"), b[4]:b[5]] = 0.25
    return measure_features(x, d, "male", 60)


def _prompt(ev, features=None, use_features=True):
    from src_ecg_1d.generation.prompt_builder import PromptBuilder
    pb = PromptBuilder.__new__(PromptBuilder)
    pb.system_prompt = "sys"
    thr = {c: 0.5 for c in CLASS_NAMES}
    return pb.build(ev, _RR(), thr, features, use_features)


def test_prompt_blocks_tags_and_negative_total_instruction():
    sp = _prompt(make_evidence(), _features_with_v2_elevation())
    u = sp.user_prompt
    assert "[E1] Lead V2, QRS complex: signed share +" in u and "pushed the model towards MI over NORM" in u
    assert "NOT a waveform segment" in u                   # the unknown cell
    assert sp.tag_registry["E3"].metadata["role"] == "opposing"
    assert "[M1]" in u and "BLOCK 3" in u
    assert "THIS RECORD: the total net" not in u
    neg = _prompt(make_evidence(net_negative=True)).user_prompt
    assert "THIS RECORD: the total net" in neg and "Do not invent supporting evidence" in neg
    nof = _prompt(make_evidence(), use_features=False).user_prompt
    assert "BLOCK 3" not in nof and "do not state any waveform finding" in nof


def test_parser_keeps_decimals_and_skips_headings():
    from src_ecg_1d.generation.parser import parse_llm_response
    txt = ("## Summary\nThe QRS in V2 (share +0.064) pushed the model towards MI over NORM [E1]. "
           "The T wave in II pushed the model towards NORM over MI. [E3]\n**Limitations:**\nBegin.")
    p = parse_llm_response(txt)
    assert p.headings == ["## Summary", "**Limitations:**"]
    assert p.claims[0].claim_text.startswith("The QRS in V2 (share +0.064)") and p.claims[0].tag_ids == ["E1"]
    assert p.claims[1].tag_ids == ["E3"]                     # tag after the full stop is attached
    assert len(p.claims) == 3


def test_claim_semantics():
    from src_ecg_1d.verification.claim_semantics import (extract_direction, extract_findings, extract_leads,
                                                         extract_segments)
    assert extract_leads("ST segment in V1–V3 and aVL") == {"V1", "V2", "V3", "aVL"}
    assert extract_leads("I think the QRS") == set() and "I" in extract_leads("leads I, II")
    assert extract_segments("STTC with ST/T change") == set()
    assert extract_segments("the ST segment and T wave") == {"ST", "T"}
    assert extract_direction("pushed the model towards MI over NORM", "MI", "NORM") == "supports"
    assert extract_direction("pushed the model towards NORM over MI", "MI", "NORM") == "opposes"
    f = extract_findings("There is no ST elevation in V2, but T-wave inversion in V5.")
    assert [(x.kind, x.negated) for x in f] == [("st_elevation", True), ("t_inversion", False)]


def _verify(text, ev=None, features=None):
    from src_ecg_1d.generation.parser import parse_llm_response
    from src_ecg_1d.verification.check_attribution_crosscheck import check_attribution_crosscheck
    from src_ecg_1d.verification.check_semantic_consistency import check_semantic_consistency
    ev = ev or make_evidence()
    sp = _prompt(ev, features)
    c = parse_llm_response(text).claims[0]
    return (check_semantic_consistency(c, sp.tag_registry, ev, None).status.value,
            check_attribution_crosscheck(c, sp.tag_registry, ev).status.value)


def test_checks_3_and_4_use_signed_evidence():
    ok = _verify("The QRS complex in V2 pushed the model towards MI over NORM [E1].")
    assert ok == ("pass", "pass")
    # opposing cell cited for a supporting claim: check 3 fails; II T has a negative share: check 4 fails
    assert _verify("The T wave in II pushed the model towards MI over NORM [E3].") == ("fail", "fail")
    # correct opposing claim
    assert _verify("The T wave in II pushed the model towards NORM over MI [E3].") == ("pass", "pass")
    # segment named for an undelineated cell
    assert _verify("The ST segment in V2 pushed the model towards MI over NORM [E2].")[0] == "fail"
    # lead I TP is positive but below the floor, not a listed supporting cell -> check 4 fails
    assert _verify("The TP segment in lead I pushed the model towards MI over NORM [E1].")[1] == "fail"
    # waveform finding without a measured feature
    assert _verify("There is ST elevation in V2 [E1].")[0] == "fail"


def test_waveform_finding_needs_measured_value():
    f = _features_with_v2_elevation()
    m_v2 = "M" + str(2 + LEAD_NAMES.index("V2"))
    m_v5 = "M" + str(2 + LEAD_NAMES.index("V5"))
    assert _verify(f"ST elevation is measured in V2 [{m_v2}].", features=f)[0] == "pass"
    assert _verify(f"ST elevation is measured in V5 [{m_v5}].", features=f)[0] == "fail"
    assert _verify(f"There is no ST elevation in V5 [{m_v5}].", features=f)[0] == "pass"
    assert _verify("Q waves were not measured [M1].", features=f)[0] == "pass"
    assert _verify("Pathological Q waves are present in V2 [M1].", features=f)[0] == "fail"


def test_regressions_from_first_gemini_run():
    """False positives seen in results_term/rag_dev (first run, 2026-12-27)."""
    from src_ecg_1d.generation.parser import extract_tag_ids, parse_llm_response
    from src_ecg_1d.verification.claim_semantics import extract_cells, extract_findings
    # net-direction claims citing only the status tag E0 are checked against the total's sign
    assert _verify("The net evidence pushed the model towards MI over NORM [E0].")[0] == "pass"
    assert _verify("The net evidence pushed the model towards NORM over MI [E0].")[0] == "fail"
    neg = make_evidence(net_negative=True)
    assert _verify("Overall the attributed regions pushed towards NORM over MI [E0].", ev=neg)[0] == "pass"
    # tag ranges are expanded
    assert extract_tag_ids("x [M2-M4] and [C1–C3, T2]") == ["M2", "M3", "M4", "C1", "C2", "C3", "T2"]
    # the response's section headings are not claims
    p = parse_llm_response("Attribution evidence: what pushed the model towards MI over NORM\n\n"
                           "The QRS complex in V2 pushed the model towards MI over NORM [E1].")
    assert len(p.claims) == 1 and not p.untagged_sentences
    # lead/segment pairing by proximity, not the cartesian product
    pairs, _, _ = extract_cells("The lead II QRS complex, lead V6 QRS complex and lead aVR T wave pushed")
    assert pairs == {("II", "QRS"), ("V6", "QRS"), ("aVR", "T")}
    # post-posed negation and clause-scoped leads
    assert extract_findings("Voltage criteria for hypertrophy are not met")[0].negated
    f = extract_findings("T waves are flat in lead I and lead V1, while remaining upright in leads II, III")[0]
    assert f.kind == "t_flat" and f.leads == {"I", "V1"}


def test_direction_ignores_cell_counts():
    from src_ecg_1d.verification.claim_semantics import extract_direction as d
    s = "only 3 cells supporting STTC over CD, meaning the regions mainly argue for CD, not for STTC"
    assert d(s, "STTC", "CD") == "opposes"
    assert d("9 cells supporting HYP over STTC and no cells meeting the threshold to support STTC over HYP",
             "HYP", "STTC") is None
    assert d("The QRS in V2 pushed the model towards MI over NORM", "MI", "NORM") == "supports"
