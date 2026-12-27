"""Tests for src_ecg_1d/segments/delineation.py and the evidence rewiring."""

import numpy as np
import pytest

from src_ecg_1d.segments.delineation import (FIDUCIALS, L_P, L_PR, L_QRS, L_ST, L_T, L_TP, SEGMENT_NAMES,
                                             aggregate_by_segment, apply_rules, assess_quality, build_mask,
                                             choose_qrs, delineate, majority_label)

NAN = np.nan


def _fid(beats):
    """beats: list of dicts (100 Hz samples) -> fiducial dict of arrays."""
    return {k: np.array([b.get(k, NAN) for b in beats], dtype=float) for k in FIDUCIALS}


# ---------------------------------------------------------------- aggregate

def test_aggregate_by_segment_known_answer():
    mask = np.array([L_TP, L_P, L_P, L_QRS, L_QRS, L_ST, L_T, L_T])
    dig = np.array([[0, 1, 2, 3, -4, 0, 1, 1],
                    [1, 0, 0, -1, -1, 2, 0, -2]], dtype=float)
    agg = aggregate_by_segment(dig, mask)
    k = {n: i for i, n in enumerate(SEGMENT_NAMES)}
    # lead 0: P = 1+2, QRS = 3-4, ST = 0, T = 1+1, TP = 0
    assert agg["signed"][0, k["P"]] == 3 and agg["signed"][0, k["QRS"]] == -1
    assert agg["abs"][0, k["QRS"]] == 7 and agg["abs"][0, k["T"]] == 2
    # lead 1: TP = 1, QRS = -2 (abs 2), ST = 2, T = -2 (abs 2)
    assert agg["signed"][1, k["TP/baseline"]] == 1 and agg["signed"][1, k["T"]] == -2
    assert agg["abs"][1, k["PR"]] == 0
    total = np.abs(dig).sum()                                  # 12 + 7 = 19
    np.testing.assert_allclose(agg["share"], agg["abs"] / total)
    assert agg["share"].sum() == pytest.approx(1.0)
    assert agg["share"][0, k["QRS"]] == pytest.approx(7 / 19)
    np.testing.assert_array_equal(agg["n_samples"], [1, 2, 0, 2, 1, 2])
    np.testing.assert_allclose(agg["signed"].sum(1), dig.sum(1))   # nothing lost


def test_aggregate_by_segment_zero_and_shape_check():
    mask = np.zeros(5, dtype=int)
    assert aggregate_by_segment(np.zeros((12, 5)), mask)["share"].sum() == 0
    with pytest.raises(ValueError):
        aggregate_by_segment(np.zeros((12, 6)), mask)


# ---------------------------------------------------------------- rules + mask

def _complete_beat(r):
    return {"p_on": r - 18, "p_off": r - 10, "qrs_on": r - 4, "r": r, "qrs_off": r + 5,
            "t_on": r + 15, "t_peak": r + 22, "t_off": r + 30}


def test_mask_complete_beats_and_coverage():
    T = 300
    fid = _fid([_complete_beat(r) for r in (50, 130, 210)])
    b, flags = apply_rules(fid, T)
    assert not any(f.any() for f in flags.values())
    mask = build_mask(b, T)
    assert mask.shape == (T,) and set(np.unique(mask)) <= set(range(len(SEGMENT_NAMES)))
    # beat at r=50: P [32,40) PR [40,46) QRS [46,55) ST [55,65) T [65,80) then TP
    assert (mask[32:40] == L_P).all() and (mask[40:46] == L_PR).all()
    assert (mask[46:55] == L_QRS).all() and (mask[55:65] == L_ST).all()
    assert (mask[65:80] == L_T).all() and (mask[80:112] == L_TP).all()
    assert (mask[:32] == L_TP).all()


def test_fallback_missing_t_onset_uses_j_plus_80ms_clipped_at_t_peak():
    T = 400
    beats = [_complete_beat(r) for r in (50, 150, 250)]
    beats[0]["t_on"] = NAN                       # T peak at J+17 -> ST = J .. J+8 (80 ms)
    beats[1]["t_on"] = NAN
    beats[1]["t_peak"] = beats[1]["qrs_off"] + 5   # T peak before J+80 -> clip at T peak
    beats[2]["t_on"] = beats[2]["t_peak"] = NAN    # no T anchor at all
    b, flags = apply_rules(_fid(beats), T)
    i = {k: n for n, k in enumerate(FIDUCIALS)}
    assert flags["t_on_from_j80"].tolist() == [True, True, True]
    assert flags["no_t_anchor"].tolist() == [False, False, True]
    assert b[0, i["t_on"]] == beats[0]["qrs_off"] + 8
    assert b[1, i["t_on"]] == beats[1]["t_peak"]
    assert b[2, i["t_on"]] == beats[2]["qrs_off"] + 8
    mask = build_mask(b, T)
    j0 = int(beats[0]["qrs_off"])
    assert (mask[j0:j0 + 8] == L_ST).all() and mask[j0 + 8] == L_T
    # 1 of 3 beats without a T anchor = 33% > 30% -> partial
    q, reasons = assess_quality(_fid(beats), flags)
    assert q == "partial" and "T onset and T peak" in reasons[0]


def test_fallbacks_qrs_t_offset_p_and_quality():
    T = 400
    beats = [_complete_beat(r) for r in (50, 150, 250, 350)]
    beats[0]["qrs_on"] = NAN                     # -> R - 50 ms
    beats[1]["qrs_off"] = NAN                    # -> R + 60 ms
    beats[2]["t_off"] = NAN                      # -> T peak + 80 ms
    beats[3]["p_on"] = NAN                       # -> no P label, PR still from P offset
    b, flags = apply_rules(_fid(beats), T)
    i = {k: n for n, k in enumerate(FIDUCIALS)}
    assert b[0, i["qrs_on"]] == 45 and flags["qrs_on_from_r"][0]
    assert b[1, i["qrs_off"]] == 156 and flags["qrs_off_from_r"][1]
    assert b[2, i["t_off"]] == beats[2]["t_peak"] + 8 and flags["t_off_fallback"][2]
    assert flags["no_p"].tolist() == [False, False, False, True]
    mask = build_mask(b, T)
    assert not (mask[332:340] == L_P).any() and (mask[340:346] == L_PR).all()
    assert assess_quality(_fid(beats), flags)[0] == "ok"      # 1/4 = 25% per rule, not > 30%
    assert assess_quality(_fid(beats[:2]), flags)[0] == "failed"


def test_validation_drops_out_of_order_points():
    beat = _complete_beat(100)
    beat["t_on"] = beat["qrs_off"] - 2            # T onset inside QRS -> discarded -> fallback
    beat["p_off"] = beat["p_on"] - 1              # P offset before P onset -> P dropped
    b, flags = apply_rules(_fid([beat]), 300)
    assert flags["t_on_from_j80"][0] and flags["no_p"][0]


def test_next_beat_p_wave_is_not_overwritten():
    beats = [_complete_beat(50), _complete_beat(130)]
    beats[0]["t_off"] = 120                       # runs past next P onset (112)
    mask = build_mask(apply_rules(_fid(beats), 300)[0], 300)
    assert (mask[112:120] == L_P).all()


def test_choose_qrs_prefers_q_peak_within_window():
    fid = {k: np.array([NAN, NAN]) for k in ("p_on", "p_off", "t_on", "t_peak", "t_off")}
    fid.update(r=np.array([100.0, 300.0]), q_peak=np.array([97.0, 250.0]), r_on=np.array([80.0, 292.0]),
               r_off=np.array([140.0, 306.0]), s_peak=np.array([104.0, NAN]))
    out = choose_qrs(fid)
    # beat 0: Q peak in window; R offset 40 samples after R (> 120 ms) -> S peak
    # beat 1: Q peak 50 samples early (out of window) -> R onset
    np.testing.assert_array_equal(out["qrs_on"], [97, 292])
    np.testing.assert_array_equal(out["qrs_off"], [104, 306])


def test_majority_label():
    m = np.array([L_QRS, L_QRS, L_ST, L_ST, L_ST, L_T])
    assert majority_label(m, 0, 6) == L_ST
    assert majority_label(m, 0, 4) == L_QRS      # tie -> lower label id
    assert majority_label(m, 3, 3) == L_TP


def test_delineate_simulated_ecg_covers_every_timestep():
    nk = pytest.importorskip("neurokit2")
    x = nk.ecg_simulate(duration=10, sampling_rate=100, heart_rate=70, random_state=0)
    d = delineate(x, 100, T=1000)
    assert d.quality in ("ok", "partial") and d.stats["n_beats"] >= 8
    assert d.mask.shape == (1000,) and d.mask.dtype == np.int8
    assert set(np.unique(d.mask)) <= set(range(len(SEGMENT_NAMES)))
    assert {L_QRS, L_ST, L_T} <= set(np.unique(d.mask))


def test_delineate_flat_signal_fails_cleanly():
    d = delineate(np.zeros(1000), 100, T=1000)
    assert d.quality == "failed" and (d.mask == L_TP).all()


def test_neurokit_exception_gives_failed_record_with_full_stats(monkeypatch, tmp_path):
    import src_ecg_1d.segments.delineation as dl
    def boom(*a, **k):
        raise ValueError("cannot convert float NaN to integer")
    monkeypatch.setattr(dl, "fiducials_100", boom)
    d = dl.delineate(np.random.default_rng(0).normal(size=1000), 100, T=1000, ecg_id=7)
    assert d.quality == "failed" and "neurokit error" in d.quality_reasons[0]
    assert set(d.stats["label_fractions"]) == set(SEGMENT_NAMES)
    assert "frac_t_on_from_j80" in d.stats and len(d.boundaries) == 0
    path = str(tmp_path / "7.npz")
    dl._save(d, path)
    back = dl._load(path)
    assert back.quality == "failed" and back.stats.keys() == d.stats.keys()


# ---------------------------------------------------------------- evidence

def test_extract_evidence_uses_mask_majority_and_unknown_without_mask():
    from src_ecg_1d.contrastive.evidence import extract_evidence
    T = 200
    dig = np.zeros((12, T))
    dig[1] = 1e-3                                 # keeps lead II's 85th-percentile threshold > 0
    dig[1, 60:70] = 5.0                           # one strong window in lead II
    mask = np.zeros(T, dtype=np.int8)
    mask[55:66] = L_ST
    mask[66:80] = L_T
    items = extract_evidence(dig, segment_mask=mask)
    top = items[0]
    assert (top.lead_name, top.start_timestep, top.end_timestep) == ("II", 60, 70)
    assert top.morphology_region == "ST-segment" and top.region_fraction == pytest.approx(0.6)
    assert extract_evidence(dig)[0].morphology_region == "unknown"
    with pytest.warns(DeprecationWarning):
        legacy = extract_evidence(dig, use_legacy_heuristic=True)
    assert legacy[0].morphology_region == "U-wave/baseline"   # midpoint 65 -> 0.65 s into the "1-s cycle"
