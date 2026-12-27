"""Tests for src_ecg_1d/evaluation/faithfulness.py and the subset rule of scripts/run_faithfulness.py."""

import numpy as np
import torch

from src_ecg_1d.evaluation import faithfulness as F
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.segments.delineation import FIDUCIALS, L_QRS, L_T, L_TP, apply_rules, build_mask


def _beats(rs):
    """Simple beats around R peaks (100 Hz samples)."""
    rows = [{"p_on": r - 20, "p_off": r - 12, "qrs_on": r - 5, "r": r, "qrs_off": r + 5, "t_on": r + 15,
             "t_peak": r + 25, "t_off": r + 35} for r in rs]
    return {k: np.array([b[k] for b in rows], float) for k in FIDUCIALS}


def test_cell_mask_unknown_edges_and_gaps():
    T = 400
    # beats every 80 samples, then a missed beat (gap of 240 > 2 x median RR)
    fid = _beats([40, 120, 200, 380])     # RR 80, 80, 180 (> 2 x 80)
    b, _ = apply_rules(fid, T)
    mask = build_mask(b, T)
    cm = F.cell_mask(mask, b)
    assert set(np.unique(cm)) <= set(range(F.N_TYPES))
    assert (cm[:20] == F.L_UNKNOWN).all()                     # before the first beat's P onset (40 - 20)
    assert (cm[75:120 - 20] == L_TP).all()                    # T offset 75 .. next P onset 100: true TP
    assert (cm[235:360] == F.L_UNKNOWN).all()                 # gap with RR 180 > 2 x 80: unknown
    assert (cm[380 + 35:] == F.L_UNKNOWN).all()               # after the last T offset
    assert (cm[cm != F.L_UNKNOWN] == mask[cm != F.L_UNKNOWN]).all()  # only label-0 samples change
    assert ((cm == F.L_UNKNOWN) <= (mask == L_TP)).all()


def test_cell_sums_known_answer():
    cm = np.array([0, 3, 3, 4, 6, 6])
    a = np.array([[1, 2, -1, 4, 5, -5], [0, 0, 1, 0, 0, 1]], float)
    s = F.cell_sums(a, cm)
    assert s.shape == (2, 7)
    assert s[0, 0] == 1 and s[0, 3] == 1 and s[0, 4] == 4 and s[0, 6] == 0
    assert s[1, 3] == 1 and s[1, 6] == 1


def test_curve_inputs_endpoints_and_steps():
    T = 6
    x = torch.arange(12 * T, dtype=torch.float32).reshape(12, T)
    repl = torch.full_like(x, -1.0)
    cm = np.array([0, 0, 3, 3, 5, 5])
    masks = torch.zeros(12 * 7, 12, T, dtype=torch.bool)
    for t in range(7):
        for lead in range(12):
            masks[lead * 7 + t, lead] = torch.as_tensor(cm == t)
    valid = np.broadcast_to(F.type_sizes(cm) > 0, (12, 7))
    order = F.cell_order(np.random.default_rng(0).random((12, 7)), valid)
    assert len(order) == 36
    d = F.curve_inputs(x, repl, masks, order, "deletion")
    i = F.curve_inputs(x, repl, masks, order, "insertion")
    assert torch.equal(d[0], x) and torch.equal(d[-1], repl)
    assert torch.equal(i[0], repl) and torch.equal(i[-1], x)
    # step 1 changes exactly the first cell (2 samples)
    assert int((d[1] != x).sum()) == 2


def test_cell_order_highest_first():
    s = np.zeros((12, 7)); s[3, 4] = 5; s[0, 0] = 2; s[11, 6] = -3
    valid = np.ones((12, 7), bool)
    o = F.cell_order(s, valid)
    assert o[0] == 3 * 7 + 4 and o[1] == 0 and o[-1] == 11 * 7 + 6


def test_curve_auc_trapezoid():
    x = np.array([0, 0.5, 1.0]); y = np.array([1.0, 1.0, 0.0])
    assert abs(F.curve_auc(x, y) - 0.75) < 1e-12


def test_randomized_models_cascade_is_cumulative():
    torch.manual_seed(0)
    m = ECGClassifier1D(num_classes=5).eval()
    ref = {k: v.clone() for k, v in m.state_dict().items()}
    stages = [(name, {k: v.clone() for k, v in mm.state_dict().items()}) for name, mm in F.randomized_models(m)]
    assert [s[0] for s in stages] == F.CASCADE
    # original model untouched
    assert all(torch.equal(ref[k], v) for k, v in m.state_dict().items())
    for k, (name, sd) in enumerate(stages):
        done = F.CASCADE[:k + 1]
        for key, v in sd.items():
            if key.endswith("num_batches_tracked") or not v.is_floating_point():
                continue
            in_done = any(key.startswith(p + ".") for p in done)
            if not in_done:
                assert torch.equal(v, ref[key]), f"stage {name}: {key} changed but should not"
        # the head's Linear weight is re-initialised from stage 1 on
        assert not torch.equal(sd["classifier.1.weight"], ref["classifier.1.weight"])
    assert not torch.equal(stages[-1][1]["backbone.stage1.conv.weight"], ref["backbone.stage1.conv.weight"])


def test_noise_snr():
    x = np.sin(np.linspace(0, 60, 1000))[None].repeat(12, 0).astype(np.float32)
    xn = F.add_noise(x, 10.0, np.random.default_rng(0))
    snr = 10 * np.log10(x.var(1) / (xn - x).var(1))
    assert np.allclose(snr, 10.0, atol=0.6)


def test_blur_keeps_mean_and_smooths():
    x = np.random.default_rng(0).standard_normal((12, 1000)).astype(np.float32)
    b = F.blurred(x)
    assert b.shape == x.shape and np.allclose(b.mean(1), x.mean(1), atol=0.02)
    assert b.std() < 0.3 * x.std()


def test_stratified_bootstrap_ci_covers_mean():
    v = np.random.default_rng(1).normal(2.0, 1.0, 200)
    st = np.repeat([0, 1], 100)
    r = F.stratified_bootstrap(v, st, n_boot=500)
    assert r["lo"] < v.mean() < r["hi"] and r["n"] == 200


def test_select_subset_equal_allocation_with_deficit():
    from scripts.run_faithfulness import select_subset
    ids = np.arange(1000, 1100)
    pred = np.array([0] * 40 + [1] * 30 + [2] * 20 + [3] * 7 + [4] * 3)
    eligible = np.ones(100, bool); eligible[0] = False
    chosen, quota = select_subset(ids, pred, eligible, 50, seed=0)
    assert len(chosen) == 50 and len(set(chosen)) == 50
    assert quota[4] == 3 and quota[3] == 7          # all they have
    assert sum(quota.values()) == 50
    assert 0 not in chosen                            # ineligible never chosen
    again, _ = select_subset(ids, pred, eligible, 50, seed=0)
    assert again == chosen
