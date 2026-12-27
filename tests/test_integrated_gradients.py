# tests/test_integrated_gradients.py
#
# Correctness tests for the midpoint-rule Integrated Gradients.
#
# Completeness: sum(IG) = f(x) - f(baseline) for exact IG; the Riemann
# approximation error should shrink as steps grow. All tests run on CPU in
# float64 so they measure the quadrature, not float rounding.
#
# Why two model variants: with ReLU activations + LayerNorm, the integrand is
# very rough close to the baseline (LayerNorm rescales tiny activations, so
# ReLU kinks become large gradient jumps). With the real architecture, 64
# steps is therefore NOT enough for <5% error, even at random init (measured
# 4-27% across seeds). The integrator itself is tested on a smooth variant
# (ReLU -> Softplus) where the midpoint rule's O(1/steps^2) convergence is
# visible; the real architecture is tested for convergence at 256 steps.

import pytest
import torch
import torch.nn as nn

from src_ecg_1d.explainability.integrated_gradients import (
    completeness_gap,
    integrated_gradients,
)
from src_ecg_1d.models.ecg_model import ECGClassifier1D


def _swap_modules(module, cls, factory):
    for name, child in module.named_children():
        if isinstance(child, cls):
            setattr(module, name, factory())
        else:
            _swap_modules(child, cls, factory)


def _setup(seed=0, smooth=False):
    torch.manual_seed(seed)
    model = ECGClassifier1D(num_classes=5).double().eval()
    if smooth:
        _swap_modules(model, nn.ReLU, nn.Softplus)
    x = torch.randn(1, 12, 1000, dtype=torch.float64)
    baseline = torch.zeros_like(x)
    with torch.no_grad():
        # class whose logit changes most: avoids dividing by a tiny Δf
        target = int((model(x) - model(baseline)).abs().argmax())
    return model, x, baseline, target


def _rel_err(model, x, baseline, target, steps):
    attr = integrated_gradients(model, x, target, baseline, steps=steps)
    assert attr.shape == (12, 1000)
    return completeness_gap(model, x, baseline, target, attr)["rel_error"]


def test_ig_exact_for_linear_model():
    """For a linear model the gradient is constant, so IG is exact at any steps."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv1d(12, 5, 7, padding=3), nn.AdaptiveAvgPool1d(1), nn.Flatten())
    model = model.double().eval()
    x = torch.randn(1, 12, 1000, dtype=torch.float64)
    baseline = x.mean(-1, keepdim=True).expand_as(x).contiguous()
    for steps in (1, 3, 50):
        attr = integrated_gradients(model, x, 2, baseline, steps=steps)
        gap = completeness_gap(model, x, baseline, 2, attr)
        assert gap["abs_error"] < 1e-9


def test_ig_completeness_smooth_model_steps64_and_converges():
    """User spec: <5% at steps=64 and error shrinks with steps (smooth variant)."""
    model, x, baseline, target = _setup(seed=0, smooth=True)
    errs = {s: _rel_err(model, x, baseline, target, s) for s in (4, 16, 64)}
    assert errs[64] < 0.05
    assert errs[4] > errs[16] > errs[64]
    # Midpoint rule is second order: 4x steps -> ~16x smaller error. The old
    # rule (missing alpha=1 term) was first order (~4x) and would fail this.
    assert errs[16] / errs[64] > 8


def test_ig_completeness_real_architecture_converges():
    """Real (ReLU + LayerNorm) architecture at random init: needs more steps."""
    model, x, baseline, target = _setup(seed=0, smooth=False)
    err16 = _rel_err(model, x, baseline, target, 16)
    err256 = _rel_err(model, x, baseline, target, 256)
    assert err256 < 0.05
    assert err256 < err16


@pytest.mark.parametrize("batch_size", [1, 7, 64])
def test_ig_independent_of_batch_size(batch_size):
    model, x, baseline, target = _setup(seed=1, smooth=False)
    ref = integrated_gradients(model, x, target, baseline, steps=20, batch_size=20)
    out = integrated_gradients(model, x, target, baseline, steps=20, batch_size=batch_size)
    assert torch.allclose(ref, out, rtol=1e-9, atol=1e-12)


def test_ig_restores_tf32_flags():
    old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = True, True
    try:
        model, x, baseline, target = _setup(seed=0)
        integrated_gradients(model, x, target, baseline, steps=2)
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


def test_ig_batch_matches_single_calls():
    """Batching across inputs and targets gives the same IG as one call per input."""
    from src_ecg_1d.explainability.integrated_gradients import integrated_gradients_batch
    torch.manual_seed(3)
    model = ECGClassifier1D(num_classes=5).double().eval()
    x = torch.randn(3, 12, 1000, dtype=torch.float64)
    base = x.mean(-1, keepdim=True).expand_as(x).contiguous()
    targets = [0, 4, 2]
    out = integrated_gradients_batch(model, x, targets, base, steps=12, batch_size=7)
    for i, t in enumerate(targets):
        ref = integrated_gradients(model, x[i:i + 1], t, base[i:i + 1], steps=12)
        assert torch.allclose(out[i], ref, rtol=1e-9, atol=1e-12)


def test_gradient_x_input_linear():
    """For a linear model, Grad x Input sums to the logit minus the bias."""
    from src_ecg_1d.explainability.integrated_gradients import gradient_x_input
    torch.manual_seed(0)
    conv = nn.Conv1d(12, 5, 1)
    model = nn.Sequential(conv, nn.AdaptiveAvgPool1d(1), nn.Flatten()).double().eval()
    x = torch.randn(2, 12, 50, dtype=torch.float64)
    gxi = gradient_x_input(model, x, [1, 3])
    with torch.no_grad():
        z = model(x)
    assert torch.allclose(gxi[0].sum(), z[0, 1] - conv.bias[1].double())
    assert torch.allclose(gxi[1].sum(), z[1, 3] - conv.bias[3].double())
