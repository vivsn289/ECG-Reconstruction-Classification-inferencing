# src_ecg_1d/explainability/integrated_gradients.py
#
# Integrated Gradients (IG) implementation for ECG attribution.
#
# Reference: Sundararajan et al. (2017) "Axiomatic Attribution for Deep Networks"
#            https://arxiv.org/abs/1703.01365
#
# IG attributes f_c(x) − f_c(x') to input features by integrating the gradient
# along the straight path from a baseline x' to the input x:
#
#   IG_i(x) = (x_i − x'_i) · ∫_0^1  ∂f_c(x' + α(x − x')) / ∂x_i  dα
#
# Exact IG satisfies Completeness:  Σ_i IG_i(x) = f_c(x) − f_c(x').
# We approximate the integral with the MIDPOINT Riemann rule:
#
#   α_k = (k + 0.5) / steps,  k = 0 … steps−1,   integral ≈ (1/steps) Σ_k grad(α_k)
#
# so the completeness gap shrinks as `steps` grows; check it with
# completeness_gap() rather than assuming it.
#
# For ECG:
# - Input shape:    (1, channels, time) = (1, 12, 1000)
# - Baseline shape: same as input
# - Attribution:    (channels, time) — one value per (lead, timestep)
# - f_c is the raw LOGIT of class c (not the sigmoid probability).

import contextlib

import torch

# Interpolation points evaluated per forward/backward pass. Each point is one
# (12, 1000) input; 64 per chunk uses well under 1 GB on the 1-D model, so this
# fits a 6 GB GPU with room to spare.
DEFAULT_IG_BATCH_SIZE = 64


@contextlib.contextmanager
def _full_precision_fp32():
    """Temporarily disable TF32 for cuDNN convolutions and CUDA matmuls.

    PyTorch enables TF32 for convolutions by default on Ampere/Ada GPUs
    (including the RTX 4050), which keeps only ~10 mantissa bits. That noise
    measurably worsens IG completeness (8.5% -> 11.5% relative error at 64
    steps on a PTB-XL record), so attribution runs in true fp32. The previous
    flag values are restored on exit, so training code is unaffected.
    """
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = old_cudnn
        torch.backends.cuda.matmul.allow_tf32 = old_matmul


def integrated_gradients(
    model,
    x: torch.Tensor,
    target_class: int,
    baseline: torch.Tensor = None,
    steps: int = 50,
    batch_size: int = DEFAULT_IG_BATCH_SIZE,
) -> torch.Tensor:
    """Integrated Gradients for a single input, midpoint Riemann rule.

    Args:
        model: PyTorch model. Put in eval mode here (dropout off, BatchNorm
            uses running stats), which also makes batching the interpolation
            points equivalent to evaluating them one at a time.
            Must return (N, num_classes) logits for (N, channels, time) input.
        x: input tensor of shape (1, channels, time).
        target_class: class index whose logit is explained.
        baseline: tensor with the same shape as x. Defaults to zeros.
            Common choices: zeros, per-channel mean, blurred signal.
        steps: number of interpolation points (midpoints of `steps` equal
            sub-intervals of [0, 1]). Both endpoints are approached but the
            rule is symmetric, unlike the left/right Riemann sums.
        batch_size: interpolation points per forward/backward pass. Lower it
            if the GPU runs out of memory; the result does not depend on it
            (up to float rounding).

    Notes:
        - TF32 is disabled while this runs (see _full_precision_fp32).
        - How many steps are "enough" depends on the model: on the legacy
          checkpoint the integrand is very rough for α ≈ 0.02-0.3 (inputs
          close to the flat baseline), and 50 steps can leave a 10-40%
          completeness gap. Choose steps by measuring completeness_gap().

    Returns:
        attributions: tensor of shape (channels, time), detached, on x's device.
            Sums approximately to logit_c(x) − logit_c(baseline).
    """
    model.eval()

    if baseline is None:
        baseline = torch.zeros_like(x)

    if x.shape != baseline.shape:
        raise ValueError(f"Input shape {tuple(x.shape)} must match baseline shape {tuple(baseline.shape)}")
    if x.shape[0] != 1:
        raise ValueError(f"Expected a single input with batch dim 1, got {tuple(x.shape)}")
    if steps < 1:
        raise ValueError("steps must be >= 1")

    x = x.detach()
    baseline = baseline.detach()
    diff = x - baseline                                   # (1, C, T)

    # Midpoints of [0,1] split into `steps` equal parts
    alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps

    total_grad = torch.zeros_like(x)                      # (1, C, T)
    with _full_precision_fp32(), torch.enable_grad():
        for alpha_chunk in alphas.split(batch_size):
            # (b, C, T): one interpolated input per alpha
            x_interp = baseline + alpha_chunk.view(-1, 1, 1) * diff
            x_interp.requires_grad_(True)

            logits = model(x_interp)                      # (b, num_classes)
            # Samples are independent in eval mode, so the gradient of the sum
            # w.r.t. each x_interp[k] is the gradient of its own logit.
            (grad,) = torch.autograd.grad(logits[:, target_class].sum(), x_interp)
            total_grad += grad.sum(dim=0, keepdim=True)

    avg_grad = total_grad / steps
    attributions = diff * avg_grad                        # (1, C, T)
    return attributions.squeeze(0).detach()


def integrated_gradients_batch(
    model,
    x: torch.Tensor,
    target_class,
    baseline: torch.Tensor,
    steps: int = 50,
    batch_size: int = 256,
) -> torch.Tensor:
    """Integrated Gradients for N inputs at once (batched across inputs AND steps).

    Same midpoint rule as integrated_gradients(), but the N x steps
    interpolation points of all inputs are flattened and evaluated in chunks
    of `batch_size`, so many records (or several target classes of one
    record: repeat the input) share each forward/backward pass. In eval mode
    the samples of a batch are independent, so the result equals N separate
    integrated_gradients() calls up to float summation order.

    Args:
        x, baseline: (N, C, T).
        target_class: int or length-N sequence / tensor of class indices.
        steps, batch_size: as in integrated_gradients().

    Returns:
        (N, C, T) attributions, detached, on x's device.
    """
    model.eval()
    if x.shape != baseline.shape or x.dim() != 3:
        raise ValueError(f"x {tuple(x.shape)} and baseline {tuple(baseline.shape)} must both be (N, C, T)")
    n = x.shape[0]
    target = torch.as_tensor(target_class, device=x.device, dtype=torch.long).reshape(-1)
    if target.numel() == 1:
        target = target.expand(n)
    if target.numel() != n:
        raise ValueError(f"{target.numel()} targets for {n} inputs")
    x, baseline = x.detach(), baseline.detach()
    diff = x - baseline
    alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps
    item_input = torch.arange(n, device=x.device).repeat_interleave(steps)     # (N*steps,)
    item_alpha = alphas.repeat(n)
    total_grad = torch.zeros_like(x)
    with _full_precision_fp32(), torch.enable_grad():
        for idx in torch.arange(n * steps, device=x.device).split(batch_size):
            k, a = item_input[idx], item_alpha[idx]
            x_interp = (baseline[k] + a.view(-1, 1, 1) * diff[k]).requires_grad_(True)
            logits = model(x_interp)
            sel = logits.gather(1, target[k].view(-1, 1)).sum()
            (grad,) = torch.autograd.grad(sel, x_interp)
            total_grad.index_add_(0, k, grad)
    return (diff * total_grad / steps).detach()


def gradient_x_input(model, x: torch.Tensor, target_class, batch_size: int = 256) -> torch.Tensor:
    """Gradient x Input, x * d logit_c / dx at x itself (implicit zero baseline). (N, C, T) -> (N, C, T)."""
    model.eval()
    n = x.shape[0]
    target = torch.as_tensor(target_class, device=x.device, dtype=torch.long).reshape(-1)
    if target.numel() == 1:
        target = target.expand(n)
    out = torch.zeros_like(x)
    with _full_precision_fp32(), torch.enable_grad():
        for idx in torch.arange(n, device=x.device).split(batch_size):
            xi = x[idx].detach().clone().requires_grad_(True)
            sel = model(xi).gather(1, target[idx].view(-1, 1)).sum()
            (grad,) = torch.autograd.grad(sel, xi)
            out[idx] = (grad * xi).detach()
    return out


@torch.no_grad()
def completeness_gap(
    model,
    x: torch.Tensor,
    baseline: torch.Tensor,
    target_class: int,
    attributions: torch.Tensor,
) -> dict:
    """Compare Σ attributions with logit_c(x) − logit_c(baseline).

    Returns a dict with "sum_attr", "delta_f", "abs_error" and
    "rel_error" (= abs_error / |delta_f|).
    """
    model.eval()
    with _full_precision_fp32():
        f_x = model(x)[0, target_class].item()
        f_b = model(baseline)[0, target_class].item()
    delta_f = f_x - f_b
    sum_attr = float(attributions.sum().item())
    abs_err = abs(sum_attr - delta_f)
    return {
        "sum_attr": sum_attr,
        "delta_f": delta_f,
        "abs_error": abs_err,
        "rel_error": abs_err / max(abs(delta_f), 1e-12),
    }
