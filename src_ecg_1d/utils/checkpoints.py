# src_ecg_1d/utils/checkpoints.py
#
# The single place where model checkpoints are loaded and saved.
#
# - load_model_checkpoint() prints a loud warning when pointed at the legacy
#   checkpoints/best_model.pt (identified by SHA-256, so copies and renames
#   are caught), because that model has trained on folds 9 and 10.
#   With refuse_contaminated=True it raises ContaminatedCheckpointError
#   instead; every script that reports metrics loads that way and only
#   downgrades to the warning when the user passes --allow-legacy.
# - save_model_checkpoint() refuses to write the legacy path or to overwrite
#   any file that holds the legacy weights.
# - New checkpoints are dicts {"state_dict": ..., "meta": {...}} so every
#   file records which run produced it. Plain state_dicts (the legacy
#   format) still load.

import hashlib
import os
import sys
import warnings

import torch

from configs.config_1d import LEGACY_CHECKPOINT_PATH, LEGACY_CHECKPOINT_SHA256


class ContaminatedCheckpointWarning(UserWarning):
    """Checkpoint has seen validation/test folds; results from it are invalid."""


class ContaminatedCheckpointError(RuntimeError):
    """Raised when a metric-reporting script is pointed at the legacy checkpoint."""


_BANNER = """
############################################################################
#  WARNING: CONTAMINATED CHECKPOINT                                        #
#  {path}
#  This is the legacy Jan-2026 model (sha256 {short}...). It was trained   #
#  with a random WINDOW-level split over ALL PTB-XL records, so it has     #
#  seen strat_fold 9 and 10. Any fold-9/10 number from it is invalid and   #
#  must NOT be reported. Use a checkpoint from checkpoints/term/ instead:  #
#      ECG_CHECKPOINT=checkpoints/term/<run>/best.pt python -m ...         #
############################################################################
"""


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _same_file(a: str, b: str) -> bool:
    return os.path.realpath(os.path.abspath(a)) == os.path.realpath(os.path.abspath(b))


def is_contaminated_checkpoint(path: str) -> bool:
    """True if `path` is the legacy checkpoint (by location or by content)."""
    if _same_file(path, LEGACY_CHECKPOINT_PATH):
        return True
    return os.path.isfile(path) and file_sha256(path) == LEGACY_CHECKPOINT_SHA256


def warn_if_contaminated(path: str) -> bool:
    """Print the banner to stderr and raise a warning if `path` is contaminated."""
    if not is_contaminated_checkpoint(path):
        return False
    print(_BANNER.format(path=os.path.abspath(path), short=LEGACY_CHECKPOINT_SHA256[:12]),
          file=sys.stderr, flush=True)
    warnings.warn(
        f"{path} is the contaminated legacy checkpoint (trained on folds 9/10).",
        ContaminatedCheckpointWarning,
        stacklevel=3,
    )
    return True


def load_model_checkpoint(model, path: str, device="cpu", allow_contaminated: bool = False,
                          refuse_contaminated: bool = False) -> dict:
    """Load weights into `model` and return the checkpoint's metadata dict.

    Args:
        model: nn.Module with the matching architecture.
        path: checkpoint file (plain state_dict or {"state_dict", "meta"}).
        device: map_location for torch.load.
        allow_contaminated: only for smoke tests; suppresses the warning.
        refuse_contaminated: raise ContaminatedCheckpointError (before reading
            any weights) if `path` is the legacy checkpoint or a copy of it.
            Metric-reporting scripts pass `not args.allow_legacy`.

    Returns:
        meta dict ({} for legacy plain state_dicts), with "contaminated" added.
    """
    contaminated = is_contaminated_checkpoint(path)
    if contaminated and refuse_contaminated:
        raise ContaminatedCheckpointError(
            f"{path} is the contaminated legacy checkpoint (sha256 {LEGACY_CHECKPOINT_SHA256[:12]}...): "
            "it was trained on strat_fold 9 and 10, so metrics from it are invalid. "
            "Use a checkpoint from checkpoints/term/, or pass --allow-legacy for a "
            "debugging run whose numbers will not be reported."
        )
    if contaminated and not allow_contaminated:
        warn_if_contaminated(path)

    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        state_dict, meta = obj["state_dict"], dict(obj.get("meta", {}))
    else:
        state_dict, meta = obj, {}
    model.load_state_dict(state_dict)
    meta["contaminated"] = contaminated
    meta["checkpoint_path"] = path
    return meta


def save_model_checkpoint(path: str, state_dict: dict, meta: dict) -> None:
    """Save {"state_dict", "meta"}; never touches the legacy checkpoint."""
    if _same_file(path, LEGACY_CHECKPOINT_PATH) or is_contaminated_checkpoint(path):
        raise RuntimeError(
            f"Refusing to write {path}: that is (or holds) the legacy checkpoint. "
            "New checkpoints go in checkpoints/term/<run_name>/."
        )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"state_dict": state_dict, "meta": meta}, tmp)
    os.replace(tmp, path)   # atomic: a crash mid-save never leaves a half file
