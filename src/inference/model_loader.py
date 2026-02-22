"""
model_loader.py — Load ECG-FM checkpoints and discover models in a folder.

Public API:
    load_model(checkpoint_path, device) → (model, device_str)
    list_models(models_dir) → [(display_name, path), ...]
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from config.paths import FAIRSEQ_SIGNALS_DIR

log = logging.getLogger(__name__)

if FAIRSEQ_SIGNALS_DIR.exists() and str(FAIRSEQ_SIGNALS_DIR) not in sys.path:
    sys.path.insert(0, str(FAIRSEQ_SIGNALS_DIR))

# ── PyTorch ≥ 2.6 compatibility patch (runs once at import) ──
_orig_load = torch.load

def _patched_load(path, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(path, *args, **kwargs)

try:
    import torch.serialization as _ts
    import numpy.core as _np_core
    if "numpy._core" not in sys.modules:
        sys.modules["numpy._core"] = _np_core
    if hasattr(_ts, "add_safe_globals"):
        _ts.add_safe_globals([np._core.multiarray._reconstruct])
except Exception:
    pass

torch.load = _patched_load  # type: ignore[assignment]


@lru_cache(maxsize=5)
def load_model(checkpoint_path: str | Path, device: str | None = None):
    """Load an ECG-FM classification checkpoint. Returns (model, device_str)."""
    from fairseq_signals.models import build_model_from_checkpoint

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model not found: {checkpoint_path}")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading %s on %s", checkpoint_path.name, device)
    model = build_model_from_checkpoint(checkpoint_path=str(checkpoint_path))
    model.eval()
    model.to(device)
    return model, device


def list_models(models_dir: str | Path) -> List[Tuple[str, Path]]:
    """Scan models_dir for .pt files → [(display_name, path), ...]."""
    models_dir = Path(models_dir)
    if not models_dir.exists():
        return []
    return [(p.stem.replace("_", " "), p) for p in sorted(models_dir.glob("*.pt"))]
