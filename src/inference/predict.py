"""
predict.py — .mat → model → probabilities / labels

Public API:
    predict_from_mat(model, mat_path, device, threshold)  → dict
    predict_from_mats(model, mat_paths, device, threshold) → dict
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from config.settings import LABEL_NAMES, AGG_METHODS, DEFAULT_THRESHOLD
from src.inference.dataset import build_loader


def _run_raw(model, loader, device: str) -> dict:
    """Segment-level forward pass → sigmoid probabilities + file names."""
    logits_all, file_names = [], []
    with torch.no_grad():
        for source, inp in loader:
            out = model(source=source.to(device))
            logits_all.append(out["out"])
            file_names.extend([i.meta.file for i in inp])
    pred = torch.sigmoid(torch.cat(logits_all)).detach().cpu().numpy()
    return {"pred": pred, "file_names": file_names}


def _aggregate(pred: np.ndarray, file_names: list) -> pd.DataFrame:
    """Aggregate segment-level predictions to per-file using AGG_METHODS."""
    df = pd.DataFrame(pred, columns=LABEL_NAMES, index=file_names)
    agg = {n: AGG_METHODS.get(n, "mean") for n in LABEL_NAMES}
    return df.groupby(df.index).agg(agg).astype(float)


def predict_from_mat(model, mat_path: str | Path, device: str, threshold: float = DEFAULT_THRESHOLD) -> Dict:
    """Single .mat → predictions."""
    return predict_from_mats(model, [str(mat_path)], device, threshold)


def predict_from_mats(model, mat_paths: List[str | Path], device: str, threshold: float = DEFAULT_THRESHOLD) -> Dict:
    """Multiple .mat files → aggregated predictions."""
    str_paths = [str(p) for p in mat_paths]
    raw = _run_raw(model, build_loader(str_paths), device)
    agg = _aggregate(raw["pred"], raw["file_names"])

    probs = agg.values
    pred_labels = [[LABEL_NAMES[i] for i, v in enumerate(row) if v >= threshold] for row in probs]

    return {
        "probabilities": probs,
        "predicted_labels": pred_labels,
        "file_names": list(agg.index),
        "all_labels": LABEL_NAMES,
        "threshold": threshold,
    }
