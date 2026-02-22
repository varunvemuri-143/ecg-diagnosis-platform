"""
saliency.py — Attention-based saliency maps for ECG-FM.

Public API:
    compute_saliency(model, mat_paths, device, threshold) → dict
    saliency_to_image(signal_1d, attn_per_segment, title) → PIL.Image
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates

from config.settings import LABEL_NAMES, AGG_METHODS, N_SAMPLES, DEFAULT_THRESHOLD
from src.inference.dataset import build_loader

import pandas as pd


def compute_saliency(model, mat_paths: List[str | Path], device: str, threshold: float = DEFAULT_THRESHOLD) -> Dict:
    """Run inference with attention saliency extraction."""
    # Enable last-layer attention weights
    if hasattr(model, "encoder") and hasattr(model.encoder, "encoder"):
        model.encoder.encoder.need_weights = True
        for layer in model.encoder.encoder.layers:
            layer.need_weights = True

    str_paths = [str(p) for p in mat_paths]
    loader = build_loader(str_paths)

    logits_all, file_names, attn_list, seg_sources = [], [], [], []
    with torch.no_grad():
        for source, inp in loader:
            seg_sources.append(source.cpu().numpy())
            out = model(source=source.to(device))
            logits_all.append(out["out"])
            file_names.extend([i.meta.file for i in inp])

            saliency = out.get("saliency")
            if saliency is not None:
                attn_max = saliency[:, -1].max(dim=2).values.cpu().numpy()
                for k in range(attn_max.shape[0]):
                    attn_list.append(attn_max[k])
            else:
                attn_list.extend([np.zeros(156, dtype=np.float32) for _ in inp])

    all_src = np.concatenate(seg_sources, axis=0)
    seg_lead1 = [all_src[k, 0, :] for k in range(all_src.shape[0])]

    pred = torch.sigmoid(torch.cat(logits_all)).detach().cpu().numpy()
    df = pd.DataFrame(pred, columns=LABEL_NAMES, index=file_names)
    agg = {n: AGG_METHODS.get(n, "mean") for n in LABEL_NAMES}
    pred_agg = df.groupby(df.index).agg(agg).astype(float)

    probs = pred_agg.values
    pred_labels = [[LABEL_NAMES[i] for i, v in enumerate(row) if v >= threshold] for row in probs]

    # Group saliency by file
    saliency_per_file: List[Tuple[np.ndarray, List[np.ndarray]]] = []
    for p_str in str_paths:
        seg_idx = [i for i, fn in enumerate(file_names) if fn == p_str or Path(fn).name == Path(p_str).name]
        if not seg_idx:
            idx_in = str_paths.index(p_str)
            segs_per = 2 if all_src.shape[0] < 6 else 6
            start = idx_in * segs_per
            seg_idx = list(range(start, min(start + segs_per, len(attn_list))))

        a = [attn_list[i] for i in seg_idx if i < len(attn_list)] or [np.zeros(156, dtype=np.float32)]
        s = [seg_lead1[i] for i in seg_idx if i < len(seg_lead1)] or [np.zeros(N_SAMPLES, dtype=np.float32)]
        saliency_per_file.append((np.concatenate(s), a))

    return {
        "probabilities": probs,
        "predicted_labels": pred_labels,
        "saliency_per_file": saliency_per_file,
        "file_names": list(pred_agg.index),
    }


# ── Visualisation ──

def _resample_attn(attn: np.ndarray, target_len: int) -> np.ndarray:
    n = max(1, target_len - 1)
    coords = [np.linspace(0, attn.size - 1, n)]
    r = map_coordinates(attn.ravel(), np.meshgrid(*coords, indexing="ij"), order=1, mode="nearest").ravel()
    r -= r.min()
    if r.max() > 0:
        r /= r.max()
    return r


def _per_seg_saliency(attn_list: List[np.ndarray], sps: int = 2500) -> np.ndarray:
    return np.concatenate([_resample_attn(a.ravel(), sps) for a in attn_list])


def _blend(hex_start: str, hex_end: str, act: np.ndarray) -> np.ndarray:
    act = np.clip(act, 0, 1)
    h2r = lambda h: tuple(int(h[i:i+2], 16) for i in (1, 3, 5))
    s, e = np.array(h2r(hex_start)), np.array(h2r(hex_end))
    return (np.outer(1 - act, s) + np.outer(act, e)) / 255.0


def _fig_to_pil(fig, dpi=120) -> Image.Image:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    buf.seek(0)
    img = Image.open(buf).copy()
    plt.close(fig)
    return img


def saliency_to_image(signal_1d: np.ndarray, attn_per_segment, title: str = "ECG Saliency") -> Image.Image:
    """Plot ECG trace colour-coded by attention (blue=low, red=high)."""
    import matplotlib.pyplot as plt

    n = signal_1d.shape[-1]
    if isinstance(attn_per_segment, (list, tuple)) and attn_per_segment:
        sal = _per_seg_saliency(attn_per_segment, sps=N_SAMPLES)
    else:
        sal = _resample_attn(np.asarray(attn_per_segment).ravel(), n)

    sal = sal[:n - 1] if len(sal) >= n - 1 else np.pad(sal, (0, max(0, n - 1 - len(sal))))
    colors = _blend("#0047AB", "#DC143C", sal)

    fig_w = max(10.0, 10.0 * n / 5000)
    fig, ax = plt.subplots(figsize=(fig_w, 2.5))
    t = np.arange(n)
    for i in range(n - 1):
        ax.plot(t[i:i+2], signal_1d[i:i+2], color=colors[i], linewidth=1.5)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return _fig_to_pil(fig)
