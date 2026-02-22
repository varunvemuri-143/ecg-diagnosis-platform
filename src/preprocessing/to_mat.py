"""
to_mat.py — Any ECG format → 12-ch 500 Hz .mat (ECG-FM ready)

Public API:
    convert_to_mat(input_path, output_path, input_format, original_sr)
    load_ecg_npy(path)
    load_ecg_binary(path)
    ecg_to_12ch_500hz(ecg_1d, original_sr, target_sr)
    array_to_mat_format(ecg_12ch, sample_rate)
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import scipy.io
from scipy.signal import resample_poly


def load_ecg_npy(path: str | Path) -> np.ndarray:
    """Load .npy → 1-D float32 array (takes first lead if multi-lead)."""
    arr = np.atleast_1d(np.load(str(path), allow_pickle=True)).astype(np.float32)
    if arr.ndim > 1:
        arr = arr[0] if arr.shape[0] <= 12 else arr[:, 0]
    return arr.ravel()


def load_ecg_binary(path: str | Path, dtype: str = "float32") -> np.ndarray:
    """Load raw binary file → 1-D float32 array."""
    return np.fromfile(str(path), dtype=dtype).astype(np.float32)


def load_ecg_mat(path: str | Path) -> tuple[np.ndarray, float]:
    """Load existing .mat → (signal_1d, sample_rate)."""
    mat = scipy.io.loadmat(str(path))
    feats = mat["feats"]
    signal = feats[0, :] if feats.ndim == 2 else feats.ravel()
    sr = float(mat.get("org_sample_rate", [[500]])[0][0])
    return signal.astype(np.float32), sr


def ecg_to_12ch_500hz(ecg_1d: np.ndarray, original_sr: float = 500.0, target_sr: float = 500.0) -> np.ndarray:
    """Resample 1-D signal to target_sr and duplicate across 12 channels → (12, N)."""
    ecg_1d = ecg_1d.astype(np.float32)
    if abs(original_sr - target_sr) > 0.5:
        up, down = int(target_sr), int(original_sr)
        g = gcd(up, down)
        ecg_1d = resample_poly(ecg_1d, up // g, down // g).astype(np.float32)
    return np.tile(ecg_1d[np.newaxis, :], (12, 1)).astype(np.float32)


def array_to_mat_format(ecg_12ch: np.ndarray, sample_rate: float = 500.0) -> dict:
    """Build the dict ECG-FM's dataloader expects."""
    return {
        "feats": ecg_12ch.astype(np.float32),
        "org_sample_rate": np.array([[sample_rate]], dtype=np.float64),
    }


def convert_to_mat(
    input_path: str | Path,
    output_path: str | Path,
    input_format: str = "npy",
    original_sr: float = 500.0,
    target_sr: float = 500.0,
) -> Path:
    """Read raw ECG → 12-ch 500 Hz → save .mat. Returns output Path."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = input_format.lower().strip()
    if fmt == "npy":
        signal = load_ecg_npy(input_path)
    elif fmt in ("binary", "bin", "raw"):
        signal = load_ecg_binary(input_path)
    elif fmt == "mat":
        signal, original_sr = load_ecg_mat(input_path)
    else:
        raise ValueError(f"Unsupported format '{input_format}'. Use: npy, binary, mat")

    mat_dict = array_to_mat_format(ecg_to_12ch_500hz(signal, original_sr, target_sr), target_sr)
    scipy.io.savemat(str(output_path), mat_dict, format="5", do_compression=False)
    return output_path
