"""
run.py — End-to-end prediction pipeline.

Public API:
    run_pipeline(input_path, input_format, model_path, ...) → dict
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from src.preprocessing import convert_to_mat
from src.inference import load_model, predict_from_mats
from src.saliency import compute_saliency as _compute_saliency, saliency_to_image
from config.settings import DEFAULT_THRESHOLD
from config.paths import TEMP_DIR


def run_pipeline(
    input_path: str | Path,
    input_format: str,
    model_path: str | Path,
    output_dir: str | Path | None = None,
    compute_saliency_flag: bool = False,
    original_sr: float = 500.0,
    threshold: float = DEFAULT_THRESHOLD,
    device: str | None = None,
) -> Dict:
    """
    Full flow: preprocess → load model → predict → (optional) saliency.

    Returns dict with:
        mat_path, mat_paths, probabilities, predicted_labels,
        all_labels, threshold, and optionally saliency.
    """
    input_path = Path(input_path)
    out = Path(output_dir or TEMP_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Preprocessing (skip if already .mat)
    if input_format.lower().strip() == "mat":
        mat_path = input_path
    else:
        mat_path = convert_to_mat(input_path, out / f"{input_path.stem}_converted.mat",
                                  input_format, original_sr)

    mat_paths = [str(mat_path)]

    # 2. Load model
    model, resolved_device = load_model(str(model_path), device=device)

    # 3. Inference
    result = predict_from_mats(model, mat_paths, resolved_device, threshold)
    result["mat_path"] = mat_path
    result["mat_paths"] = [mat_path]

    # 4. Saliency (optional)
    if compute_saliency_flag:
        sal = _compute_saliency(model, mat_paths, resolved_device, threshold)
        result["saliency"] = [
            {"signal": sig, "attn_per_segment": attn,
             "image": saliency_to_image(sig, attn, title=f"Saliency — {mat_path.name}")}
            for sig, attn in sal["saliency_per_file"]
        ]

    return result
