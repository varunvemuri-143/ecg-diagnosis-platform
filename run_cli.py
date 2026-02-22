#!/usr/bin/env python3
"""
run_cli.py — Command-line entry point for ECG-FM prediction.

Usage:
    cd website/
    python run_cli.py --input data/P1.npy --format npy --model models/checkpoint_best.pt
    python run_cli.py --list-models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config.paths import MODELS_DIR, OUTPUT_DIR
from config.settings import DEFAULT_THRESHOLD
from src.pipeline import run_pipeline
from src.inference import list_models


def main() -> int:
    parser = argparse.ArgumentParser(description="ECG-FM Prediction Pipeline (CLI)")
    parser.add_argument("--input", type=str, help="Path to ECG file (.npy / binary / .mat)")
    parser.add_argument("--format", type=str, default="npy", choices=["npy", "binary", "mat"])
    parser.add_argument("--model", type=str, help="Path to .pt checkpoint")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--sample-rate", type=float, default=500.0)
    parser.add_argument("--saliency", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()

    if args.list_models:
        models = list_models(MODELS_DIR)
        if not models:
            print(f"No models found in {MODELS_DIR}")
            return 1
        print(f"\nAvailable models in {MODELS_DIR}:")
        for name, path in models:
            print(f"  • {name}  ({path.stat().st_size / 1048576:.0f} MB)  →  {path}")
        return 0

    if not args.input:
        parser.error("--input is required (or use --list-models)")

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return 1

    # Resolve model
    model_path = Path(args.model) if args.model else None
    if model_path is None:
        models = list_models(MODELS_DIR)
        if not models:
            print(f"ERROR: No models in {MODELS_DIR}. Place .pt files there or use --model.")
            return 1
        model_path = models[0][1]
        print(f"Using default model: {models[0][0]}")

    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}")
        return 1

    print(f"Input: {input_path} | Format: {args.format} | Model: {model_path.name} | Threshold: {args.threshold}")

    result = run_pipeline(
        input_path=input_path, input_format=args.format, model_path=model_path,
        output_dir=args.output_dir, compute_saliency_flag=args.saliency,
        original_sr=args.sample_rate, threshold=args.threshold,
    )

    for i, (probs_row, labels) in enumerate(zip(result["probabilities"], result["predicted_labels"])):
        fname = result["file_names"][i] if i < len(result["file_names"]) else "?"
        print(f"\nFile: {fname}")
        print(f"  Predicted: {'; '.join(labels) if labels else '(none)'}")
        for j, name in enumerate(result["all_labels"]):
            marker = "✓" if probs_row[j] >= args.threshold else " "
            print(f"    {marker} {name:50s}  {probs_row[j]:.4f}")

    if args.saliency and "saliency" in result:
        sal_dir = Path(args.output_dir) / "saliency"
        sal_dir.mkdir(parents=True, exist_ok=True)
        for i, sal in enumerate(result["saliency"]):
            out = sal_dir / f"saliency_{i}.png"
            sal["image"].save(str(out))
            print(f"\nSaliency saved: {out}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
