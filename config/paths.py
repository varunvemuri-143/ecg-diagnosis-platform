"""
paths.py — Single source of truth for ALL paths.

To run on a different machine, change WEBSITE_ROOT below.
Everything else is relative to that.
"""

from pathlib import Path

# ── Main root — change this ONE path to relocate the entire project ──
WEBSITE_ROOT = Path(__file__).resolve().parent.parent

# ── Models — drop .pt checkpoints here, dropdown auto-updates ──
MODELS_DIR = WEBSITE_ROOT / "models"

# ── Data ──
DATA_DIR         = WEBSITE_ROOT / "data"
HEMOTAG_DATA_DIR = DATA_DIR / "HEMOTAG-UF-Data"
MATS_10S_DIR     = DATA_DIR / "mats_10s"
MATS_30S_DIR     = DATA_DIR / "mats_30s"

# ── User uploads and outputs ──
UPLOAD_DIR = WEBSITE_ROOT / "uploads"
OUTPUT_DIR = WEBSITE_ROOT / "outputs"
TEMP_DIR   = WEBSITE_ROOT / "temp"

# ── Dependencies ──
FAIRSEQ_SIGNALS_DIR = WEBSITE_ROOT / "dependencies" / "fairseq-signals"
