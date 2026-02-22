"""
settings.py — Non-path settings (sample rate, labels, device, etc.)
"""

import torch

# ── ECG signal ──
SAMPLE_RATE     = 500
SEGMENT_SECONDS = 5
N_SAMPLES       = SAMPLE_RATE * SEGMENT_SECONDS  # 2500

# ── Lead order (ECG-FM standard) ──
ECG_FM_LEAD_ORDER = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]
NUM_LEADS = 12

# ── 17 Classification labels ──
LABEL_NAMES = [
    "Poor data quality",
    "Sinus rhythm",
    "Premature ventricular contraction",
    "Tachycardia",
    "Ventricular tachycardia",
    "Supraventricular tachycardia with aberrancy",
    "Atrial fibrillation",
    "Atrial flutter",
    "Bradycardia",
    "Accessory pathway conduction",
    "Atrioventricular block",
    "1st degree atrioventricular block",
    "Bifascicular block",
    "Right bundle branch block",
    "Left bundle branch block",
    "Infarction",
    "Electronic pacemaker",
]

# ── Per-label aggregation (max for episodic, mean for persistent) ──
AGG_METHODS = {
    "Poor data quality": "max",
    "Sinus rhythm": "mean",
    "Premature ventricular contraction": "max",
    "Tachycardia": "mean",
    "Ventricular tachycardia": "max",
    "Supraventricular tachycardia with aberrancy": "max",
    "Atrial fibrillation": "mean",
    "Atrial flutter": "mean",
    "Bradycardia": "mean",
    "Accessory pathway conduction": "mean",
    "Atrioventricular block": "mean",
    "1st degree atrioventricular block": "mean",
    "Bifascicular block": "mean",
    "Right bundle branch block": "mean",
    "Left bundle branch block": "mean",
    "Infarction": "mean",
    "Electronic pacemaker": "max",
}

# ── Inference defaults ──
DEFAULT_THRESHOLD = 0.5
BATCH_SIZE        = 8
NUM_WORKERS       = 0
DEVICE            = "cuda" if torch.cuda.is_available() else "cpu"

# ── Upload limits ──
MAX_UPLOAD_SIZE_MB = 100
