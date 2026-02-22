#!/usr/bin/env python3
"""
app.py — Gradio web application for ECG-FM prediction.

Only files to edit for deployment:
    1. config/paths.py   — set your paths
    2. config/settings.py — (optional) change defaults

Run:  cd website/ && python app.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.io import loadmat

from config.paths import MODELS_DIR, HEMOTAG_DATA_DIR, MATS_10S_DIR, MATS_30S_DIR, UPLOAD_DIR
from config.settings import LABEL_NAMES, DEFAULT_THRESHOLD, SAMPLE_RATE
from src.inference import load_model, list_models, predict_from_mats
from src.preprocessing import convert_to_mat
from src.saliency import compute_saliency, saliency_to_image
from src.pipeline import run_pipeline


# ── Helpers ──

def _model_choices() -> List[str]:
    return [n for n, _ in list_models(MODELS_DIR)] or ["(no models found)"]


def _model_path(name: str) -> Optional[Path]:
    for n, p in list_models(MODELS_DIR):
        if n == name:
            return p
    return None


def _patients() -> List[str]:
    if not MATS_10S_DIR.exists():
        return []
    pats = set()
    for f in MATS_10S_DIR.glob("hemotag_P*_seg*_10s.mat"):
        for part in f.stem.split("_"):
            if part.startswith("P") and part[1:].isdigit():
                pats.add(part)
    return sorted(pats)


def _fig_to_pil(fig, dpi=120) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    buf.seek(0)
    img = Image.open(buf).copy()
    plt.close(fig)
    return img


def _plot_ecg(wave: np.ndarray, title: str) -> Image.Image:
    fig, ax = plt.subplots(figsize=(12, 4))
    t = np.arange(len(wave)) / SAMPLE_RATE
    ax.plot(t, wave, linewidth=1.2, color="#2563eb", alpha=0.9)
    ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.3, color="#ef4444")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Amplitude (mV)", fontsize=11)
    ax.set_facecolor("#fef2f2")
    ax.minorticks_on()
    ax.grid(which="minor", linestyle=":", linewidth=0.3, alpha=0.2, color="#ef4444")
    fig.tight_layout()
    return _fig_to_pil(fig)


def _prob_bars_html(probs: np.ndarray, threshold: float) -> str:
    pairs = sorted(zip(LABEL_NAMES, probs), key=lambda x: x[1], reverse=True)
    html = '<div style="font-family:sans-serif;">'
    for label, prob in pairs:
        pct = prob * 100
        pos = prob >= threshold
        html += (
            f'<div style="margin-bottom:8px;">'
            f'<div style="display:flex;justify-content:space-between;margin-bottom:2px;">'
            f'<span style="font-size:13px;font-weight:{"bold" if pos else "normal"};">{label}</span>'
            f'<span style="font-size:13px;font-weight:{"bold" if pos else "normal"};'
            f'color:{"#16a34a" if pos else "#6b7280"};">{pct:.1f}%</span></div>'
            f'<div style="width:100%;background:#e5e7eb;border-radius:4px;height:8px;">'
            f'<div style="width:{pct}%;background:{"#4ade80" if pos else "#d1d5db"};'
            f'height:100%;border-radius:4px;"></div></div></div>'
        )
    html += "</div>"
    return html


def _gt_html(gt_str: str) -> str:
    labels = [l.strip() for l in gt_str.split(";")] if gt_str else []
    html = ('<div style="padding:14px 16px;background:linear-gradient(135deg,#e0f2fe,#bae6fd);'
            'border:2px solid #0284c7;border-radius:10px;margin-bottom:18px;">'
            '<div style="font-weight:700;font-size:16px;margin-bottom:10px;color:#0c4a6e;">Ground Truth</div>')
    if labels and labels[0]:
        html += '<div>' + " ".join(
            f"<span style='background:#0284c7;color:#fff;padding:6px 14px;border-radius:8px;"
            f"margin:4px;display:inline-block;'>{l}</span>" for l in labels
        ) + '</div>'
    else:
        html += '<div style="color:#64748b;font-style:italic;">No ground truth available</div>'
    html += '</div>'
    return html


def _load_gt(patient_id: str) -> str:
    lp = HEMOTAG_DATA_DIR / f"{patient_id}_label.npy"
    if not lp.exists():
        return ""
    raw = np.load(lp, allow_pickle=True)
    if np.issubdtype(raw.dtype, np.number) and raw.shape[0] == len(LABEL_NAMES):
        return "; ".join(LABEL_NAMES[i] for i, v in enumerate(raw) if v > 0.5)
    return "; ".join(str(x) for x in np.atleast_1d(raw))


# ── Tab 1: HEMOTAG patients ──

def _hemotag_mats(pid: str, length: str) -> List[Path]:
    paths = []
    if length == "10s (3 segments)":
        for j in range(3):
            p = MATS_10S_DIR / f"hemotag_{pid}_seg{j:02d}_10s.mat"
            if p.exists():
                paths.append(p)
    else:
        p = MATS_30S_DIR / f"hemotag_{pid}_full_30s.mat"
        if p.exists():
            paths.append(p)
    return paths


def run_hemotag(model_choice, patient_id, length, threshold):
    mp = _model_path(model_choice)
    if not mp:
        return [None] * 9
    mats = _hemotag_mats(patient_id, length)
    if not mats:
        return [None] * 9

    model, device = load_model(str(mp))
    sal = compute_saliency(model, mats, device, threshold)
    gt = _load_gt(patient_id)
    out = []

    for i in range(3):
        if i < len(mats):
            wave = loadmat(str(mats[i]))["feats"][0, :]
            ecg_img = _plot_ecg(wave, mats[i].name)

            sal_img = None
            if i < len(sal["saliency_per_file"]):
                sig, attn = sal["saliency_per_file"][i]
                sal_img = saliency_to_image(sig, attn, f"Saliency — {mats[i].name}")

            probs = sal["probabilities"][min(i, sal["probabilities"].shape[0] - 1)]
            info = _gt_html(gt)
            info += f'<div style="font-weight:bold;margin-bottom:12px;font-size:14px;">Predictions (≥{threshold*100:.0f}%):</div>'
            info += _prob_bars_html(probs, threshold)
            out.extend([ecg_img, sal_img, info])
        else:
            out.extend([None, None, ""])
    return out


# ── Tab 2: Upload & Predict ──

def run_upload(model_choice, uploaded_file, file_format, threshold, include_saliency):
    mp = _model_path(model_choice)
    if not mp:
        return None, None, "❌ No model selected."
    if uploaded_file is None:
        return None, None, "❌ Please upload a file."

    result = run_pipeline(
        input_path=Path(uploaded_file), input_format=file_format, model_path=mp,
        output_dir=str(UPLOAD_DIR), compute_saliency_flag=include_saliency, threshold=threshold,
    )

    wave = loadmat(str(result["mat_path"]))["feats"][0, :]
    ecg_img = _plot_ecg(wave, Path(uploaded_file).name)

    sal_img = None
    if include_saliency and "saliency" in result and result["saliency"]:
        sal_img = result["saliency"][0]["image"]

    probs = result["probabilities"][0]
    labels = result["predicted_labels"][0]
    positive = "; ".join(labels) if labels else "(none ≥ threshold)"

    html = (f'<div style="padding:14px 16px;background:linear-gradient(135deg,#ecfdf5,#d1fae5);'
            f'border:2px solid #059669;border-radius:10px;margin-bottom:18px;">'
            f'<div style="font-weight:700;font-size:16px;color:#065f46;margin-bottom:8px;">Positive Predictions</div>'
            f'<div style="font-size:14px;color:#047857;">{positive}</div></div>'
            f'<div style="font-weight:bold;margin-bottom:12px;font-size:14px;">All predictions (≥{threshold*100:.0f}%):</div>')
    html += _prob_bars_html(probs, threshold)
    return ecg_img, sal_img, html


# ── UI ──

patients = _patients()
models = _model_choices()

with gr.Blocks(theme=gr.themes.Soft(), title="ECG-FM Prediction Platform") as demo:

    gr.HTML(
        '<div style="background:linear-gradient(135deg,#1e293b,#0f172a);color:#f8fafc;'
        'padding:20px 28px;border-radius:12px;margin-bottom:16px;">'
        '<div style="font-size:18px;font-weight:700;">🫀 ECG-FM Prediction Platform</div>'
        '<div style="font-size:13px;margin-top:6px;opacity:0.85;">'
        'Drop models in <code>models/</code> → they appear automatically</div></div>'
    )

    with gr.Tabs():
        with gr.Tab("🔍 HEMOTAG Patients"):
            with gr.Row():
                with gr.Column(scale=1):
                    dd_m1 = gr.Dropdown(choices=models, value=models[0], label="Model")
                    dd_p = gr.Dropdown(choices=patients or ["P1"], value=(patients[0] if patients else "P1"), label="Patient")
                    rd_l = gr.Radio(["10s (3 segments)", "30s (full)"], value="10s (3 segments)", label="Length")
                    sl_t1 = gr.Slider(0, 1, DEFAULT_THRESHOLD, step=0.05, label="Threshold")
                    btn1 = gr.Button("🔍 Run Inference", variant="primary", size="lg")

                with gr.Column(scale=3):
                    segs = []
                    for s in range(3):
                        gr.HTML(f'<div style="font-weight:600;font-size:14px;margin:8px 0 4px;">Segment {s+1}</div>')
                        with gr.Row():
                            with gr.Column(scale=3):
                                p = gr.Image(type="pil", show_label=False)
                            with gr.Column(scale=2):
                                h = gr.HTML()
                        sa = gr.Image(label="Saliency", type="pil")
                        segs.extend([p, sa, h])
            btn1.click(run_hemotag, [dd_m1, dd_p, rd_l, sl_t1], segs)

        with gr.Tab("📤 Upload & Predict"):
            with gr.Row():
                with gr.Column(scale=1):
                    dd_m2 = gr.Dropdown(choices=models, value=models[0], label="Model")
                    up = gr.File(label="Upload ECG", file_types=[".npy", ".mat", ".bin", ".raw"])
                    dd_f = gr.Dropdown(["npy", "binary", "mat"], value="npy", label="Format")
                    sl_t2 = gr.Slider(0, 1, DEFAULT_THRESHOLD, step=0.05, label="Threshold")
                    cb_s = gr.Checkbox(label="Include Saliency", value=True)
                    btn2 = gr.Button("🚀 Run Pipeline", variant="primary", size="lg")

                with gr.Column(scale=3):
                    with gr.Row():
                        with gr.Column(scale=3):
                            o_ecg = gr.Image(type="pil", show_label=False)
                        with gr.Column(scale=2):
                            o_pred = gr.HTML()
                    o_sal = gr.Image(label="Saliency", type="pil")
            btn2.click(run_upload, [dd_m2, up, dd_f, sl_t2, cb_s], [o_ecg, o_sal, o_pred])

    gr.HTML('<div style="text-align:center;padding:16px;color:#94a3b8;font-size:12px;">'
            'ECG-FM Prediction Platform • Models auto-discovered from <code>models/</code></div>')

if __name__ == "__main__":
    demo.launch()
