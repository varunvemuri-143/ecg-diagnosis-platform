# 🫀 ECG-FM Diagnosis Platform

A modular, scalable web platform for **12-lead ECG classification** powered by [ECG-FM](https://arxiv.org/abs/2308.01414) (ECG Foundation Model). Upload raw ECG data, select a fine-tuned model, and get **17-class diagnostic predictions** with **attention-based saliency maps** — all from a clean Gradio interface.

<p align="center">
  <img src="assets/screenshot_hemotag_tab.png" alt="HEMOTAG Patient Viewer" width="100%"/>
</p>

## ✨ Key Features

- **🔌 Plug-and-Play Models** — Drop `.pt` checkpoints into `models/` → they appear in the dropdown automatically
- **📊 17-Class ECG Diagnosis** — Sinus rhythm, AFib, RBBB, PVC, VTach, and 12 more conditions
- **🔥 Attention Saliency Maps** — See which parts of the ECG the model focused on (blue → red)
- **📤 Multi-Format Upload** — Supports `.npy`, `.mat`, and raw binary ECG files
- **⚡ Single-Lead Compatible** — Automatically duplicates single-lead recordings to 12 channels
- **🔧 Configuration-Driven** — Change one path to relocate the entire project

## 📸 Screenshots

### Upload & Predict Tab
<p align="center">
  <img src="assets/screenshot_upload_tab.png" alt="Upload & Predict" width="100%"/>
</p>

### Inference Results with Saliency
<p align="center">
  <img src="assets/screenshot_inference_results.png" alt="Inference Results" width="100%"/>
</p>

## 🏗️ Architecture

```
├── config/
│   ├── paths.py              # Single source of truth — one root path
│   └── settings.py           # Sample rate, labels, thresholds
├── src/
│   ├── preprocessing/
│   │   └── to_mat.py         # .npy / binary / .mat → 12-ch 500 Hz .mat
│   ├── inference/
│   │   ├── dataset.py        # Shared ECG-FM dataset & transforms
│   │   ├── model_loader.py   # Cached model loading & discovery
│   │   └── predict.py        # Segment → aggregate predictions
│   ├── saliency/
│   │   └── saliency.py       # Attention saliency extraction & visualization
│   └── pipeline/
│       └── run.py            # End-to-end orchestration
├── models/                   # ← Place .pt checkpoints here (see Setup)
├── data/                     # Patient data & pre-built .mat files
├── dependencies/
│   └── fairseq-signals/      # ← Clone here (see Setup)
├── app.py                    # Gradio web interface
└── run_cli.py                # Command-line interface
```

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- PyTorch ≥ 2.0
- Git

### Step 1: Clone this repo

```bash
git clone https://github.com/varunvemuri-143/ecg-diagnosis-platform.git
cd ecg-diagnosis-platform
```

### Step 2: Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Set up fairseq-signals

The platform uses [fairseq-signals](https://github.com/Jwoo5/fairseq-signals) for model loading. Clone it into the `dependencies/` folder:

```bash
mkdir -p dependencies
cd dependencies
git clone https://github.com/Jwoo5/fairseq-signals.git
cd ..
```

> **Note:** You do NOT need to install fairseq-signals system-wide. The platform adds it to `sys.path` automatically from `dependencies/fairseq-signals/`.

### Step 4: Add your model checkpoints

Place your fine-tuned ECG-FM `.pt` checkpoint files into the `models/` folder:

```bash
cp /path/to/your/checkpoint_best.pt models/
```

Every `.pt` file you place here will **automatically appear** in the web app's model dropdown. No code changes needed.

### Step 5: Launch

```bash
# Web app
python app.py

# CLI
python run_cli.py --list-models
python run_cli.py --input data/HEMOTAG-UF-Data/P1.npy --format npy --saliency
```

The web app will be available at `http://127.0.0.1:7860`

## 💻 CLI Usage

```bash
# List available models
python run_cli.py --list-models

# Run prediction on a .npy file
python run_cli.py --input data/P1.npy --format npy --model models/checkpoint.pt

# Include saliency maps
python run_cli.py --input data/P1.npy --format npy --saliency

# Specify device
python run_cli.py --input data/ecg.mat --format mat --threshold 0.4
```

## 🧠 How It Works

```mermaid
graph LR
    A[Raw ECG<br>.npy / .mat / binary] -->|Preprocessing| B[12-ch 500Hz .mat]
    B -->|Segmentation| C[5s segments]
    C -->|ECG-FM Inference| D[17-class logits]
    D -->|Aggregation| E[File-level predictions]
    C -->|Attention Extraction| F[Saliency maps]
```

1. **Preprocessing** — Converts any ECG format to the standard 12-channel, 500 Hz `.mat` format
2. **Segmentation** — Splits recordings into non-overlapping 5-second segments (2500 samples)
3. **Inference** — Each segment passes through the ECG-FM transformer encoder + classification head
4. **Aggregation** — Segment predictions are combined per-label using `mean` (persistent conditions) or `max` (episodic events)
5. **Saliency** — Last-layer attention weights are extracted and projected onto the ECG trace

## 📋 Supported Labels

| # | Label | Aggregation |
|---|-------|-------------|
| 1 | Poor data quality | max |
| 2 | Sinus rhythm | mean |
| 3 | Premature ventricular contraction | max |
| 4 | Tachycardia | mean |
| 5 | Ventricular tachycardia | max |
| 6 | SVT with aberrancy | max |
| 7 | Atrial fibrillation | mean |
| 8 | Atrial flutter | mean |
| 9 | Bradycardia | mean |
| 10 | Accessory pathway conduction | mean |
| 11 | Atrioventricular block | mean |
| 12 | 1st degree AV block | mean |
| 13 | Bifascicular block | mean |
| 14 | Right bundle branch block | mean |
| 15 | Left bundle branch block | mean |
| 16 | Infarction | mean |
| 17 | Electronic pacemaker | max |

## 🔧 Configuration

To deploy on a new machine, edit **one file**: `config/paths.py`

```python
# Change this ONE path to relocate the entire project
WEBSITE_ROOT = Path("/your/new/path/ecg-diagnosis-platform")

# Or keep the auto-detect default (works if you run from the project root):
WEBSITE_ROOT = Path(__file__).resolve().parent.parent
```

Everything else (models, data, dependencies, outputs) is relative to `WEBSITE_ROOT`.

## 🛠️ Tech Stack

- **Model**: [ECG-FM](https://arxiv.org/abs/2308.01414) — Transformer-based ECG foundation model
- **Backend**: Python, PyTorch, NumPy, SciPy, pandas
- **Frontend**: [Gradio](https://gradio.app/) — Interactive ML web interfaces
- **Preprocessing**: [ecg-transform](https://pypi.org/project/ecg-transform/) — ECG signal processing
- **Visualization**: Matplotlib, PIL

## 📄 License

This project is for research and educational purposes. ECG-FM model weights are subject to their original license terms.

## 🙏 Acknowledgements

- [ECG-FM](https://arxiv.org/abs/2308.01414) — Maharaj et al., 2023
- [fairseq-signals](https://github.com/Jwoo5/fairseq-signals) — ECG model framework
- HEMOTAG dataset — University of Florida
