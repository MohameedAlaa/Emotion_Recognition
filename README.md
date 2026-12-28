<div align="center">

![Speech Emotion Recognition Banner](docs/banner.svg)

<p>
  <a href="https://codealpha-emotion-recognition.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit Demo"/></a>
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-1D%20CNN-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow / Keras"/>
  <img src="https://img.shields.io/badge/librosa-40%20MFCCs-E11D48?style=for-the-badge" alt="librosa"/>
  <img src="https://img.shields.io/badge/RAVDESS-1%2C440%20Clips%20%C2%B7%2024%20Actors-F59E0B?style=for-the-badge" alt="RAVDESS"/>
  <img src="https://img.shields.io/badge/Split-Actor--Disjoint-10B981?style=for-the-badge" alt="Actor-Disjoint Split"/>
  <img src="https://img.shields.io/badge/pytest-Unit%20Tests-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest"/>
</p>

<p>
  <a href="https://codealpha-emotion-recognition.streamlit.app/"><strong>Launch Voice Emotion App ↗</strong></a> •
  <a href="#audio-pipeline--1d-cnn-architecture">Pipeline</a> •
  <a href="#speaker-independent-splitting-discipline">Anti-Leakage Split</a> •
  <a href="#experiments--honest-results">Results</a> •
  <a href="#quick-start">Quick Start</a>
</p>

</div>

---

## Overview

**Speech Emotion Recognition (SER)** is an 8-class voice emotion classifier trained on the **RAVDESS** dataset (**1,440 speech clips across 24 professional actors**) using **40-band MFCC acoustic features** (`librosa`) and a **1D Convolutional Neural Network** (TensorFlow/Keras).

Unlike inflated random-split SER benchmarks that leak speaker voiceprints between train and test folds, this project enforces a **strict speaker-independent (actor-disjoint) split** (`Actor_01–18` train, `Actor_19–21` validation, `Actor_22–24` test) so every test prediction evaluates true generalization to completely unseen voices.

Test the live classifier with your own audio clips at **[codealpha-emotion-recognition.streamlit.app](https://codealpha-emotion-recognition.streamlit.app/)**.

---

## Audio Pipeline & 1D CNN Architecture

```mermaid
flowchart LR
    Audio["Raw Speech Clip (.wav)<br/>RAVDESS · 1,440 Clips · 24 Actors"] --> Norm["Audio Normalization<br/>16 kHz Mono · Pad/Truncate 4.0s<br/>(64,000 Samples)"]
    Norm --> Aug["Train-Only Augmentation<br/>Gaussian Noise (0.005)<br/>Time Stretch (0.9× / 1.1×)<br/>Pitch Shift (±1 Semitone)"]
    Aug --> MFCC["librosa Feature Extraction<br/>40-Band MFCC Sequence"]
    MFCC --> CNN["1D CNN (TensorFlow / Keras)<br/>Conv1D(64) → BN → MaxPool<br/>Conv1D(128) → BN → MaxPool<br/>Conv1D(256) → BN → MaxPool"]
    CNN --> Head["GlobalAveragePooling1D<br/>Dense(128, ReLU) → Softmax(8)"]
    Head --> Classes["8 Emotion Classes<br/>Neutral · Calm · Happy · Sad<br/>Angry · Fearful · Disgust · Surprised"]
```

Shared preprocessing logic in `src/features.py` guarantees bit-consistent feature extraction between offline training (`src/train.py`) and live Streamlit inference (`app.py` / `src/inference.py`).

---

## Speaker-Independent Splitting Discipline

> [!IMPORTANT]
> **Zero Speaker Leakage:** Random clip-level splits on RAVDESS allow a neural network to memorize actor timbre, artificially inflating accuracy to 80–90% while failing on new speakers. This repository partitions strictly by **Actor ID** (`src/config.py`):

| Split | Actors Included | Actor Count | Role |
|---|---|---:|---|
| **Train** | `Actor_01` – `Actor_18` | `18` | Model fitting + on-the-fly acoustic augmentation |
| **Validation** | `Actor_19` – `Actor_21` | `3` | Model selection & early stopping on unseen voices |
| **Test** | `Actor_22` – `Actor_24` | `3` (**180 clips**) | Final untouched generalization evaluation |

*Note: Raw RAVDESS audio files are excluded from Git via `.gitignore` due to repository size constraints.*

---

## Experiments & Honest Results

All evaluations measure **unseen-actor performance** across the **180 held-out clips** from `Actor_22`–`Actor_24`:

| Experiment | Features & Architecture | Training Strategy | Unseen-Actor Test Accuracy | Macro F1 | Key Finding |
|---|---|---|---:|---:|---|
| **Baseline** | 40 MFCCs · 1D CNN (`64→128→256`) | Standard training | 50.56% | 0.445 | Strong training fit, significant speaker overfitting |
| **Exp 1** | 40 MFCCs · Reduced 1D CNN + Dropout/L2 | Heavy capacity reduction | 39.44% | 0.310 | Underfit — cutting capacity alone hurts acoustic representation |
| **Exp 2** | 128-band Mel-Spectrogram · 2D CNN | L2 + Dropout | 23.33% | — | Severe overfitting of parameter-heavy 2D CNN on 1,440 clips |
| **Exp 3 (Selected)** | **40 MFCCs · 1D CNN (`64→128→256`)** | **On-the-fly noise, time-stretch & pitch-shift** | **56.7% – 59.4%** | **0.56 – 0.59** | **Best unseen-speaker generalization** |

> [!NOTE]
> **Reconciling Saved vs. Notebook Runs:** On the 180 unseen-actor test clips, Exp 3 achieved **59.44% test accuracy / 0.59 macro F1** (`test loss = 1.2792`) in the saved production checkpoint evaluation (`results/classification_report.txt`, `models/ser_cnn_exp3_model.keras`) and **56.67% test accuracy (~0.56 macro F1)** in the newer notebook re-execution (`notebooks/CodeAlpha_Task2_Emotion_Recognition.ipynb`). Reporting **56.7%–59.4% accuracy** and **0.56–0.59 macro F1** honestly captures normal stochastic variance on a 180-clip speaker-disjoint test set.

### Per-Class Breakdown (`results/classification_report.txt` · 180 Unseen-Actor Clips)

| Emotion | Precision | Recall | F1-Score | Support |
|:---|---:|---:|---:|---:|
| **Surprised** | 0.63 | 0.79 | **0.70** | 24 |
| **Angry** | 0.62 | 0.75 | **0.68** | 24 |
| **Calm** | 0.87 | 0.54 | **0.67** | 24 |
| **Sad** | 0.62 | 0.54 | 0.58 | 24 |
| **Disgust** | 0.48 | 0.62 | 0.55 | 24 |
| **Fearful** | 0.69 | 0.46 | 0.55 | 24 |
| **Neutral** | 0.55 | 0.50 | 0.52 | 12 |
| **Happy** | 0.44 | 0.50 | 0.47 | 24 |

![Confusion Matrix](results/confusion_matrix.png)

---

## Project Structure

```text
CodeAlpha_Emotion_Recognition/
├── app.py                   # Interactive Streamlit voice emotion web app (uses Exp 3 model)
├── run_pipeline.py          # Runs src.train.train_model() and src.evaluate.evaluate_model()
├── requirements.txt         # Python dependencies
├── src/
│   ├── config.py            # Actor-disjoint split definitions, 16 kHz / 40 MFCC constants, paths
│   ├── data_loader.py       # RAVDESS filename parser & actor-grouped split loader
│   ├── features.py          # Audio normalization, augmentation & librosa MFCC extraction
│   ├── model.py             # 1D CNN (MFCC) and 2D CNN (Mel-Spectrogram) architectures
│   ├── train.py             # Training orchestration & model checkpointing
│   ├── evaluate.py          # Unseen-actor classification report & confusion matrix
│   └── inference.py         # Single-clip inference helper for Streamlit
├── models/
│   ├── ser_cnn_exp3_model.keras  # Production Exp 3 augmented 1D CNN checkpoint
│   ├── ser_cnn_model.keras       # Baseline 1D CNN checkpoint
│   └── label_encoder.pkl         # Fitted 8-class LabelEncoder
├── notebooks/
│   └── CodeAlpha_Task2_Emotion_Recognition.ipynb  # Full EDA, ablations & visualizations
├── results/                 # classification_report.txt, confusion_matrix.png, training history
├── docs/
│   └── banner.svg           # Animated acoustic signal lab hero banner
└── tests/
    ├── test_data_loader.py  # Actor split & zero-leakage verification tests
    └── test_features.py     # Audio normalization & MFCC feature shape tests
```

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Unit Tests (`pytest`)

Verify actor-disjoint data loading and MFCC feature extraction:

```bash
python -m pytest tests/ -v
```

### 3. Launch the Streamlit Web App

Uses the saved Exp 3 checkpoint (`models/ser_cnn_exp3_model.keras`) for real-time audio classification:

```bash
streamlit run app.py
```

### 4. Re-Train & Evaluate Locally (Requires RAVDESS under `data/RAVDESS/`)

```bash
python run_pipeline.py
```
