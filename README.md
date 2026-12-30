<div align="center">

![One sentence, said in seven emotions: calm, happy, sad, angry, fearful, disgusted and surprised](docs/banner.svg)

<p>
  <a href="https://codealpha-emotion-recognition.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit Demo"/></a>
  <img src="https://img.shields.io/badge/Whisper--tiny-First%20Layers%20%2B%20NumPy-FF6F00?style=for-the-badge" alt="First layers of Whisper-tiny, run in NumPy"/>
  <img src="https://img.shields.io/badge/New%20Voices-77.8%25%20RAVDESS%20%C2%B7%2065.7%25%20CREMA--D%20%C2%B7%2055.4%25%20Arabic-E11D48?style=for-the-badge" alt="On new voices: 77.8% on RAVDESS, 65.7% on CREMA-D, 55.4% in Arabic"/>
  <img src="https://img.shields.io/badge/English%20%2B%20Arabic-9%2C378%20Clips%20%C2%B7%20139%20Voices-F59E0B?style=for-the-badge" alt="English and Arabic recordings"/>
  <img src="https://img.shields.io/badge/Split-Actor--Disjoint-10B981?style=for-the-badge" alt="Actor-Disjoint Split"/>
  <img src="https://img.shields.io/badge/pytest-Unit%20Tests-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest"/>
</p>

<p>
  <a href="https://codealpha-emotion-recognition.streamlit.app/"><strong>Launch Voice Emotion App ↗</strong></a> •
  <a href="#how-it-listens">Pipeline</a> •
  <a href="#speaker-independent-splitting-discipline">Anti-Leakage Split</a> •
  <a href="#the-model-in-the-app-against-experiment-4">Results</a> •
  <a href="#quick-start">Quick Start</a>
</p>

</div>

---

## Overview

**Speech Emotion Recognition (SER)** names the emotion in a voice: calm, happy, sad, angry, fearful, disgust or surprised. Record yourself or upload a file. The model in the app listens with the first layers of OpenAI's **Whisper-tiny** and was trained on **85 actors speaking English** and **24 people speaking Arabic**. On voices it never heard it is right on **77.8%** of RAVDESS clips and **65.7%** of CREMA-D clips (English), and on **55.4%** of the Arabic recordings. It says so when it is not sure (see [Results](#experiments--honest-results)).

Unlike inflated random-split SER benchmarks that leak speaker voiceprints between train and test folds, this project enforces a **strict speaker-independent (actor-disjoint) split** so every test prediction evaluates true generalization to completely unseen voices.

Test the live classifier with your own audio clips at **[codealpha-emotion-recognition.streamlit.app](https://codealpha-emotion-recognition.streamlit.app/)**.

---

## How It Listens

**In the app** (`src/speech.py`, `src/listener.py`): find the speech and cut the silence around it → Whisper's 80-band log-mel spectrogram → the two convolutions and first transformer layer of Whisper-tiny, unchanged → average and spread over time → a small network trained here → 7 emotions (calm includes neutral). It runs in NumPy from one 2.5 MB file, and the [portfolio](https://mohamedrefaee.vercel.app/) runs the same file in the browser. A silent recording gets a clear message instead of a guess, and below 50% confidence the app says it is not sure.

**Experiment 4** used a 64-band log-mel spectrogram and four averaged 1D CNNs (`src/train_robust.py`).

**Experiments 1 to 3** used the pipeline below:

```mermaid
flowchart LR
    Audio["Raw Speech Clip (.wav)<br/>RAVDESS · 1,440 Clips · 24 Actors"] --> Norm["Audio Normalization<br/>16 kHz Mono · Pad/Truncate 4.0s<br/>(64,000 Samples)"]
    Norm --> Aug["Train-Only Augmentation<br/>Gaussian Noise (0.005)<br/>Time Stretch (0.9× / 1.1×)<br/>Pitch Shift (±1 Semitone)"]
    Aug --> MFCC["librosa Feature Extraction<br/>40-Band MFCC Sequence"]
    MFCC --> CNN["1D CNN (TensorFlow / Keras)<br/>Conv1D(64) → BN → MaxPool<br/>Conv1D(128) → BN → MaxPool<br/>Conv1D(256) → BN → MaxPool"]
    CNN --> Head["GlobalAveragePooling1D<br/>Dense(128, ReLU) → Softmax(8)"]
    Head --> Classes["8 Emotion Classes<br/>Neutral · Calm · Happy · Sad<br/>Angry · Fearful · Disgust · Surprised"]
```

Shared preprocessing logic in `src/features.py` guarantees bit-consistent feature extraction between offline training (`src/train.py`) and the evaluation (`src/evaluate.py`).

---

## Speaker-Independent Splitting Discipline

> [!IMPORTANT]
> **Zero Speaker Leakage:** Random clip-level splits on RAVDESS allow a neural network to memorize actor timbre, artificially inflating accuracy to 80–90% while failing on new speakers. This repository partitions strictly by **Actor ID** (`src/config.py`):

| Split | Actors Included | Actor Count | Role |
|---|---|---:|---|
| **Train** | `Actor_01` – `Actor_18` | `18` | Model fitting + on-the-fly acoustic augmentation |
| **Validation** | `Actor_19` – `Actor_21` | `3` | Model selection & early stopping on unseen voices |
| **Test** | `Actor_22` – `Actor_24` | `3` (**180 clips**) | Final untouched generalization evaluation |

CREMA-D (91 actors) is split the same way: 67 actors train, 12 validate and 12 test, listed in `src/config.py`.

The Arabic set has only 24 speakers, so all of them train the app's model. Its Arabic score comes from six more models, each trained without a sixth of the speakers and tested on those (`src/evaluate_arabic.py`).

*Note: Raw audio files are excluded from Git via `.gitignore` due to repository size constraints.*

---

## Experiments & Honest Results

These experiments were measured on the **180 held-out clips** from RAVDESS `Actor_22`–`Actor_24`, with 8 emotions:

| Experiment | Features & Architecture | Training Strategy | Unseen-Actor Test Accuracy | Macro F1 | Key Finding |
|---|---|---|---:|---:|---|
| **Baseline** | 40 MFCCs · 1D CNN (`64→128→256`) | Standard training | 50.56% | 0.445 | Strong training fit, significant speaker overfitting |
| **Exp 1** | 40 MFCCs · Reduced 1D CNN + Dropout/L2 | Heavy capacity reduction | 39.44% | 0.310 | Underfit — cutting capacity alone hurts acoustic representation |
| **Exp 2** | 128-band Mel-Spectrogram · 2D CNN | L2 + Dropout | 23.33% | — | Severe overfitting of parameter-heavy 2D CNN on 1,440 clips |
| **Exp 3** | **40 MFCCs · 1D CNN (`64→128→256`)** | **On-the-fly noise, time-stretch & pitch-shift** | **56.7% – 59.4%** | **0.56 – 0.59** | Good on clean clips, breaks on real recordings (below) |
| **Exp 4** | **64-band log-mel, speech only · four averaged 1D CNNs** | **Pitch, speed, noise, masking, mixup** | **66.1%** | **0.64** | Holds up with noise and silence, but fails on another dataset (below) |

### The model in the app, against Experiment 4

Experiment 4 looked good on RAVDESS and was still wrong for most people who tried it. CREMA-D showed why: on 984 clips from 12 new actors it was right only 19% of the time. Both models below count neutral and calm as one emotion (`python -m src.evaluate_robust`, saved in `results/robustness.txt`):

| Recording of a voice neither model heard | Exp 4 | In the app |
|:---|---:|---:|
| RAVDESS clip | 67.8% | **77.8%** |
| RAVDESS, 3 s of silence first | 68.9% | **75.6%** |
| RAVDESS, noisy room | 71.1% | **77.8%** |
| RAVDESS, phone call | 68.3% | **76.7%** |
| CREMA-D clip | 19.0% | **65.7%** |
| CREMA-D, 3 s of silence first | 15.2% | **61.9%** |
| CREMA-D, noisy room | 17.6% | **63.0%** |
| CREMA-D, phone call | 19.3% | **62.1%** |

When the app is sure (79% of the RAVDESS clips, 69% of the CREMA-D clips) it is right on 85% and 74% of them.

### Arabic

Trained on English only, the model was right on just **19.6%** of 496 Arabic recordings (angry, happy, sad and neutral, in four dialects). With Arabic in the training it is right on **55.4%**, measured on speakers it did not hear (`python -m src.evaluate_arabic`, saved in `results/arabic.txt`):

| Hejazi | Moroccan | Jordanian | Najdi | All |
|---:|---:|---:|---:|---:|
| 62.1% | 57.3% | 51.6% | 50.8% | **55.4%** |

This cost some accuracy on RAVDESS: 80.6% before, 77.8% now. Most of that is luck of the draw: over five trainings each, RAVDESS averaged 79.1% without Arabic and 78.0% with it.

### Limits

- The recordings are acted, so everyday speech will score lower.
- Egyptian and other dialects are not tested, and neither are fearful, disgust and surprised in Arabic.
- The weakest emotions are sad on RAVDESS (recall 0.42), fearful on CREMA-D (0.50) and happy in Arabic (0.42).

> [!NOTE]
> **Reconciling Saved vs. Notebook Runs:** On the 180 unseen-actor test clips, Exp 3 achieved **59.44% test accuracy / 0.59 macro F1** (`test loss = 1.2792`) in the saved production checkpoint evaluation (`results/classification_report.txt`, `models/ser_cnn_exp3_model.keras`) and **56.67% test accuracy (~0.56 macro F1)** in the newer notebook re-execution (`notebooks/CodeAlpha_Task2_Emotion_Recognition.ipynb`). Reporting **56.7%–59.4% accuracy** and **0.56–0.59 macro F1** honestly captures normal stochastic variance on a 180-clip speaker-disjoint test set.

### Exp 3 Per-Class Breakdown (`results/classification_report.txt` · 180 Unseen-Actor Clips)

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
├── app.py                   # Interactive Streamlit voice emotion app: record or upload
├── run_pipeline.py          # Runs src.train.train_model() and src.evaluate.evaluate_model()
├── requirements.txt         # Python dependencies
├── src/
│   ├── config.py            # Actor-disjoint split definitions, 16 kHz / 40 MFCC constants, paths
│   ├── data_loader.py       # RAVDESS filename parser & actor-grouped split loader
│   ├── features.py          # Audio normalization, augmentation & librosa MFCC extraction
│   ├── model.py             # 1D CNN (MFCC) and 2D CNN (Mel-Spectrogram) architectures
│   ├── train.py             # Training orchestration & model checkpointing
│   ├── evaluate.py          # Unseen-actor classification report & confusion matrix
│   ├── speech.py            # Finds the speech and turns it into what the app's model hears
│   ├── listener.py          # The model in the app, in NumPy
│   ├── train_listener.py    # Trains the model in the app
│   ├── evaluate_arabic.py   # The app's model on Arabic speakers it never heard
│   ├── train_robust.py      # Trains Exp 4
│   ├── evaluate_robust.py   # Exp 4 against the app on both datasets and altered recordings
│   └── inference.py         # Prediction for the app
├── models/
│   ├── voicenet.bin              # Used by the app
│   ├── ser_robust.keras          # Exp 4
│   ├── ser_cnn_exp3_model.keras  # Exp 3 augmented 1D CNN checkpoint
│   ├── ser_cnn_model.keras       # Baseline 1D CNN checkpoint
│   └── label_encoder.pkl         # Fitted 8-class LabelEncoder
├── notebooks/
│   └── CodeAlpha_Task2_Emotion_Recognition.ipynb  # Full EDA, ablations & visualizations
├── results/                 # classification_report.txt, confusion_matrix.png, training history
├── docs/
│   └── banner.svg           # Animated banner with a sentence from RAVDESS
└── tests/
    ├── test_data_loader.py  # Actor split & zero-leakage verification tests
    ├── test_speech.py       # Silence, noise, loudness, length and file format tests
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

Uses `models/voicenet.bin`:

```bash
streamlit run app.py
```

### 4. Re-Train & Evaluate Locally (Requires RAVDESS under `data/RAVDESS/`)

```bash
python run_pipeline.py          # baseline experiments
pip install torch safetensors
python -m src.train_listener    # the model in the app; its docstring lists the downloads
python -m src.evaluate_arabic
python -m src.evaluate_robust
```

---

## Credits

- [RAVDESS](https://zenodo.org/records/1188976), Livingstone & Russo 2018, CC BY-NC-SA 4.0
- [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), Cao et al. 2014, Open Database License
- [Arabic Multi-Dialect Emotional Speech](https://huggingface.co/datasets/datahiveai/arabic-multidialect-emotional-speech-demo), DataHive AI, CC BY-NC 4.0. `models/voicenet.bin` was trained on it and on RAVDESS, so use that file for non-commercial work only.
- [Whisper-tiny](https://huggingface.co/openai/whisper-tiny), OpenAI, Apache 2.0. `models/voicenet.bin` contains its first layers, stored as 8-bit numbers.
