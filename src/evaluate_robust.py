"""
How often is the app right on the test voices (actors 22-24), recorded in different ways?
Compares the model in the app with experiment 3, and writes results/robustness.txt.

Run: python -m src.evaluate_robust
"""
import pickle

import librosa
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

from src.config import CLASSES, ENCODER_PATH, MODEL_PATH, RESULTS_DIR
from src.data_loader import load_dataset_paths
from src.features import extract_mfcc
from src.inference import load_model
from src.speech import BANDS, RATE, STEPS, NoSpeechError, windows


def recordings(clip, rng):
    peak, silence = np.abs(clip).max(), np.zeros(3 * RATE, np.float32)
    phone = librosa.resample(librosa.resample(clip, orig_sr=RATE, target_sr=8000), orig_sr=8000, target_sr=RATE)
    noise = lambda n, level: rng.normal(0, level * peak, n).astype(np.float32)
    middle = np.concatenate([silence[:24000], clip, silence[:24000]])
    return {
        "RAVDESS clip": clip,
        "3 s of silence first": np.concatenate([silence, clip]),
        "6 s, noise around the speech": middle + noise(len(middle), 0.01),
        "Noisy room": clip + noise(len(clip), 0.02),
        "Phone call": phone,
        "Quiet microphone": clip * 0.05,
    }


def hear(audio):
    try:
        return windows(audio)
    except NoSpeechError:  # counted as a wrong answer
        return np.empty((0, STEPS, BANDS), np.float32)


def main():
    _, _, (paths, labels) = load_dataset_paths()
    rng, takes = np.random.default_rng(1), {}
    for path in paths:
        for name, audio in recordings(librosa.load(path, sr=RATE, mono=True)[0], rng).items():
            takes.setdefault(name, []).append(audio)

    old = tf.keras.models.load_model(MODEL_PATH)
    with open(ENCODER_PATH, "rb") as f:
        encoder = pickle.load(f)
    truth = np.array(labels)
    lines = [f"{'Recording':30s}{'Experiment 3':>14s}{'In the app':>12s}"]
    report = ""
    for name, audios in takes.items():
        before = encoder.classes_[old.predict(np.array([extract_mfcc(audio_data=a) for a in audios]), verbose=0).argmax(1)]
        heard = [hear(a) for a in audios]
        owner = np.repeat(np.arange(len(heard)), [len(w) for w in heard])
        each = load_model().predict(np.concatenate(heard), verbose=0)
        after = np.array([CLASSES[each[owner == i].mean(axis=0).argmax()] if len(heard[i]) else "no answer"
                          for i in range(len(heard))])
        lines.append(f"{name:30s}{(before == truth).mean():>14.1%}{(after == truth).mean():>12.1%}")
        report = report or classification_report(truth, after, zero_division=0)
    text = "\n".join(lines) + "\n\nIn the app, on the RAVDESS clips:\n" + report
    print(text)
    (RESULTS_DIR / "robustness.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
