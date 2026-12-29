"""
How often is the model right on test voices it never heard (RAVDESS actors 22-24 and 12 actors of
CREMA-D), recorded in different ways? Compares the model in the app with experiment 4, and
writes results/robustness.txt. Neutral and calm count as one emotion for both.

Run: python -m src.evaluate_robust   (needs both datasets, see src/train_listener.py)
"""
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
from sklearn.metrics import classification_report

from src.config import RESULTS_DIR, ROBUST_MODEL_PATH
from src.data_loader import load_crema_paths, load_dataset_paths
from src.listener import EMOTIONS, SURE, hear
from src.speech import BANDS, RATE, STEPS, NoSpeechError, windows


def recordings(clip, rng):
    peak, silence = np.abs(clip).max(), np.zeros(3 * RATE, np.float32)
    phone = librosa.resample(librosa.resample(clip, orig_sr=RATE, target_sr=8000), orig_sr=8000, target_sr=RATE)
    noise = lambda n, level: rng.normal(0, level * peak, n).astype(np.float32)
    middle = np.concatenate([silence[:24000], clip, silence[:24000]])
    return {
        "Dataset clip": clip,
        "3 s of silence first": np.concatenate([silence, clip]),
        "Noise around the speech": middle + noise(len(middle), 0.01),
        "Noisy room": clip + noise(len(clip), 0.02),
        "Phone call": phone,
        "Quiet microphone": clip * 0.05,
    }


def listen(job):
    """For every way of recording: the app's probabilities (None: no speech) and experiment 4's input."""
    number, path = job
    takes = recordings(librosa.load(path, sr=RATE, mono=True)[0], np.random.default_rng(number))
    answers = {}
    for name, audio in takes.items():
        try:
            answers[name] = hear(audio), windows(audio)
        except NoSpeechError:
            answers[name] = None, np.empty((0, STEPS, BANDS), np.float32)
    return answers


def main():
    import tensorflow as tf
    before = tf.keras.models.load_model(ROBUST_MODEL_PATH, compile=False)
    lines, reports = [f"{'Recording':34s}{'Experiment 4':>14s}{'In the app':>12s}"], []
    for dataset, (paths, labels) in (("RAVDESS", load_dataset_paths()[2]), ("CREMA-D", load_crema_paths()[2])):
        truth = np.array(["calm" if label == "neutral" else label for label in labels])
        with ProcessPoolExecutor(6) as pool:
            heard = list(pool.map(listen, enumerate(paths), chunksize=8))
        for name in heard[0]:
            inputs = [answers[name][1] for answers in heard]
            owner = np.repeat(np.arange(len(heard)), [len(x) for x in inputs])
            each = before.predict(np.concatenate(inputs), verbose=0, batch_size=256)
            old = np.stack([each[owner == i].mean(axis=0) if len(x) else np.zeros(8) for i, x in enumerate(inputs)])
            old = np.concatenate([old[:, :2].sum(axis=1, keepdims=True), old[:, 2:]], axis=1)  # neutral + calm
            new = [answers[name][0] for answers in heard]
            name_of = lambda p: "no answer" if p is None or not p.any() else EMOTIONS[int(p.argmax())]
            was, now = np.array([name_of(p) for p in old]), np.array([name_of(p) for p in new])
            lines.append(f"{dataset + ', ' + name:34s}{(was == truth).mean():>14.1%}{(now == truth).mean():>12.1%}")
            if name == "Dataset clip":
                sure = np.array([p is not None and p.max() >= SURE for p in new])
                reports.append(f"In the app, {dataset} ({len(truth)} clips). Sure of {sure.mean():.0%} of them, and right on "
                               f"{(now == truth)[sure].mean():.0%} of those.\n" + classification_report(truth, now, zero_division=0))
    text = "\n".join(lines) + "\n\n" + "\n".join(reports)
    print(text)
    (RESULTS_DIR / "robustness.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
