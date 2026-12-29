"""
Train experiment 4, the app's model before src/train_listener.py: four small 1D CNNs, averaged.

It hears the same voices as experiment 3 (actors 1-18), but cut to the speech itself, limited to
the band a phone carries, and also pitched, sped up, slowed down and buried in noise.

Run: python -m src.train_robust   (needs RAVDESS in data/RAVDESS, and `pip install torch`)
"""
import librosa
import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F
from torch import nn

from src.config import CLASSES, ROBUST_MODEL_PATH
from src.data_loader import load_dataset_paths
from src.speech import BANDS, RATE, STEPS, log_mel, to_window

WIDTHS, KERNELS, DROP = (67, 89, 112, 134), (5, 5, 3, 3), 0.1
EPOCHS, SEEDS = 50, (1, 2, 3, 4)


def add_noise(audio, rng):
    noise = rng.standard_normal(len(audio)).astype(np.float32)
    if rng.random() < 0.5:  # a low rumble instead of a hiss
        noise = np.cumsum(noise)
        noise = (noise - np.convolve(noise, np.ones(400) / 400, "same")).astype(np.float32)
    loudness = np.sqrt((audio ** 2).mean()) / np.sqrt((noise ** 2).mean())
    return audio + noise * loudness * 10 ** (-rng.uniform(8, 30) / 20)


def training_features(paths, labels):
    rng, samples = np.random.default_rng(0), []
    for path, label in zip(paths, labels):
        audio = librosa.load(path, sr=RATE, mono=True)[0]
        speech = librosa.effects.trim(audio / np.abs(audio).max(), top_db=30)[0]
        voices = [speech]
        voices += [librosa.effects.pitch_shift(speech, sr=RATE, n_steps=n) for n in (-2, -1, 1, 2)]
        voices += [librosa.effects.time_stretch(speech, rate=r) for r in (0.88, 1.12)]
        for voice in voices:
            for version in (voice, add_noise(voice, rng)):
                samples.append((CLASSES.index(label), log_mel(version).astype(np.float16)))
    return samples


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers, before = [], BANDS
        for i, (width, kernel) in enumerate(zip(WIDTHS, KERNELS)):
            layers += [nn.Conv1d(before, width, kernel, padding=kernel // 2, bias=False), nn.BatchNorm1d(width), nn.ReLU()]
            layers += [nn.MaxPool1d(2)] if i < 3 else []
            layers += [nn.Dropout1d(DROP)]
            before = width
        self.body, self.head = nn.Sequential(*layers), nn.Linear(2 * before, len(CLASSES))

    def forward(self, x):
        x = self.body(x)
        return self.head(F.dropout(torch.cat([x.mean(2), x.amax(2)], 1), 0.5, self.training))


def epoch_batches(samples, rng, size=64):
    chosen = rng.permutation(len(samples))[:6400]
    x = np.empty((len(chosen), BANDS, STEPS), np.float32)
    for row, i in enumerate(chosen):
        window = to_window(samples[i][1], rng.random()).copy()
        for _ in range(2):  # hide a few bands and a short moment
            bands, steps = rng.integers(0, 10), rng.integers(0, 20)
            band, step = rng.integers(0, BANDS - bands), rng.integers(0, STEPS - steps)
            window[:, band:band + bands] = 0
            window[step:step + steps] = window.min()
        x[row] = window.T
    x = torch.from_numpy(x)
    y = F.one_hot(torch.tensor([samples[i][0] for i in chosen]), len(CLASSES)).float()
    for k in range(0, len(chosen), size):
        bx, by = x[k:k + size], y[k:k + size]
        if rng.random() < 0.5:  # mix pairs of voices
            share = rng.beta(0.3, 0.3)
            share, other = float(max(share, 1 - share)), torch.randperm(len(bx))
            bx, by = share * bx + (1 - share) * bx[other], share * by + (1 - share) * by[other]
        yield bx, by


def train_one(samples, seed):
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), Net()
    optimizer = torch.optim.AdamW(net.parameters(), weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=EPOCHS * 100)
    for epoch in range(EPOCHS):
        net.train()
        for x, y in epoch_batches(samples, rng):
            loss = F.cross_entropy(net(x), y, label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"seed {seed} epoch {epoch + 1}: loss {loss.item():.3f}", flush=True)
    return net.state_dict()


def to_keras(states):
    """One Keras model that averages the trained networks, so the app needs TensorFlow only."""
    layers = tf.keras.layers
    inputs = tf.keras.Input((STEPS, BANDS))
    answers = []
    for state in states:
        weight = lambda name: state[name].numpy()
        x, at = inputs, 0
        for i, (width, kernel) in enumerate(zip(WIDTHS, KERNELS)):
            conv, norm = layers.Conv1D(width, kernel, padding="same", use_bias=False), layers.BatchNormalization(epsilon=1e-5)
            x = layers.ReLU()(norm(conv(x)))
            conv.set_weights([weight(f"body.{at}.weight").transpose(2, 1, 0)])
            norm.set_weights([weight(f"body.{at + 1}.{n}") for n in ("weight", "bias", "running_mean", "running_var")])
            if i < 3:
                x = layers.MaxPooling1D(2)(x)
            at += 5 if i < 3 else 4
        x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
        head = layers.Dense(len(CLASSES), activation="softmax")
        answers.append(head(x))
        head.set_weights([weight("head.weight").T, weight("head.bias")])
    return tf.keras.Model(inputs, layers.Average()(answers))


if __name__ == "__main__":
    (paths, labels), _, _ = load_dataset_paths()
    samples = training_features(paths, labels)
    to_keras([train_one(samples, seed) for seed in SEEDS]).save(ROBUST_MODEL_PATH)
    print(f"Saved {ROBUST_MODEL_PATH}")
