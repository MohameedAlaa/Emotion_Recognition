"""
Train the model in the app. The first layers of Whisper-tiny, which OpenAI trained on many voices
and languages, stay as they are. Only the part that turns what they hear into an emotion is
trained, on RAVDESS and CREMA-D.

Needs `pip install torch safetensors`, and in data/:
  RAVDESS/Actor_XX/*.wav       https://zenodo.org/records/1188976
  CREMA-D/AudioWAV/*.wav       https://github.com/CheyneyComputerScience/CREMA-D
  whisper-tiny.safetensors     https://huggingface.co/openai/whisper-tiny (model.safetensors)

Run: python -m src.train_listener
"""
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

from src.config import DATA_DIR, LISTENER_PATH
from src.data_loader import load_crema_paths, load_dataset_paths
from src.listener import EMOTIONS, LONGEST, features, save
from src.speech import RATE, NoSpeechError, find_speech

WHISPER = DATA_DIR.parent / "whisper-tiny.safetensors"
VERSIONS = 6  # each clip as recorded, and changed in five ways


def whisper_layers():
    from safetensors.numpy import load_file
    tensors = load_file(WHISPER)
    get = lambda name: tensors[f"model.encoder.{name}"].astype(np.float32)
    layers = {f"conv{i}": (get(f"conv{i}.weight").transpose(0, 2, 1).reshape(384, -1), get(f"conv{i}.bias")) for i in (1, 2)}
    for ours, theirs in {"norm1": "self_attn_layer_norm", "query": "self_attn.q_proj", "key": "self_attn.k_proj",
                         "value": "self_attn.v_proj", "out": "self_attn.out_proj", "norm2": "final_layer_norm",
                         "wide": "fc1", "narrow": "fc2"}.items():
        weights = get(f"layers.0.{theirs}.weight")
        layers[ours] = weights, np.zeros(len(weights), np.float32) if ours == "key" else get(f"layers.0.{theirs}.bias")
    return layers


def change(audio, rng):
    """Another speed, a phone line, or background noise, each some of the time."""
    if rng.random() < 0.6:
        audio = np.interp(np.arange(0, len(audio) - 1, rng.uniform(0.88, 1.14)), np.arange(len(audio)), audio)
    if rng.random() < 0.25:
        spectrum, hertz = np.fft.rfft(audio), np.fft.rfftfreq(len(audio), 1 / RATE)
        spectrum[(hertz > rng.uniform(3200, 6000)) | (hertz < rng.uniform(50, 250))] = 0
        audio = np.fft.irfft(spectrum, len(audio))
    if rng.random() < 0.6:
        noise = rng.standard_normal(len(audio))
        if rng.random() < 0.5:  # a low rumble instead of a hiss
            noise = np.cumsum(noise)
            noise -= np.convolve(noise, np.ones(400) / 400, "same")
        audio = audio + noise * np.sqrt((audio ** 2).mean() / (noise ** 2).mean()) * 10 ** (-rng.uniform(5, 30) / 20)
    return audio.astype(np.float32)


def _clip_features(job):
    path, layers = job
    try:
        speech = find_speech(librosa.load(path, sr=RATE, mono=True)[0])
    except NoSpeechError:
        return None
    rng = np.random.default_rng(zlib.crc32(Path(path).name.encode()))
    takes = [speech] + [change(speech, rng) for _ in range(VERSIONS - 1)]
    return np.stack([features(layers, take[:LONGEST]) for take in takes])


def sampling_weights(y, crema):
    """Every emotion equally often. Where both datasets have it, 70% of the time from CREMA-D."""
    weights = np.zeros(len(y))
    for emotion in range(len(EMOTIONS)):
        shared = ((y == emotion) & crema).any()
        for source, share in ((crema, 0.7), (~crema, 0.3 if shared else 0.4)):
            chosen = (y == emotion) & source
            weights[chosen] = share / max(chosen.sum(), 1)
    return weights / weights.sum()


def train_answer(x, y, weights, epochs=12, batch=128):
    import torch
    from torch import nn
    torch.manual_seed(0)
    rng, mean, spread = np.random.default_rng(0), x.mean(axis=0), x.std(axis=0) + 1e-5
    x, y = torch.from_numpy((x - mean) / spread), torch.from_numpy(y)
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, len(EMOTIONS)))
    steps, optimizer = len(x) // batch, torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=epochs * steps)
    for epoch in range(epochs):
        for chosen in np.array_split(rng.choice(len(x), steps * batch, p=weights), steps):
            loss = nn.functional.cross_entropy(net(x[chosen]), y[chosen], label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"epoch {epoch + 1}: loss {loss.item():.3f}", flush=True)
    hidden, bias, answer, answer_bias = (p.detach().numpy() for p in net.parameters())
    # The levelling of the inputs is folded into the first layer.
    return {"hidden": (hidden / spread, bias - (hidden / spread) @ mean), "answer": (answer, answer_bias)}


def main():
    (ravdess, ravdess_labels), _, _ = load_dataset_paths()
    (crema, crema_labels), _, _ = load_crema_paths()
    layers = whisper_layers()
    with ProcessPoolExecutor(6) as pool:
        heard = list(pool.map(_clip_features, ((path, layers) for path in ravdess + crema), chunksize=8))
    labels = [EMOTIONS.index("calm" if label == "neutral" else label) for label in ravdess_labels + crema_labels]
    kept = [i for i, x in enumerate(heard) if x is not None]
    x = np.concatenate([heard[i] for i in kept])
    y = np.repeat([labels[i] for i in kept], VERSIONS)
    from_crema = np.repeat([i >= len(ravdess) for i in kept], VERSIONS)
    layers.update(train_answer(x, y, sampling_weights(y, from_crema)))
    save(layers, LISTENER_PATH)
    print(f"Saved {LISTENER_PATH}")


if __name__ == "__main__":
    main()
