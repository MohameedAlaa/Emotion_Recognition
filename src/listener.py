"""
The model in the app, in NumPy: the first layers of OpenAI's Whisper-tiny and the emotion part
trained in src/train_listener.py. The portfolio runs the same file in the browser.
"""
from functools import lru_cache

import librosa
import numpy as np
from scipy.special import erf

from src.config import LISTENER_PATH
from src.speech import RATE, find_speech

EMOTIONS = ["calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]  # calm includes neutral
WIDTH, HEADS, BANDS = 384, 6, 80
LONGEST = 4 * RATE
SURE = 0.5  # below this the app says it is not sure; chosen on the validation actors

_WINDOW = np.hanning(401)[:-1].astype(np.float32)
_FILTERS = librosa.filters.mel(sr=RATE, n_fft=400, n_mels=BANDS).astype(np.float32)
# (name, inputs, outputs); a name without inputs is a layer normalisation
LAYERS = [("conv1", 3 * BANDS, WIDTH), ("conv2", 3 * WIDTH, WIDTH), ("norm1", None, WIDTH), ("query", WIDTH, WIDTH),
          ("key", WIDTH, WIDTH), ("value", WIDTH, WIDTH), ("out", WIDTH, WIDTH), ("norm2", None, WIDTH),
          ("wide", WIDTH, 4 * WIDTH), ("narrow", 4 * WIDTH, WIDTH), ("hidden", 2 * WIDTH, 256), ("answer", 256, len(EMOTIONS))]


def save(layers, path):
    """Every scale and bias as float32, then every weight as int8. `layers` maps a name to (weights, bias)."""
    head, body = [], []
    for name, inputs, _ in LAYERS:
        weights, bias = layers[name]
        scale = weights if inputs is None else np.maximum(np.abs(weights).max(axis=1), 1e-9) / 127
        head += [scale, bias]
        if inputs:
            body.append(np.round(weights / scale[:, None]).astype(np.int8).tobytes())
    path.write_bytes(np.concatenate(head).astype("<f4").tobytes() + b"".join(body))


@lru_cache(maxsize=1)
def load(path=LISTENER_PATH):
    data = path.read_bytes()
    at, body, net = 0, sum(8 * out for _, _, out in LAYERS), {}
    for name, inputs, out in LAYERS:
        scale, bias = np.frombuffer(data, "<f4", 2 * out, at).reshape(2, out)
        at += 8 * out
        if inputs:
            weights = np.frombuffer(data, np.int8, inputs * out, body).reshape(out, inputs)
            body += inputs * out
            scale = weights * scale[:, None]
        net[name] = scale, bias
    return net


def log_mel(audio):
    """Whisper's own picture of a sound: 80 loudness bands every 10 ms."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, 200, mode="reflect"), 400)[::160][:-1]
    power = np.abs(np.fft.rfft(frames * _WINDOW)).astype(np.float32) ** 2
    x = np.log10(np.maximum(power @ _FILTERS.T, 1e-10))
    return (np.maximum(x, x.max() - 8) + 4) / 4


def _gelu(x):
    return x * (1 + erf(x / np.float32(np.sqrt(2)))) / 2


def _softmax(x):
    odds = np.exp(x - x.max(axis=-1, keepdims=True))
    return odds / odds.sum(axis=-1, keepdims=True)


def features(net, audio):
    """What Whisper's first layer hears in up to 4 seconds of speech: its average and its spread."""
    def dense(name, x):
        return x @ net[name][0].T + net[name][1]

    def norm(name, x):
        x = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
        return x * net[name][0] + net[name][1]

    def conv(name, x, stride):
        x = np.pad(x, ((1, 1), (0, 0)))
        return _gelu(dense(name, np.concatenate([x[:-2], x[1:-1], x[2:]], axis=1)[::stride]))

    x = conv("conv2", conv("conv1", log_mel(np.pad(audio, (0, -len(audio) % 320))), 1), 2)
    steps, half = len(x), WIDTH // 2
    angle = np.arange(steps)[:, None] * np.exp(-np.log(10000) / (half - 1) * np.arange(half))
    x = x + np.concatenate([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)
    query, key, value = (dense(name, norm("norm1", x)).reshape(steps, HEADS, -1).transpose(1, 0, 2) for name in ("query", "key", "value"))
    heard = _softmax(query @ key.transpose(0, 2, 1) / np.sqrt(WIDTH // HEADS)) @ value
    x = x + dense("out", heard.transpose(1, 0, 2).reshape(steps, WIDTH))
    x = x + dense("narrow", _gelu(dense("wide", norm("norm2", x))))
    return np.concatenate([x.mean(axis=0), np.sqrt(np.maximum(x.var(axis=0), 1e-6))]).astype(np.float32)


def hear(audio):
    """One probability per emotion for 16 kHz mono audio. Raises NoSpeechError when nobody speaks."""
    net, speech = load(), find_speech(audio)
    count = min(4, -(-len(speech) // LONGEST))  # a long recording is heard in up to 4 pieces, spread evenly
    starts = [0] if count == 1 else [(len(speech) - LONGEST) * i // (count - 1) for i in range(count)]
    x = np.stack([features(net, speech[start:start + LONGEST]) for start in starts])
    x = np.maximum(x @ net["hidden"][0].T + net["hidden"][1], 0)
    return _softmax(x @ net["answer"][0].T + net["answer"][1]).mean(axis=0)
