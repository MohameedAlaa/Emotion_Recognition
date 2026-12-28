"""
Turn any recording into what the emotion model listens to.

Recordings differ from the training clips: silence before the words, other lengths, cheap
microphones, phone calls, room noise. So the speech is found first, only the band a phone carries
is used, and the loudness is levelled out.
"""
import librosa
import numpy as np

RATE = 16000
BANDS = 64
STEPS = 160          # one window: 2 seconds, 12.5 ms per step
FFT, HOP = 512, 200
MIN_SPEECH = 0.4     # seconds
_WINDOW = np.hanning(FFT).astype(np.float32)
_FILTERS = librosa.filters.mel(sr=RATE, n_fft=FFT, n_mels=BANDS, fmin=60, fmax=3800).astype(np.float32)


class NoSpeechError(ValueError):
    """The recording is silent or too short to judge."""


def find_speech(audio: np.ndarray) -> np.ndarray:
    """Cut the silence off both ends. Raises NoSpeechError when nothing is left."""
    if len(audio) < MIN_SPEECH * RATE or np.abs(audio).max() < 0.0005:
        raise NoSpeechError("I can't hear any speech in this recording.")
    audio = audio / np.abs(audio).max()
    level = librosa.power_to_db(librosa.feature.rms(y=audio, frame_length=1024, hop_length=256)[0] ** 2, ref=np.max)
    # Speech rises and falls. A steady hum or hiss does not.
    if np.percentile(level, 10) > -6.0:
        raise NoSpeechError("I can't hear any speech in this recording.")
    # In a noisy room the noise can lie above the usual 30 dB below the peak.
    loud = np.nonzero(level > max(-30.0, min(np.percentile(level, 10) + 6.0, -12.0)))[0]
    speech = audio[max(0, loud[0] * 256 - 512):(loud[-1] + 1) * 256 + 512]
    if len(speech) < MIN_SPEECH * RATE:
        raise NoSpeechError("This recording is too short. Say a full sentence.")
    return speech


def log_mel(audio: np.ndarray) -> np.ndarray:
    audio = np.pad(audio, (0, max(0, FFT - len(audio))))
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT)[::HOP] * _WINDOW
    power = np.abs(np.fft.rfft(frames)).astype(np.float32) ** 2
    return np.log(power @ _FILTERS.T + 1e-6)


def to_window(features: np.ndarray, at: float = 0.5) -> np.ndarray:
    """Level the loudness and take one window; `at` (0 to 1) says from where."""
    x = features.astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1e-3)
    if len(x) >= STEPS:
        start = int(at * (len(x) - STEPS))
        return x[start:start + STEPS]
    out = np.full((STEPS, BANDS), x.min(), np.float32)
    start = int(at * (STEPS - len(x)))
    out[start:start + len(x)] = x
    return out


def windows(audio: np.ndarray) -> np.ndarray:
    """Every window the model should hear: one for a sentence, more for a longer recording."""
    features = log_mel(find_speech(audio))
    count = 1 if len(features) <= STEPS * 1.5 else min(12, int(np.ceil(len(features) / (STEPS / 2))))
    return np.stack([to_window(features, at) for at in ([0.5] if count == 1 else np.linspace(0, 1, count))])
