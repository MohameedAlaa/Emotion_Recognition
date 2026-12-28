from functools import lru_cache
from typing import Dict, Tuple

import librosa
import tensorflow as tf

from src.config import CLASSES, ROBUST_MODEL_PATH
from src.speech import RATE, windows


@lru_cache(maxsize=1)
def load_model():
    return tf.keras.models.load_model(ROBUST_MODEL_PATH, compile=False)


def predict(audio_file) -> Tuple[str, Dict[str, float]]:
    """
    Predicts the emotion in a recording (a path or an open file, of any length).

    Returns the likeliest emotion and the probability of each one.
    Raises src.speech.NoSpeechError when the recording is silent or too short.
    """
    audio, _ = librosa.load(audio_file, sr=RATE, mono=True, duration=60)
    probabilities = load_model().predict(windows(audio), verbose=0).mean(axis=0)
    return CLASSES[int(probabilities.argmax())], dict(zip(CLASSES, map(float, probabilities)))
