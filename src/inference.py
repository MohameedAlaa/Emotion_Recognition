from typing import Dict, Tuple

import librosa

from src.listener import EMOTIONS, hear
from src.speech import RATE


def predict(audio_file) -> Tuple[str, Dict[str, float]]:
    """
    Predicts the emotion in a recording (a path or an open file, of any length).

    Returns the likeliest emotion and the probability of each one.
    Raises src.speech.NoSpeechError when the recording is silent or too short.
    """
    audio, _ = librosa.load(audio_file, sr=RATE, mono=True, duration=60)
    probabilities = hear(audio)
    return EMOTIONS[int(probabilities.argmax())], dict(zip(EMOTIONS, map(float, probabilities)))
