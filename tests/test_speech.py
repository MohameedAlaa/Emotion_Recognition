import io

import numpy as np
import pytest
import soundfile as sf

from src.inference import predict
from src.listener import EMOTIONS, hear
from src.speech import BANDS, RATE, STEPS, NoSpeechError, find_speech, windows


def voice(seconds=2.0, rate=RATE):
    """A buzzing, wavering tone: enough like a voice to pass through the whole path."""
    t = np.arange(int(seconds * rate)) / rate
    pitch = np.cumsum(140 + 25 * np.sin(2 * np.pi * 2 * t)) / rate
    buzz = sum(np.sin(2 * np.pi * k * pitch) / k for k in range(1, 12))
    return (0.2 * buzz * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def wav(audio, rate=RATE):
    file = io.BytesIO()
    sf.write(file, audio, rate, format="WAV")
    file.seek(0)
    return file


def test_silence_around_the_speech_is_cut():
    silence = np.zeros(RATE * 3, np.float32)
    found = find_speech(np.concatenate([silence, voice(), silence]))
    assert 1.8 * RATE < len(found) < 2.3 * RATE


def test_noise_around_the_speech_is_cut():
    rng, silence = np.random.default_rng(0), np.zeros(RATE * 2, np.float32)
    audio = np.concatenate([silence, voice(), silence])
    found = find_speech(audio + rng.normal(0, 0.03, len(audio)).astype(np.float32))
    assert len(found) < 3 * RATE


HISS = np.random.default_rng(0).normal(0, 0.01, RATE * 3).astype(np.float32)


@pytest.mark.parametrize("audio", [HISS, np.zeros(RATE * 2, np.float32), np.zeros(0, np.float32), voice(0.1)])
def test_says_so_when_there_is_nothing_to_hear(audio):
    with pytest.raises(NoSpeechError):
        find_speech(audio)
    if len(audio):
        with pytest.raises(NoSpeechError):
            predict(wav(audio))


def test_long_recordings_are_heard_in_several_windows():
    assert windows(voice(1.0)).shape == (1, STEPS, BANDS)
    assert len(windows(voice(9.0))) > 5


def test_answer_does_not_depend_on_silence_or_loudness():
    clean = predict(wav(voice()))[1]
    assert set(clean) == set(EMOTIONS)
    assert sum(clean.values()) == pytest.approx(1, abs=1e-4)
    # Not through a 16-bit file: its rounding would add a hiss that this pure tone does not have.
    silence, likeliest = np.zeros(RATE * 3, np.float32), EMOTIONS.index(max(clean, key=clean.get))
    assert hear(voice() * 0.02) == pytest.approx(hear(voice()), abs=0.01)
    assert hear(np.concatenate([silence, voice()])).argmax() == likeliest


def test_a_long_recording_gets_an_answer():
    assert sum(predict(wav(voice(9.0)))[1].values()) == pytest.approx(1, abs=1e-4)


def test_other_sample_rates_and_stereo():
    stereo = np.column_stack([voice(rate=44100)] * 2)
    assert predict(wav(stereo, 44100))[0] in EMOTIONS
