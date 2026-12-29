from src.config import CREMA_TEST_ACTORS, CREMA_VAL_ACTORS
from src.data_loader import get_emotion_from_filename, get_actor_from_path

def test_get_emotion_from_filename():
    assert get_emotion_from_filename("03-01-01-01-01-01-01.wav") == "neutral"
    assert get_emotion_from_filename("03-01-03-01-01-01-01.wav") == "happy"
    assert get_emotion_from_filename("03-01-08-01-01-01-01.wav") == "surprised"

def test_get_actor_from_path():
    assert get_actor_from_path("/path/to/data/RAVDESS/Actor_01/03-01-01-01-01-01-01.wav") == "Actor_01"

def test_crema_actors_are_kept_apart():
    assert len(CREMA_VAL_ACTORS) == len(CREMA_TEST_ACTORS) == 12
    assert not CREMA_VAL_ACTORS & CREMA_TEST_ACTORS
