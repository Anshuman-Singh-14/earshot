"""Learning a phrase, with the real model and "would light up here" cut from a recording."""

import wave
from pathlib import Path

import numpy as np
import pytest

from earshot import WakeWord, learn
from earshot.learn import _is_ordinary
from earshot.microphone import RATE


@pytest.fixture(scope="module")
def recording():
    with wave.open(str(Path(__file__).with_name("lamps.wav"))) as file:
        return np.frombuffer(file.readframes(file.getnframes()), "<i2").astype("float32") / 2**15


@pytest.fixture(scope="module")
def light_up(recording):
    return recording[int(2.6 * RATE) : int(3.4 * RATE)]


def test_learns_a_phrase_from_recordings(recording, light_up):
    spellings = learn([light_up, 0.5 * light_up], words=4)

    wake_word = WakeWord(spellings)
    assert wake_word.is_in(light_up) and wake_word.is_in(recording)
    assert not wake_word.is_in(recording[: 2 * RATE])


def test_leaves_out_what_is_heard_in_ordinary_speech(recording, light_up):
    spellings = learn([light_up], words=4, ordinary=recording)
    assert not any(WakeWord([spelling]).is_in(recording) for spelling in spellings)


def test_learns_nothing_from_silence():
    assert learn([np.zeros(RATE, dtype="float32")], words=4) == []


@pytest.mark.parametrize(
    ("spelling", "words", "ordinary"),
    [
        ("▁IT ▁KNOW S ▁IT", 2, True),  # "Hey Nozick", but also something people say
        ("▁HA PP I ER", 2, True),  # "Hey Priya"
        ("▁HE Y ▁NO S IC", 2, False),
        ("▁HE Y ▁DAY ▁LO OM", 2, False),
        ("▁HE Y A ▁ROSE", 2, False),
    ],
)
def test_everyday_phrases_are_left_out(spelling, words, ordinary):
    assert _is_ordinary(tuple(spelling.split()), words) == ordinary
