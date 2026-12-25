"""The real wake word model, on a recording that comes with it. The microphone isn't used."""

import wave
from pathlib import Path

import numpy as np
import pytest

from earshot import HandsFree, Sentence, WakeWord
from earshot.microphone import RATE

PIECE = RATE // 10
PHRASE_ENDS, SPEECH_ENDS = 3.2, 6.1  # seconds into the recording


def pieces(sound):
    return [sound[start : start + PIECE] for start in range(0, len(sound), PIECE)]


def talk(seconds, loud=0.2):
    return (loud * np.sin(np.arange(int(seconds * RATE)) / 8)).astype("float32")


def quiet(seconds):
    noise = np.random.default_rng(1).normal(0, 0.0005, int(seconds * RATE))
    return noise.astype("float32")


@pytest.fixture(scope="module")
def recording():
    """ "After early nightfall the yellow lamps would light up here and there..." """
    with wave.open(str(Path(__file__).with_name("lamps.wav"))) as file:
        return np.frombuffer(file.readframes(file.getnframes()), "<i2").astype("float32") / 2**15


@pytest.fixture(scope="module")
def light_up():
    return WakeWord(["▁ L IGHT ▁UP"])


def test_hears_its_phrase_once(light_up, recording):
    assert sum(light_up.hear(piece) for piece in pieces(recording)) == 1


def test_ignores_other_words_and_silence(recording):
    siri = WakeWord(["▁HE Y ▁S I RI"])
    assert not any(siri.hear(piece) for piece in pieces(recording))
    assert not any(siri.hear(piece) for piece in pieces(quiet(5)))


def test_finds_what_comes_after_the_phrase_even_after_a_long_silence(light_up, recording):
    woke, commands = [], []
    ears = HandsFree(light_up, lambda: woke.append(True), commands.append)
    for piece in pieces(np.concatenate([quiet(20), recording, quiet(2)])):
        ears.hear(piece)

    [command] = commands
    assert woke == [True]
    expected = SPEECH_ENDS - PHRASE_ENDS + 1.3  # it waits for a pause of that long
    assert len(command) / RATE == pytest.approx(expected, abs=0.3)


class PretendWakeWord:
    """Hears the phrase in the piece that is full of ones."""

    def hear(self, sound):
        return bool((sound == 1).all())

    def after_phrase(self, sound):
        return sound[:0]


def listen(*sounds):
    commands = []
    ears = HandsFree(PretendWakeWord(), lambda: None, commands.append)
    for piece in pieces(np.concatenate([quiet(1), np.ones(PIECE, dtype="float32"), *sounds])):
        ears.hear(piece)
    return [None if command is None else len(command) / RATE for command in commands]


def test_a_command_ends_with_a_silence():
    assert listen(quiet(1), talk(2), quiet(0.8), talk(1), quiet(3)) == [pytest.approx(6.1, abs=0.2)]


def test_a_quiet_voice_counts_too():
    assert listen(talk(1, loud=0.01), quiet(3)) == [pytest.approx(2.3, abs=0.2)]


def test_gives_up_when_nothing_is_said():
    assert listen(quiet(1), talk(0.1), quiet(6)) == [None]  # a click isn't a command


def test_a_command_cannot_go_on_for_ever():
    [length] = listen(talk(25))
    assert length == pytest.approx(20, abs=0.2)


def test_waits_for_the_wake_word_again_afterwards():
    wake = np.ones(PIECE, dtype="float32")
    assert len(listen(talk(1), quiet(2), wake, talk(1), quiet(2))) == 2


def test_a_sentence_can_wait_as_long_as_it_takes():
    sentence = Sentence(background=0.0005)
    assert not any(sentence.hear(piece) for piece in pieces(quiet(30)))
    assert not sentence.begun and sentence.sound is None

    said = [sentence.hear(piece) for piece in pieces(np.concatenate([talk(1), quiet(1.4)]))]
    assert said.count(True) >= 1 and said.index(True) == pytest.approx(22, abs=1)
    assert len(sentence.sound) / RATE < 3.6  # the long silence before it is gone


def test_a_sentence_ends_when_the_room_has_become_louder():
    sound = np.concatenate([quiet(2), talk(2), quiet(3)])
    sound += np.random.default_rng(2).normal(0, 0.03, len(sound)).astype("float32")
    sentence = Sentence(background=0.0005)
    ended = [sentence.hear(piece) for piece in pieces(sound)].index(True) / 10
    assert ended == pytest.approx(5.2, abs=0.3)
