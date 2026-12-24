import sys
from types import SimpleNamespace

import numpy as np
import pytest

from earshot import Microphone, Transcriber
from earshot.microphone import LONGEST_SECONDS, RATE


class CallbackStop(Exception):
    pass


@pytest.fixture
def streams(monkeypatch):
    """A pretend sounddevice. Tests never use the real microphone."""
    opened = []

    class InputStream:
        def __init__(self, callback, **settings):
            self.say, self.settings, self.on = callback, settings, False
            opened.append(self)

        def start(self):
            self.on = True

        def close(self):
            self.on = False

    fake = SimpleNamespace(
        InputStream=InputStream, CallbackStop=CallbackStop, WasapiSettings=SimpleNamespace
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return opened


def sound(seconds, value=0.5):
    return np.full((int(RATE * seconds), 1), value, dtype="float32")


def test_records_only_between_start_and_stop(streams):
    mic = Microphone()
    assert len(mic.stop()) == 0

    mic.start()
    assert streams[0].on
    streams[0].say(sound(1, 0.1), None, None, None)
    streams[0].say(sound(1, 0.2), None, None, None)
    recorded = mic.stop()

    assert not streams[0].on
    assert (len(recorded), recorded[0], recorded[-1]) == (2 * RATE, np.float32(0.1), np.float32(0.2))
    assert len(mic.stop()) == 0  # nothing is kept


def test_another_microphone_can_be_used(streams):
    mic = Microphone()
    mic.start()
    mic.start("Headset, Windows WASAPI")

    assert [s.settings["device"] for s in streams] == [None, "Headset, Windows WASAPI"]
    assert streams[0].settings["extra_settings"] is None
    assert streams[1].settings["extra_settings"].auto_convert


def test_a_forgotten_recording_ends_by_itself(streams):
    Microphone().start()

    streams[0].say(sound(LONGEST_SECONDS - 1), None, None, None)
    with pytest.raises(CallbackStop):
        streams[0].say(sound(1), None, None, None)


def test_starting_again_turns_the_old_recording_off(streams):
    mic = Microphone()
    mic.start()
    streams[0].say(sound(1), None, None, None)
    mic.start()

    assert [s.on for s in streams] == [False, True]
    assert len(mic.stop()) == 0


def test_speech_becomes_an_utterance(monkeypatch, tmp_path):
    model = SimpleNamespace(recognize=lambda sound, sample_rate: " Buy milk. ")
    fake = SimpleNamespace(load_model=lambda *args, **settings: model)
    monkeypatch.setitem(sys.modules, "onnx_asr", fake)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(SessionOptions=SimpleNamespace))
    ears = Transcriber(tmp_path)

    heard = ears.transcribe(sound(1)[:, 0])
    assert (heard.text, heard.source) == ("Buy milk.", "voice")
    assert ears.transcribe(sound(0.1)[:, 0]).text == ""  # an accidental press
