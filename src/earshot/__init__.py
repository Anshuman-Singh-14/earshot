"""Voice input: record speech and turn it into text, without sending it anywhere."""

from earshot.learn import learn
from earshot.listeners import FakeListener, Listener
from earshot.microphone import Microphone, open_microphone
from earshot.model import DownloadDamaged, download, is_ready
from earshot.models import Utterance
from earshot.transcriber import Transcriber
from earshot.wake import HandsFree, Sentence, WakeWord

__all__ = [
    "DownloadDamaged",
    "FakeListener",
    "HandsFree",
    "Listener",
    "Microphone",
    "Sentence",
    "Transcriber",
    "Utterance",
    "WakeWord",
    "download",
    "is_ready",
    "learn",
    "open_microphone",
]
