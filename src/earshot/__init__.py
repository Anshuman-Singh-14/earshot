"""Voice input: record speech and turn it into text, without sending it anywhere."""

from earshot.listeners import FakeListener, Listener
from earshot.microphone import Microphone
from earshot.model import DownloadDamaged, download, is_ready
from earshot.models import Utterance
from earshot.transcriber import Transcriber

__all__ = [
    "DownloadDamaged",
    "FakeListener",
    "Listener",
    "Microphone",
    "Transcriber",
    "Utterance",
    "download",
    "is_ready",
]
