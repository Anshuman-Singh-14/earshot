"""Voice input. For now, only the interface and a fake listener."""

from earshot.listeners import FakeListener, Listener
from earshot.models import Utterance

__all__ = ["FakeListener", "Listener", "Utterance"]
