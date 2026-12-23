from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import Protocol

from earshot.models import Utterance


class Listener(Protocol):
    """Anything with this listen() method counts as a listener."""

    def listen(self) -> Iterator[Utterance]: ...


class FakeListener:
    """Pretends typed lines were spoken. Uses no audio."""

    def __init__(self, lines: Iterable[str]) -> None:
        self._lines = lines

    def listen(self) -> Iterator[Utterance]:
        for line in self._lines:
            yield Utterance(text=line, source="typed", timestamp=datetime.now(UTC))
