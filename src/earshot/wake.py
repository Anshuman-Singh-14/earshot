"""Waits for a wake word, then records what is said after it. All on this computer."""

from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from earshot.microphone import RATE

MODEL = Path(__file__).parent / "wake_model"

# How easily it wakes up. Measured with computer voices: these heard the most without
# waking up for other words.
SCORE, THRESHOLD = 3.0, 0.05

# Seconds to look back for the wake word. Longer could include a silence of more than a second,
# which restarts the model's clock.
PHRASE = 2
USUAL_DELAY = 0.5  # seconds between the end of the phrase and noticing it
AFTER_WORD = 0.15  # seconds until the last sound of the wake word has faded
START_WITHIN = 5.0  # seconds to begin speaking
SILENCE = 1.3  # seconds of quiet that mean the user has finished
SPOKEN = 0.3  # seconds of sound that count as speech, and not as a click
LONGEST = 20.0


def model_files(model: Path) -> dict:
    files = {name: str(model / f"{name}.onnx") for name in ("encoder", "decoder", "joiner")}
    return files | {"tokens": str(model / "tokens.txt"), "num_threads": 1}


class WakeWord:
    """Recognises one phrase.

    A spelling is the phrase in pieces from wake_model/tokens.txt, like "▁HE Y ▁S I RI". Give
    several for a name the model may hear in different ways.
    """

    def __init__(self, spellings: list[str], model: Path = MODEL) -> None:
        import sherpa_onnx

        with TemporaryDirectory() as folder:  # it only takes the phrases as a file
            phrases = Path(folder) / "phrases.txt"
            lines = [f"{spelling} @{number}" for number, spelling in enumerate(spellings)]
            phrases.write_text("\n".join(lines), encoding="utf-8")
            self._spotter = sherpa_onnx.KeywordSpotter(
                **model_files(model),
                keywords_file=str(phrases),
                keywords_score=SCORE,
                keywords_threshold=THRESHOLD,
            )
        self._spellings = spellings
        self._stream = self._spotter.create_stream()

    def hear(self, sound: np.ndarray) -> bool:
        """Give it the next piece of sound. True when it has just heard the phrase."""
        heard = self._end_of_phrase(self._stream, sound) is not None
        if heard:
            self._stream = self._spotter.create_stream()
        return heard

    def is_in(self, sound: np.ndarray) -> bool:
        """Whether the phrase is somewhere in a recording."""
        return bool(self.spellings_in(sound))

    def spellings_in(self, sound: np.ndarray) -> set[str]:
        """The spellings that were heard in a recording."""
        quiet = np.zeros(RATE, dtype="float32")
        whole = np.concatenate([quiet[: RATE // 2], sound, quiet]).astype("float32")
        stream = self._spotter.create_stream()
        return {self._spellings[int(result.keyword)] for result in self._results(stream, whole)}

    def after_phrase(self, sound: np.ndarray) -> np.ndarray:
        """The part of a recording after the phrase."""
        # Only a fresh stream and a short piece tell the right time.
        sound = sound[-PHRASE * RATE :]
        padding = np.zeros(RATE, dtype="float32")  # it needs a little more before it decides
        end = self._end_of_phrase(self._spotter.create_stream(), np.concatenate([sound, padding]))
        if end is None:
            end = len(sound) / RATE - USUAL_DELAY
        return sound[int((end + AFTER_WORD) * RATE) :]

    def _end_of_phrase(self, stream, sound: np.ndarray) -> float | None:
        """When the phrase ended, in seconds. None if it isn't there."""
        result = next(self._results(stream, sound), None)
        return result.timestamps[-1] if result else None

    def _results(self, stream, sound: np.ndarray) -> Iterator:
        stream.accept_waveform(RATE, sound)
        while self._spotter.is_ready(stream):
            self._spotter.decode_stream(stream)
            # The usual get_result() leaves out the times, and it can only be read once.
            result = self._spotter.keyword_spotter.get_result(stream)
            if result.keyword:
                yield result
                self._spotter.reset_stream(stream)


class Sentence:
    """Collects sound until the user has finished speaking.

    background is how loud the room is. Without start_within, it waits for speech forever.
    """

    def __init__(self, background: float, start_within: float | None = None) -> None:
        self._background, self._start_within = background, start_within
        self._all = np.zeros(0, dtype="float32")
        self.begun = False

    def hear(self, sound: np.ndarray) -> bool:
        """Give it the next piece of sound. True when the sentence is over."""
        self._all = np.concatenate([self._all, sound])
        seconds = len(self._all) / RATE
        loudness = _loudness(self._all)
        if not len(loudness):
            return False
        # The room may have become louder since. Its noise is what's left between the words, but in
        # speech without pauses that is speech too, so it can't count as more than a fifth.
        noise = min(np.percentile(loudness, 10), 0.2 * loudness.max())
        is_speech = loudness > max(
            2 * self._background, 2 * noise, 0.1 * loudness.max(), 0.001
        )
        per_part = PART / RATE
        self.begun = is_speech.sum() * per_part >= SPOKEN
        if self.begun:
            quiet_for = np.argmax(is_speech[::-1]) * per_part
            return quiet_for >= SILENCE or seconds >= LONGEST
        if self._start_within is None:
            self._all = self._all[-RATE:]  # the first word may just be beginning
            return False
        return seconds >= self._start_within

    @property
    def sound(self) -> np.ndarray | None:
        """The recording, or None if nothing was said."""
        return self._all if self.begun else None


class HandsFree:
    """Turns a steady flow of sound into the commands that follow the wake word.

    on_wake is called when the phrase is heard. on_command gets the recording afterwards, or None
    if nothing was said.
    """

    def __init__(
        self,
        wake_word: WakeWord,
        on_wake: Callable[[], None],
        on_command: Callable[[np.ndarray | None], None],
    ) -> None:
        self._wake_word, self._on_wake, self._on_command = wake_word, on_wake, on_command
        self._recent: deque[np.ndarray] = deque()  # the last few seconds, before the wake word
        self._command: Sentence | None = None  # None while waiting for the wake word
        self.background = 0.0  # how loud the room is

    def hear(self, sound: np.ndarray) -> None:
        """Give it the next piece of sound, about a tenth of a second."""
        if self._command is not None:
            self._go_on(sound)
            return
        self._recent.append(sound)
        while sum(map(len, self._recent)) > START_WITHIN * RATE:
            self._recent.popleft()
        if not self._wake_word.hear(sound):
            return
        # It is noticed a little late, so the command may have begun already.
        recent = np.concatenate(self._recent)
        self._recent.clear()
        # The quiet moments between words tell how loud the room is.
        self.background = float(np.percentile(_loudness(recent), 20))
        self._command = Sentence(self.background, START_WITHIN)
        self._on_wake()
        self._go_on(self._wake_word.after_phrase(recent))

    def _go_on(self, sound: np.ndarray) -> None:
        if self._command.hear(sound):
            command, self._command = self._command.sound, None
            self._on_command(command)


PART = RATE // 20  # loudness is measured for each twentieth of a second


def _loudness(sound: np.ndarray) -> np.ndarray:
    parts = sound[: len(sound) // PART * PART].reshape(-1, PART)
    return np.sqrt((parts**2).mean(axis=1))
