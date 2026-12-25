"""Learns how a wake word sounds from a few recordings of it.

This doesn't train the model, which would take thousands of recordings. It writes down what the
model hears each time, and those spellings are then what WakeWord listens for.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from earshot.microphone import RATE
from earshot.wake import MODEL, WakeWord, model_files

MOST = 8  # spellings
SHORTEST = 4  # pieces. A shorter phrase would be heard in ordinary speech
LEFTOVERS = {"▁", "▁A", "▁AND", "▁THE"}  # often heard in the silence around a phrase


def learn(
    recordings: list[np.ndarray],
    words: int,
    ordinary: np.ndarray | None = None,
    model: Path = MODEL,
) -> list[str]:
    """Spellings for WakeWord, the most common first. Empty if the phrase is too short or unclear.

    words is how many words the phrase has. ordinary is speech without the phrase. Spellings
    that are heard in it are left out.
    """
    import sherpa_onnx

    # Two ways of reading the same sound give more spellings than one.
    readers = [
        sherpa_onnx.OnlineRecognizer.from_transducer(**model_files(model), decoding_method=way)
        for way in ("greedy_search", "modified_beam_search")
    ]
    versions = [version for recording in recordings for version in _versions(recording)]
    with ThreadPoolExecutor(4) as pool:
        readings = pool.map(lambda sound: {_read(reader, sound) for reader in readers}, versions)
    heard = Counter(pieces for reading in readings for pieces in reading)
    known = {line.split()[0] for line in _lines(model) if line.strip()}
    good = [
        " ".join(pieces)
        for pieces, times in heard.most_common()
        if times >= 2
        and len(pieces) >= SHORTEST
        and known.issuperset(pieces)
        and not _is_ordinary(pieces, words)
    ][:MOST]
    # Leaving one out can uncover another, so look again until nothing is heard.
    while good and ordinary is not None:
        wrong = WakeWord(good, model).spellings_in(ordinary)
        if not wrong:
            break
        good = [spelling for spelling in good if spelling not in wrong]
    return good


def _is_ordinary(pieces: tuple[str, ...], words: int) -> bool:
    """Whether people may say it by accident: "it knows it" for "Hey Nozick", or "happier" for
    "Hey Priya". A piece that starts with ▁ starts a word."""
    count = sum(piece.startswith("▁") for piece in pieces)
    ends_in_word = pieces[-1].startswith("▁")
    return count < min(2, words) or (count > words and ends_in_word)


def _lines(model: Path) -> list[str]:
    return (model / "tokens.txt").read_text(encoding="utf-8").splitlines()


def _versions(sound: np.ndarray) -> list[np.ndarray]:
    """The recording, a little lower and higher, and with some noise."""
    noise = np.random.default_rng(1).normal(0, 0.18 * np.sqrt(np.mean(sound**2)), len(sound))
    return [sound, _change_pitch(sound, 0.95), _change_pitch(sound, 1.05), sound + noise]


def _change_pitch(sound: np.ndarray, by: float) -> np.ndarray:
    return np.interp(np.arange(0, len(sound), by), np.arange(len(sound)), sound)


def _read(reader, sound: np.ndarray) -> tuple[str, ...]:
    """What the model hears, in its pieces."""
    quiet = np.zeros(RATE // 2)
    stream = reader.create_stream()
    stream.accept_waveform(RATE, np.concatenate([quiet, sound, quiet, quiet]).astype("float32"))
    stream.input_finished()
    while reader.is_ready(stream):
        reader.decode_stream(stream)
    pieces = [piece.replace(" ", "▁") for piece in reader.tokens(stream)]
    while pieces and pieces[-1] in LEFTOVERS:
        pieces.pop()
    while pieces and pieces[0] in LEFTOVERS:
        pieces.pop(0)
    return tuple(pieces)
